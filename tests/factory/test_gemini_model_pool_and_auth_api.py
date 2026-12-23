"""Unit and HTTP API tests for Gemini CLI provider, multi-provider Model Pool, and Cockpit Model Settings API."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import stat
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from jiuwenswarm.gateway.channel_manager.web.factory_cockpit_http import (
    FactoryCockpitService,
    attach_cockpit_routes,
)
from jiuwenswarm.server.runtime.codex_subscription.factory_api import create_app
from jiuwenswarm.server.runtime.codex_subscription.transport import CodexError
from jiuwenswarm.server.runtime.gemini_subscription import (
    GeminiCliError,
    GeminiCliTransport,
    GeminiSubscriptionService,
    classify_gemini_failure,
    parse_gemini_json_output,
    safe_gemini_auth_url,
    write_text_only_settings,
)
from jiuwenswarm.server.runtime.model_pool import ModelPoolService, infer_provider_for_model


def _make_fake_gemini_cli(tmp_path: Path, body: str) -> Path:
    script = tmp_path / 'fake-gemini'
    script.write_text(f'#!{sys.executable}\n{body}\n', encoding='utf-8')
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


class _FakeCodexService:
    def __init__(self, *, ready: bool = True, reply_text: str = '{"content":"from codex"}', fail_code: str | None = None):
        self.ready = ready
        self.reply_text = reply_text
        self.fail_code = fail_code
        self.calls: list[dict] = []
        self.login_attempt: str | None = None

    async def status(self):
        return {
            'enabled': True,
            'state': 'ready' if self.ready else ('signing_in' if self.login_attempt else 'signed_out'),
            'plan': 'pro' if self.ready else None,
            'login_attempt_id': self.login_attempt,
            'auth_url': 'https://auth.openai.com/authorize?state=abc123&code_challenge=xyz' if self.login_attempt else None,
            'user_code': None,
            'error': None,
        }

    async def login(self):
        self.login_attempt = 'codex-attempt-1'
        return await self.status()

    async def cancel_login(self, attempt_id=None):
        self.login_attempt = None
        return await self.status()

    async def logout(self):
        self.ready = False
        self.login_attempt = None
        return await self.status()

    async def invoke_governed(self, prompt, *, model='gpt-6.2-sol', system='', timeout_s=180.0, deny_native_tools=True):
        self.calls.append({'prompt': prompt, 'model': model, 'system': system, 'deny_native_tools': deny_native_tools})
        if self.fail_code:
            raise CodexError(self.fail_code)
        return {
            'text': self.reply_text,
            'usage': {'input_tokens': 20, 'output_tokens': 10, 'cached_input_tokens': 5},
            'identity': {'effective': model},
        }


def test_gemini_text_only_settings_and_output_parsing(tmp_path: Path):
    settings_path = write_text_only_settings(tmp_path / 'ghome')
    data = json.loads(settings_path.read_text(encoding='utf-8'))
    assert data['coreTools'] == []
    assert 'run_shell_command' in data['excludeTools']
    assert data['mcpServers'] == {}

    noisy = (
        'Loaded cached credentials.\n'
        + json.dumps({
            'response': 'hello world',
            'stats': {
                'tools': {'totalCalls': 0},
                'models': {
                    'gemini-2.5-pro': {'tokens': {'prompt': 120, 'candidates': 45, 'cached': 30}},
                },
            },
        })
    )
    parsed = parse_gemini_json_output(noisy)
    assert parsed == {
        'text': 'hello world',
        'usage': {'input_tokens': 120, 'output_tokens': 45, 'cached_input_tokens': 30},
    }

    # Any reported native tool call must fail closed with TOOLS_UNAVAILABLE
    with pytest.raises(GeminiCliError) as exc_info:
        parse_gemini_json_output(json.dumps({
            'response': 'did a shell command',
            'stats': {'tools': {'totalCalls': 1}},
        }))
    assert exc_info.value.code == 'TOOLS_UNAVAILABLE'

    assert classify_gemini_failure(1, '', 'Error 429 RESOURCE_EXHAUSTED: Quota exceeded').code == 'QUOTA_DEPLETED'
    assert classify_gemini_failure(1, '', '401 UNAUTHENTICATED: API key not valid').code == 'AUTH_REQUIRED'
    assert safe_gemini_auth_url('https://accounts.google.com/o/oauth2/v2/auth?state=1') is not None
    assert safe_gemini_auth_url('https://evil.example.com/o/oauth2/v2/auth') is None


def test_gemini_transport_pipes_large_prompt_over_stdin_and_isolates_home(tmp_path: Path):
    capture_file = tmp_path / 'captured.json'
    fake_cli = _make_fake_gemini_cli(
        tmp_path,
        f"""
import json, os, sys
from pathlib import Path
if '--version' in sys.argv:
    print('0.14.0-test')
    raise SystemExit(0)
stdin_data = sys.stdin.read()
Path({str(capture_file)!r}).write_text(json.dumps({{
    'argv': sys.argv[1:],
    'stdin_len': len(stdin_data),
    'gemini_home': os.environ.get('GEMINI_CLI_HOME'),
    'api_key_present': bool(os.environ.get('GEMINI_API_KEY')),
    'system_md_exists': bool(os.environ.get('GEMINI_SYSTEM_MD')) and Path(os.environ['GEMINI_SYSTEM_MD']).is_file(),
    'cwd_files': os.listdir('.'),
}}), encoding='utf-8')
print(json.dumps({{
    'response': '{{"content":"ok from gemini"}}',
    'stats': {{'tools': {{'totalCalls': 0}}, 'models': {{'gemini-2.5-pro': {{'tokens': {{'prompt': 500, 'candidates': 12, 'cached': 0}}}}}}}},
}}))
""",
    )
    transport = GeminiCliTransport(tmp_path / 'gemini-home', binary=str(fake_cli))
    info = transport.binary_info()
    assert info['installed'] is True and info['version'] == '0.14.0-test'

    large_prompt = 'X' * 160_000  # >150 KiB to prove stdin transport avoids argv ARG_MAX
    reply = asyncio.run(transport.invoke_text(
        large_prompt,
        model='gemini-2.5-pro',
        system='Never use tools.',
        timeout_s=15.0,
        api_key='AIzaSyTestKey1234567890',
    ))
    assert reply['identity'] == {'effective': 'gemini-2.5-pro', 'provider': 'gemini'}
    assert reply['usage']['input_tokens'] == 500
    captured = json.loads(capture_file.read_text(encoding='utf-8'))
    assert captured['stdin_len'] == 160_000
    assert '--output-format' in captured['argv'] and 'json' in captured['argv']
    assert '--model=gemini-2.5-pro' in captured['argv']
    assert captured['api_key_present'] is True
    assert captured['system_md_exists'] is True
    # Each turn uses an isolated per-turn run_dir rather than the shared gemini-home.
    assert captured['gemini_home'] != str((tmp_path / 'gemini-home').resolve())
    assert not (tmp_path / 'gemini-home' / '.gemini' / 'settings.json').exists()


def test_gemini_service_oauth_and_api_key_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.delenv('GOOGLE_GENAI_USE_VERTEXAI', raising=False)
    fake_cli = _make_fake_gemini_cli(
        tmp_path,
        """
import json, os, sys
from pathlib import Path
if '--version' in sys.argv:
    print('0.14.0-oauth-test')
    raise SystemExit(0)
if '--output-format' in sys.argv:
    _ = sys.stdin.read()
    print(json.dumps({'response': 'OK', 'stats': {'tools': {'totalCalls': 0}, 'models': {'gemini-2.5-flash': {'tokens': {'prompt': 5, 'candidates': 2}}}}}))
    raise SystemExit(0)
# Interactive OAuth flow simulation
print('Open https://accounts.google.com/o/oauth2/v2/auth?client_id=test&state=xyz123', flush=True)
code = sys.stdin.readline().strip()
if code == 'auth-code-999':
    creds = Path(os.environ['GEMINI_CLI_HOME']) / '.gemini' / 'oauth_creds.json'
    creds.parent.mkdir(parents=True, exist_ok=True)
    creds.write_text(json.dumps({'access_token': 'tok', 'email': 'alice@example.com'}), encoding='utf-8')
    raise SystemExit(0)
raise SystemExit(1)
""",
    )
    svc = GeminiSubscriptionService(
        tmp_path / 'gemini-profile',
        transport=GeminiCliTransport(tmp_path / 'gemini-profile' / 'gemini-home', binary=str(fake_cli)),
    )
    st0 = asyncio.run(svc.status())
    assert st0['installed'] is True and st0['logged_in'] is False and st0['state'] == 'signed_out'

    # 1) API key auth + redaction + probe
    st_key = asyncio.run(svc.set_api_key('AIzaSySuperSecret987654321'))
    assert st_key['logged_in'] is True and st_key['auth_mode'] == 'api_key' and st_key['state'] == 'ready'
    assert 'SuperSecret' not in json.dumps(st_key)
    probe = asyncio.run(svc.test_connection(model='gemini-2.5-flash'))
    assert probe['ok'] is True and probe['model'] == 'gemini-2.5-flash'

    # 2) Logout clears API key
    st_out = asyncio.run(svc.logout())
    assert st_out['logged_in'] is False and st_out['state'] == 'signed_out'

    # 3) Headless Google OAuth login requires explicit opt-in, matching attempt ID, and redacts email/domain
    monkeypatch.setenv('FACTORY_GEMINI_ALLOW_OAUTH', '1')
    st_login = asyncio.run(svc.login())
    assert st_login['state'] == 'signing_in'
    assert st_login['oauth_enabled'] is True
    assert st_login['auth_url'].startswith('https://accounts.google.com/o/oauth2/v2/auth')
    st_done = asyncio.run(svc.complete_login(
        'http://localhost:8085/callback?code=auth-code-999&state=xyz123',
        login_attempt_id=st_login['login_attempt_id'],
    ))
    assert st_done['logged_in'] is True and st_done['auth_mode'] == 'oauth'
    assert st_done['account_hint'] == 'Google OAuth'
    assert 'example.com' not in json.dumps(st_done)


def test_model_pool_bridge_routes_codex_and_gemini_with_tools_and_failover(tmp_path: Path):
    assert infer_provider_for_model('gpt-6.2-sol') == 'codex'
    assert infer_provider_for_model('gemini-2.5-pro') == 'gemini'
    assert infer_provider_for_model('gemini/gemini-2.5-flash') == 'gemini'
    assert infer_provider_for_model('pool/auto', default_provider='gemini') == 'gemini'

    fake_cli = _make_fake_gemini_cli(
        tmp_path,
        """
import json, sys
if '--version' in sys.argv:
    print('0.14.0-pool')
    raise SystemExit(0)
_ = sys.stdin.read()
# Return a markdown-fenced parallel tool_calls proposal (common Gemini formatting)
payload = '```json\\n{"tool_calls":[{"name":"inspect_file","arguments":{"path":"src/a.cpp"}},{"name":"inspect_file","arguments":{"path":"src/b.cpp"}}]}\\n```'
print(json.dumps({
    'response': payload,
    'stats': {'tools': {'totalCalls': 0}, 'models': {'gemini-2.5-pro': {'tokens': {'prompt': 88, 'candidates': 24, 'cached': 10}}}},
}))
""",
    )
    gemini_svc = GeminiSubscriptionService(
        tmp_path / 'pool' / 'gemini-profile',
        transport=GeminiCliTransport(tmp_path / 'pool' / 'gemini-profile' / 'gemini-home', binary=str(fake_cli)),
    )
    asyncio.run(gemini_svc.set_api_key('AIzaSyPoolTestKey123456'))
    codex_svc = _FakeCodexService(ready=True, reply_text='{"content":"hello from codex"}')

    pool = ModelPoolService(tmp_path / 'pool', codex_service=codex_svc, gemini_service=gemini_svc)
    timings: list[dict] = []
    app = create_app(pool.invoke_governed, model='gpt-6.2-sol', token='bridge-secret', observe=timings.append, pool=pool)
    client = TestClient(app)
    headers = {'Authorization': 'Bearer bridge-secret'}

    # 1) /v1/models lists both Codex and Gemini models
    models_resp = client.get('/v1/models', headers=headers)
    assert models_resp.status_code == 200
    ids = {row['id']: row['owned_by'] for row in models_resp.json()['data']}
    assert ids['gpt-6.2-sol'] == 'codex'
    assert ids['gemini-2.5-pro'] == 'gemini'
    assert ids['gemini-3.5-flash'] == 'gemini'
    assert 'gemini-2.5-flash' not in ids

    # 2) gpt-6.2-sol routes to Codex CLI
    r_codex = client.post('/v1/chat/completions', headers=headers, json={
        'model': 'gpt-6.2-sol',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'tools': [{'type': 'function', 'function': {'name': 'inspect_file', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}}],
    })
    assert r_codex.status_code == 200
    assert r_codex.json()['choices'][0]['message']['content'] == 'hello from codex'
    assert len(codex_svc.calls) == 1

    # 3) gemini-2.5-pro routes to Gemini CLI and validates fenced parallel tool_calls
    r_gemini = client.post('/v1/chat/completions', headers=headers, json={
        'model': 'gemini-2.5-pro',
        'messages': [{'role': 'user', 'content': 'inspect a and b'}],
        'parallel_tool_calls': True,
        'tools': [{'type': 'function', 'function': {'name': 'inspect_file', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}}],
    })
    assert r_gemini.status_code == 200, r_gemini.text
    msg = r_gemini.json()['choices'][0]['message']
    assert len(msg['tool_calls']) == 2
    assert r_gemini.json()['model'] == 'gemini-2.5-pro'
    assert timings[-1]['provider'] == 'gemini'

    # 4) Failover: Codex fails with TURN_FAILED -> failover_enabled routes to Gemini automatically
    codex_svc.fail_code = 'TURN_FAILED'
    pool.save_routing({'failover_enabled': True, 'gemini_models': ['gemini-2.5-pro', 'gemini-2.5-flash']})
    r_failover = client.post('/v1/chat/completions', headers=headers, json={
        'model': 'gpt-6.2-sol',
        'messages': [{'role': 'user', 'content': 'inspect with failover'}],
        'tools': [{'type': 'function', 'function': {'name': 'inspect_file', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}}],
    })
    assert r_failover.status_code == 200
    assert r_failover.json()['model'] == 'gemini-2.5-pro'
    assert timings[-1]['provider'] == 'gemini'


def test_cockpit_model_providers_http_api_and_secret_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.delenv('GOOGLE_GENAI_USE_VERTEXAI', raising=False)
    fake_cli = _make_fake_gemini_cli(
        tmp_path,
        """
import json, sys
if '--version' in sys.argv:
    print('0.14.0-http')
    raise SystemExit(0)
_ = sys.stdin.read()
print(json.dumps({'response': 'OK', 'stats': {'tools': {'totalCalls': 0}, 'models': {'gemini-2.5-pro': {'tokens': {'prompt': 4, 'candidates': 1}}}}}))
""",
    )
    gemini_svc = GeminiSubscriptionService(
        tmp_path / 'pool' / 'gemini-profile',
        transport=GeminiCliTransport(tmp_path / 'pool' / 'gemini-profile' / 'gemini-home', binary=str(fake_cli)),
    )
    codex_svc = _FakeCodexService(ready=False)
    pool = ModelPoolService(tmp_path / 'pool', codex_service=codex_svc, gemini_service=gemini_svc)

    app = FastAPI()
    svc = FactoryCockpitService(model_pool=pool)
    attach_cockpit_routes(app, service=svc)
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))

    # 1) Initial GET shows both providers
    r0 = client.get('/api/factory/cockpit/model-providers')
    assert r0.status_code == 200
    body0 = r0.json()
    assert body0['schema'] == 'factory.model-pool/1'
    assert set(body0['providers']) == {'codex', 'gemini'}
    assert body0['summary']['ready_count'] == 0

    # 2) Codex OAuth login preserves whitelisted auth.openai.com URL + query params
    r_codex_login = client.post('/api/factory/cockpit/model-providers/codex/login')
    assert r_codex_login.status_code == 200
    assert r_codex_login.json()['status']['auth_url'] == 'https://auth.openai.com/authorize?state=abc123&code_challenge=xyz'

    # 3) Save Gemini API key -> never echoed in plaintext, marks Gemini ready, passes test probe
    secret = 'AIzaSyCockpitSecretValue9999'
    r_key = client.post('/api/factory/cockpit/model-providers/gemini/api-key', json={'api_key': secret})
    assert r_key.status_code == 200
    assert secret not in r_key.text
    assert r_key.json()['status']['state'] == 'ready'
    assert r_key.json()['status']['auth_mode'] == 'api_key'

    r_test = client.post('/api/factory/cockpit/model-providers/gemini/test', json={'model': 'gemini-2.5-pro'})
    assert r_test.status_code == 200
    assert r_test.json()['ok'] is True

    # 4) Update pool routing to Gemini default + failover enabled
    r_route = client.post('/api/factory/cockpit/model-providers/routing', json={
        'default_provider': 'gemini',
        'default_model': 'gemini-2.5-pro',
        'failover_enabled': True,
        'role_models': {'planner': 'gemini-2.5-pro', 'actor': 'gemini-2.5-flash'},
    })
    assert r_route.status_code == 200
    assert r_route.json()['routing']['default_provider'] == 'gemini'
    assert r_route.json()['routing']['role_models'] == {'planner': 'gemini-2.5-pro', 'actor': 'gemini-2.5-flash'}

    # 5) Invalid provider / invalid role rejected cleanly with HTTP 400
    assert client.post('/api/factory/cockpit/model-providers/unknown/test').status_code == 400
    assert client.post('/api/factory/cockpit/model-providers/routing', json={'role_models': {'bogus': 'gemini-2.5-pro'}}).status_code == 400

    # 6) Logout clears Gemini key
    r_out = client.post('/api/factory/cockpit/model-providers/gemini/logout')
    assert r_out.status_code == 200
    assert r_out.json()['status']['logged_in'] is False


def test_cockpit_tailnet_read_only_allows_get_and_blocks_provider_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from deploy.factory.cockpit_tailnet_server import create_cockpit_app

    monkeypatch.setenv('FACTORY_MODEL_POOL_ROOT', str(tmp_path / 'pool'))
    app = create_cockpit_app(dist_dir=tmp_path, read_only=True)
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))

    r_get = client.get('/api/factory/cockpit/model-providers')
    assert r_get.status_code == 200
    assert r_get.json()['schema'] == 'factory.model-pool/1'

    r_post = client.post('/api/factory/cockpit/model-providers/gemini/api-key', json={'api_key': 'AIzaSyReadOnlyBlocked123'})
    assert r_post.status_code == 403


def test_worker_environment_applies_cockpit_settings_active_model_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Selecting Gemini (or Codex) in Cockpit Settings propagates into Factory worker env vars."""
    from jiuwenswarm.factory import gui_wave_executor

    pool_root = tmp_path / 'pool'
    monkeypatch.setenv('FACTORY_MODEL_POOL_ROOT', str(pool_root))
    pool = ModelPoolService(pool_root)
    pool.save_routing({
        'default_provider': 'gemini',
        'default_model': 'gemini-2.5-pro',
        'role_models': {'actor': 'gemini-2.5-flash'},
    })

    env = gui_wave_executor._worker_environment()
    assert env['FACTORY_AGENT_MODEL'] == 'gemini-2.5-pro'
    assert env['FACTORY_INTENT_MODEL'] == 'gemini-2.5-pro'
    assert env['FACTORY_PLANNER_MODEL'] == 'gemini-2.5-pro'
    assert env['FACTORY_SCHEDULER_MODEL'] == 'gemini-2.5-pro'
    assert env['FACTORY_REVIEW_MODEL'] == 'gemini-2.5-pro'
    assert env['FACTORY_ACTOR_MODEL'] == 'gemini-2.5-flash'


def test_external_cli_catalog_probes_gemini_binary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """external_cli_catalog discovers Gemini CLI models without issuing any model request."""
    from jiuwenswarm.common import external_cli_catalog

    fake_cli = _make_fake_gemini_cli(tmp_path, "print('0.74.1')\n")
    monkeypatch.delenv('FACTORY_GEMINI_MODELS', raising=False)
    models = asyncio.run(external_cli_catalog._probe_models('gemini', str(fake_cli)))
    assert 'gemini-2.5-pro' in models
    assert 'gemini-3.5-flash' in models
    assert 'gemini-2.5-flash' not in models

    monkeypatch.setenv('FACTORY_GEMINI_MODELS', 'gemini-2.5-pro, gemini-2.5-flash-lite')
    overridden = asyncio.run(external_cli_catalog._probe_models('gemini', str(fake_cli)))
    assert list(overridden.keys()) == ['gemini-2.5-pro', 'gemini-2.5-flash-lite']

    from jiuwenswarm.server.runtime import gemini_subscription
    monkeypatch.setattr(gemini_subscription, 'find_gemini_binary', lambda _explicit=None: None)
    with pytest.raises(FileNotFoundError):
        asyncio.run(external_cli_catalog._probe_models('gemini', '/missing/gemini'))


def test_studio_deploy_artifacts_include_gemini_cli_and_model_pool():
    """Studio container & compose wire @google/gemini-cli and persistent model-pool state."""
    repo = Path(__file__).resolve().parents[2]
    dockerfile = (repo / 'deploy' / 'factory' / 'Dockerfile.studio').read_text(encoding='utf-8')
    compose_txt = (repo / 'deploy' / 'factory' / 'compose.yaml').read_text(encoding='utf-8')
    readme_txt = (repo / 'deploy' / 'factory' / 'README.md').read_text(encoding='utf-8')

    assert 'ARG GEMINI_CLI_VERSION=' in dockerfile
    assert '"@google/gemini-cli@${GEMINI_CLI_VERSION}"' in dockerfile
    assert 'gemini --version' in dockerfile
    assert '/home/studio/.jiuwenswarm/model-pool' in dockerfile
    assert 'studio-model-pool:/home/studio/.jiuwenswarm/model-pool' in compose_txt
    assert 'FACTORY_MODEL_POOL_ROOT' in compose_txt
    assert '--enable-pool' in readme_txt
    assert '#factory/cockpit?loop=settings' in readme_txt


def test_gemini_default_models_include_gemini_3_series_and_pty_oauth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Gemini 3.1/3/3.8 models are exposed by default and OAuth login runs in a real PTY."""
    from jiuwenswarm.server.runtime.gemini_subscription import DEFAULT_GEMINI_MODELS
    from jiuwenswarm.server.runtime.model_pool import infer_provider_for_model

    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.delenv('GOOGLE_GENAI_USE_VERTEXAI', raising=False)
    monkeypatch.delenv('FACTORY_GEMINI_MODELS', raising=False)

    assert DEFAULT_GEMINI_MODELS[0] == 'gemini-3.1-pro-preview'
    for expected in ('gemini-3-pro-preview', 'gemini-3.8-flash', 'gemini-3.5-flash', 'auto-gemini-3', 'gemini-2.5-pro'):
        assert expected in DEFAULT_GEMINI_MODELS
    assert infer_provider_for_model('gemini-3.1-pro-preview') == 'gemini'
    assert infer_provider_for_model('auto-gemini-3') == 'gemini'

    # Mimics real @google/gemini-cli 0.74.1: fails with rc=41 if not a TTY, emits ANSI-wrapped
    # Google OAuth URL, writes oauth_creds.json + google_accounts.json on code input, and stays alive.
    fake_cli = _make_fake_gemini_cli(
        tmp_path,
        """
import json, os, pathlib, sys, time
if '--version' in sys.argv:
    print('0.74.1-pty-test')
    raise SystemExit(0)
if not sys.stdin.isatty():
    sys.stderr.write('Manual authorization is required but the current session is non-interactive.\\n')
    raise SystemExit(41)
assert os.environ.get('GEMINI_FORCE_FILE_STORAGE') == 'true'
cfg = pathlib.Path(os.environ['GEMINI_CLI_HOME']) / '.gemini'
settings = json.loads((cfg / 'settings.json').read_text(encoding='utf-8'))
assert settings['security']['auth']['selectedType'] == 'oauth-personal'
assert settings['general']['previewFeatures'] is True
sys.stdout.write('\\x1b[36mPlease visit: https://accounts.google.com/o/oauth2/v2/auth?redirect_uri=https%3A%2F%2Fcodeassist.google.com%2Fauthcode&state=pty123\\x1b[0m\\n')
sys.stdout.write('Enter the authorization code: ')
sys.stdout.flush()
code = sys.stdin.readline().strip()
assert code == '4/0ATX_REAL_CODE'
(cfg / 'oauth_creds.json').write_text(json.dumps({'refresh_token': 'rt-live'}), encoding='utf-8')
(cfg / 'google_accounts.json').write_text(json.dumps({'active': 'xiaoyang@example.com'}), encoding='utf-8')
# Stay alive like the real Gemini CLI interactive REPL after login succeeds.
time.sleep(30)
""",
    )
    root = tmp_path / 'gemini-pty-profile'
    svc = GeminiSubscriptionService(root, transport=GeminiCliTransport(root / 'gemini-home', binary=str(fake_cli)))

    monkeypatch.setenv('FACTORY_GEMINI_ALLOW_OAUTH', '1')
    started = asyncio.run(svc.login())
    assert started['state'] == 'signing_in'
    assert started['auth_url'] == 'https://accounts.google.com/o/oauth2/v2/auth?redirect_uri=https%3A%2F%2Fcodeassist.google.com%2Fauthcode&state=pty123'
    assert started['login_attempt_id']

    done = asyncio.run(svc.complete_login('4/0ATX_REAL_CODE', started['login_attempt_id']))
    assert done['state'] == 'ready'
    assert done['logged_in'] is True
    assert done['auth_mode'] == 'oauth'
    assert done['account_hint'] == 'Google OAuth'
    assert 'example.com' not in json.dumps(done)


def test_codex_pool_matches_real_governed_signature(tmp_path):
    from unittest.mock import create_autospec
    from jiuwenswarm.server.runtime.codex_subscription.service import SubscriptionService

    service = create_autospec(SubscriptionService, instance=True)
    service.invoke_governed.return_value = {'text': 'ok', 'identity': {'effective': 'gpt-6.2-sol'}}
    pool = ModelPoolService(tmp_path / 'pool', codex_service=service)
    reply = asyncio.run(pool.invoke_governed('check', model='gpt-6.2-sol', system='text only', timeout_s=30))
    assert reply['text'] == 'ok'
    service.invoke_governed.assert_awaited_once_with('check', model='gpt-6.2-sol', system='text only', timeout_s=30)


def test_pool_ignores_non_pool_local_models_and_short_circuits_quota_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Non-pool env models (e.g. qwen3-coder-30b-a3b) must never pollute codex_models, and
    quota-exhausted primary providers enter cooldown so failover bypasses hammering them."""
    monkeypatch.setenv('FACTORY_AGENT_MODEL', 'qwen3-coder-30b-a3b')
    monkeypatch.setenv('FACTORY_BRIDGE_FAILOVER', '1')
    monkeypatch.setenv('FACTORY_POOL_QUOTA_COOLDOWN_S', '120')

    fake_cli = _make_fake_gemini_cli(
        tmp_path,
        """
import json, sys
if '--version' in sys.argv:
    print('0.74.1-cooldown')
    raise SystemExit(0)
_ = sys.stdin.read()
print(json.dumps({
    'response': '{"content":"served by gemini failover"}',
    'stats': {'tools': {'totalCalls': 0}, 'models': {'gemini-3.1-pro-preview': {'tokens': {'prompt': 20, 'candidates': 5}}}},
}))
""",
    )
    gemini_svc = GeminiSubscriptionService(
        tmp_path / 'pool' / 'gemini-profile',
        transport=GeminiCliTransport(tmp_path / 'pool' / 'gemini-profile' / 'gemini-home', binary=str(fake_cli)),
    )
    asyncio.run(gemini_svc.set_api_key('AIzaSyCooldownTestKey123456'))
    codex_svc = _FakeCodexService(ready=True, fail_code='TURN_FAILED')

    pool = ModelPoolService(tmp_path / 'pool', codex_service=codex_svc, gemini_service=gemini_svc)
    routing = pool.load_routing()
    assert 'qwen3-coder-30b-a3b' not in routing['codex_models']
    assert routing['default_model'] == 'gpt-6.2-sol'
    assert routing['failover_enabled'] is True

    # Turn 1: Codex fails with TURN_FAILED -> marks cooldown and fails over to Gemini.
    r1 = asyncio.run(pool.invoke_governed('turn 1', model='gpt-6.2-sol'))
    assert r1['identity']['provider'] == 'gemini'
    assert r1['identity']['failover_from'] == 'codex'
    assert len(codex_svc.calls) == 1

    # Turn 2: Codex is in cooldown -> routes directly to Gemini without hammering Codex again!
    r2 = asyncio.run(pool.invoke_governed('turn 2', model='gpt-6.2-sol'))
    assert r2['identity']['provider'] == 'gemini'
    assert r2['identity']['failover_from'] == 'codex'
    assert r2['identity']['failover_reason'] == 'cooldown'
    assert len(codex_svc.calls) == 1

    snap = asyncio.run(pool.snapshot())
    assert snap['providers']['codex']['cooldown_remaining_s'] > 0
    assert snap['providers']['codex']['quota_status'] == 'depleted'


def test_worker_environment_reroutes_openai_base_url_to_pool_bridge_when_gemini_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Selecting Gemini in Cockpit Settings reroutes worker BASE_URL away from local Qwen (:18769)
    to the Model Pool bridge (:18768) automatically."""
    from jiuwenswarm.factory import gui_wave_executor

    pool_root = tmp_path / 'pool'
    bridge_token = tmp_path / 'bridge.token'
    bridge_token.write_text('pool-bridge-secret\n', encoding='utf-8')

    monkeypatch.setenv('FACTORY_MODEL_POOL_ROOT', str(pool_root))
    monkeypatch.setenv('FACTORY_AGENT_OPENAI_BASE_URL', 'http://127.0.0.1:18769/v1')
    monkeypatch.setenv('FACTORY_REVIEW_OPENAI_BASE_URL', 'http://127.0.0.1:18769/v1')
    monkeypatch.setenv('FACTORY_AGENT_MODEL', 'qwen3-coder-30b-a3b')
    monkeypatch.setenv('FACTORY_MODEL_POOL_OPENAI_BASE_URL', 'http://127.0.0.1:18768/v1')
    monkeypatch.setenv('FACTORY_MODEL_POOL_API_KEY_FILE', str(bridge_token))

    pool = ModelPoolService(pool_root)
    pool.save_routing({
        'default_provider': 'gemini',
        'default_model': 'gemini-3.1-pro-preview',
    })

    env = gui_wave_executor._worker_environment()
    assert env['FACTORY_AGENT_MODEL'] == 'gemini-3.1-pro-preview'
    assert env['FACTORY_AGENT_OPENAI_BASE_URL'] == 'http://127.0.0.1:18768/v1'
    assert env['FACTORY_REVIEW_OPENAI_BASE_URL'] == 'http://127.0.0.1:18768/v1'
    assert env['FACTORY_AGENT_API_KEY_FILE'] == str(bridge_token)
    assert env['FACTORY_REVIEW_API_KEY_FILE'] == str(bridge_token)


def test_gemini_oauth_enabled_by_default_ci_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Hard CI guard: Gemini Google OAuth MUST remain enabled by default unless explicitly opted out."""
    from jiuwenswarm.server.runtime.gemini_subscription.transport import oauth_enabled

    monkeypatch.delenv('FACTORY_GEMINI_ALLOW_OAUTH', raising=False)
    assert oauth_enabled() is True

    monkeypatch.setenv('FACTORY_GEMINI_ALLOW_OAUTH', '')
    assert oauth_enabled() is True

    monkeypatch.setenv('FACTORY_GEMINI_ALLOW_OAUTH', '0')
    assert oauth_enabled() is False

    monkeypatch.delenv('FACTORY_GEMINI_ALLOW_OAUTH', raising=False)
    app = FastAPI()
    pool = ModelPoolService(tmp_path / 'pool')
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=pool))
    client = TestClient(app)

    resp = client.get('/api/factory/cockpit/model-providers')
    assert resp.status_code == 200
    assert resp.json()['providers']['gemini']['oauth_enabled'] is True


