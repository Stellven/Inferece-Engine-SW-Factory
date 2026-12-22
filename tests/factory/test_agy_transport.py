"""Seeded negative controls (NC-1..NC-12) and contract tests for Shape A unified `agy` transport.

Every boundary test drives:
- a real loopback ``agy_relay.py`` HTTP server subprocess on an ephemeral port,
- a fake ``agy.exe`` Python script wrapped via an OS-executable launcher (``.cmd`` on Windows),
- real ``AgyTunnelConfig`` / ``AgyTunnelTransport`` / ``AgyTunnelService``,
- real ``ModelPoolService`` with real ``routing.json``, and
- real ``factory_api.create_app`` via ``fastapi.testclient.TestClient``.
"""
from __future__ import annotations

import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from jiuwenswarm.server.runtime.codex_subscription.factory_api import create_app
from jiuwenswarm.server.runtime.codex_subscription.transport import CodexError
from jiuwenswarm.server.runtime.gemini_subscription import GeminiCliError
from jiuwenswarm.server.runtime.model_pool import (
    AgyErrorCode,
    AgyTunnelConfig,
    AgyTunnelError,
    AgyTunnelService,
    AgyTunnelTransport,
    ModelPoolService,
    infer_provider_for_model,
    is_agy_model,
)

RELAY_SCRIPT = Path(r'C:\Users\HuaWeiClient\.local\bin\bluezone-agy\agy_relay.py')
LEGACY_BRIDGE_SCRIPT = Path(r'C:\Users\HuaWeiClient\.local\bin\bluezone-agy\local_agy_bridge.py')
LEGACY_STDIN_SCRIPT = Path(
    r'C:\Users\HuaWeiClient\.gemini\antigravity\brain\3bc1967b-2f5e-40d4-9a67-ada507f1be16\scratch\local_agy_bridge_stdin.py'
)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == 'nt':
        proc = subprocess.run(
            ['tasklist', '/FI', f'PID eq {pid}', '/NH'],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return re.search(rf'(?<!\d){pid}(?!\d)', proc.stdout or '') is not None
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _make_fake_agy(tmp_path: Path, body: str, *, name: str = 'fake_agy') -> Path:
    py_file = tmp_path / f'{name}.py'
    py_file.write_text(body, encoding='utf-8')
    if os.name == 'nt':
        wrapper = tmp_path / f'{name}.cmd'
        # Real .cmd launcher exercises CreateProcess + taskkill /T /F /PID process trees.
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" "{py_file}" %*\r\n',
            encoding='ascii',
        )
        return wrapper
    wrapper = tmp_path / name
    wrapper.write_text(f'#!{sys.executable}\n{body}', encoding='utf-8')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return wrapper


class _RelayProc:
    def __init__(self, base_url: str, token: str, token_file: Path, log_file: Path, proc: subprocess.Popen[str]):
        self.base_url = base_url
        self.token = token
        self.token_file = token_file
        self.log_file = log_file
        self.proc = proc

    def headers(self) -> dict[str, str]:
        return {'Authorization': f'Bearer {self.token}'}

    def make_service(self, *, timeout_margin_s: float = 5.0) -> AgyTunnelService:
        cfg = AgyTunnelConfig(base_url=self.base_url, token_file=self.token_file, timeout_margin_s=timeout_margin_s)
        return AgyTunnelService(cfg)

    def read_logs(self) -> list[dict[str, Any]]:
        if not self.log_file.is_file():
            return []
        rows = []
        for line in self.log_file.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def stop(self) -> None:
        if self.proc.poll() is None:
            if os.name == 'nt':
                subprocess.run(
                    ['taskkill', '/T', '/F', '/PID', str(self.proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            else:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)


def _start_relay(
    tmp_path: Path,
    fake_agy: Path,
    *,
    max_concurrency: int = 4,
    max_queue: int = 16,
    queue_timeout_s: float = 10.0,
    auth_ok_ttl_s: float = 20.0,
    auth_fail_ttl_s: float = 2.0,
    extra_env: dict[str, str] | None = None,
) -> _RelayProc:
    assert RELAY_SCRIPT.is_file(), f'Missing relay script: {RELAY_SCRIPT}'
    token = secrets.token_hex(32)
    token_file = tmp_path / f'relay-{secrets.token_hex(4)}.token'
    token_file.write_text(token, encoding='ascii')
    log_file = tmp_path / f'relay-{secrets.token_hex(4)}.jsonl'
    env = dict(os.environ)
    env.update({
        'AGY_BIN': str(fake_agy),
        'AGY_BRIDGE_TOKEN': token,
        'AGY_MAX_CONCURRENCY': str(max_concurrency),
        'AGY_MAX_QUEUE': str(max_queue),
        'AGY_QUEUE_TIMEOUT_S': str(queue_timeout_s),
        'AGY_RELAY_LOG_FILE': str(log_file),
        'AGY_AUTH_OK_TTL_S': str(auth_ok_ttl_s),
        'AGY_AUTH_FAIL_TTL_S': str(auth_fail_ttl_s),
    })
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        [sys.executable, str(RELAY_SCRIPT), '--port', '0'],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    if not line:
        stderr = proc.stderr.read() if proc.stderr else ''
        raise RuntimeError(f'agy_relay.py failed to start (rc={proc.poll()}): {stderr}')
    info = json.loads(line)
    assert info['protocol'] == 'agy-relay/1'
    base_url = f"http://{info['host']}:{info['port']}"
    return _RelayProc(base_url, token, token_file, log_file, proc)


class _CountingFakeCodex:
    def __init__(self, reply_text: str = '{"content":"codex fallback"}'):
        self.calls: list[dict[str, Any]] = []
        self.reply_text = reply_text

    async def status(self):
        return {'enabled': True, 'state': 'ready', 'plan': 'pro'}

    async def invoke_governed(self, prompt, *, model='gpt-6.2-sol', system='', timeout_s=180.0, deny_native_tools=True):
        self.calls.append({'model': model, 'prompt': prompt})
        return {
            'text': self.reply_text,
            'usage': {'input_tokens': 10, 'output_tokens': 5},
            'identity': {'effective': model, 'provider': 'codex'},
        }


class _CountingFakeGemini:
    def __init__(self, reply_text: str = '{"content":"gemini fallback"}'):
        self.calls: list[dict[str, Any]] = []
        self.reply_text = reply_text

    def models_list(self):
        return [{'id': 'gemini-2.5-pro', 'provider': 'gemini'}]

    async def status(self):
        return {'provider': 'gemini', 'state': 'ready', 'logged_in': True, 'models': ['gemini-2.5-pro']}

    async def invoke_governed(self, prompt, *, model='gemini-2.5-pro', system='', timeout_s=180.0, deny_native_tools=True):
        self.calls.append({'model': model, 'prompt': prompt})
        return {
            'text': self.reply_text,
            'usage': {'input_tokens': 10, 'output_tokens': 5},
            'identity': {'effective': model, 'provider': 'gemini'},
        }


def _invoke_result_stdout(response_text: str, *, usage: dict[str, Any] | None = None, model: str | None = None) -> str:
    res: dict[str, Any] = {'status': 'SUCCESS', 'response': response_text}
    if usage is not None:
        res['usage'] = usage
    if model is not None:
        res['model'] = model
    return json.dumps({'event': 'result', 'result': res})


def test_relay_static_hygiene_and_rollback_files_preserved():
    assert RELAY_SCRIPT.is_file()
    assert LEGACY_BRIDGE_SCRIPT.is_file(), 'Keep local_agy_bridge.py intact until Gate 1 passes'
    assert LEGACY_STDIN_SCRIPT.is_file(), 'Keep local_agy_bridge_stdin.py intact until Gate 1 passes'

    src = RELAY_SCRIPT.read_text(encoding='utf-8')
    tree = ast.parse(src)
    # Check no forbidden CLI flags or duplicate tool-parser functions exist in agy_relay.py.
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            assert node.name not in {'_parse_tool_reply', '_extract_tool_contract', '_session_key'}
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in {'-p', '--print', '--conversation', '--resume', '--continue'}
        if isinstance(node, ast.Name):
            assert node.id != '_sessions'


def test_nc1_large_122615_prompt_via_ndjson_stdin(tmp_path: Path):
    capture = tmp_path / 'nc1.json'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
raw = sys.stdin.read()
evt = json.loads(raw.strip())
Path({str(capture)!r}).write_text(json.dumps({{
    'argv': sys.argv[1:],
    'event': evt['event'],
    'content_len': len(evt['message']['content']),
    'has_begin': 'BEGIN_TOK_77' in evt['message']['content'],
    'has_mid': 'MID_TOK_77' in evt['message']['content'],
    'has_end': 'END_TOK_77' in evt['message']['content'],
}}), encoding='utf-8')
print(json.dumps({{'event': 'result', 'result': {{
    'status': 'SUCCESS',
    'response': 'OK_NC1',
    'usage': {{'input_tokens': 32000, 'output_tokens': 12, 'cache_read_tokens': 500, 'total_tokens': 32012}},
}}}}))
""",
    )
    relay = _start_relay(tmp_path, fake)
    try:
        tok = 'TOK_77'
        filler = 'A' * 61290
        prompt = f'BEGIN_{tok}\n{filler}\nMID_{tok}\n{filler}\nEND_{tok}'
        assert len(prompt) >= 122615
        svc = relay.make_service()
        reply = asyncio.run(svc.invoke_governed(prompt, model='agy/gemini-helium-medium', system='No tools.'))
        assert reply['text'] == 'OK_NC1'
        assert reply['usage_known'] is True
        assert reply['usage']['input_tokens'] == 32000
        assert reply['usage']['cached_input_tokens'] == 500
        assert reply['identity']['effective_source'] == 'cli_unreported'
        assert reply['identity']['cli_confirmed_model'] is None
        assert reply['identity']['transport_version'] == '2.3.4-test'

        seen = json.loads(capture.read_text(encoding='utf-8'))
        assert '-p' not in seen['argv']
        assert '--conversation' not in seen['argv']
        assert '--input-format' in seen['argv'] and '--output-format' in seen['argv']
        assert seen['event'] == 'user'
        assert seen['has_begin'] and seen['has_mid'] and seen['has_end']
        assert all(len(a) < 128 for a in seen['argv'])
    finally:
        relay.stop()


def test_nc2_stateless_concurrent_canary_isolation_and_40_sessions(tmp_path: Path):
    seen_dir = tmp_path / 'seen'
    seen_dir.mkdir()
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, os, re, sys, time, uuid
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
evt = json.loads(sys.stdin.read().strip())
content = evt['message']['content']
m = re.search(r'CANARY_\\d+', content)
canary = m.group(0) if m else 'NONE'
all_canaries = re.findall(r'CANARY_\\d+', content)
Path({str(seen_dir)!r}, f'{{uuid.uuid4().hex}}.json').write_text(json.dumps({{
    'argv': sys.argv[1:],
    'canary': canary,
    'all_canaries': all_canaries,
    'userprofile': os.environ.get('USERPROFILE'),
    'cwd': os.getcwd(),
    'has_token_env': 'AGY_BRIDGE_TOKEN' in os.environ,
    'has_gemini_key': 'GEMINI_API_KEY' in os.environ,
}}), encoding='utf-8')
time.sleep(0.05)
print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': canary, 'usage': {{'input_tokens': 5, 'output_tokens': 1}}}}}}))
""",
    )
    relay = _start_relay(tmp_path, fake, max_concurrency=8, max_queue=32, extra_env={'GEMINI_API_KEY': 'should-strip'})
    try:
        def call_one(idx: int) -> tuple[int, str]:
            resp = httpx.post(
                f'{relay.base_url}/v1/invoke',
                headers={**relay.headers(), 'X-Factory-Session': f'session-{idx}'},
                json={
                    'model': 'gemini-helium-medium',
                    'system': 'IDENTICAL_SYSTEM_PROMPT',
                    'prompt': f'Echo CANARY_{idx}',
                    'timeout_s': 20.0,
                },
                timeout=25.0,
                trust_env=False,
            )
            assert resp.status_code == 200, resp.text
            return idx, resp.json()['text']

        # Phase 1: 8 concurrent requests with identical system prompt
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(call_one, range(8)))
        for idx, text in results:
            assert text == f'CANARY_{idx}'

        # Phase 2: 32 more distinct X-Factory-Session headers (40 total > legacy MAX_SESSIONS=32)
        with ThreadPoolExecutor(max_workers=4) as ex:
            results_more = list(ex.map(call_one, range(8, 40)))
        for idx, text in results_more:
            assert text == f'CANARY_{idx}'

        records = [json.loads(p.read_text(encoding='utf-8')) for p in seen_dir.glob('*.json')]
        assert len(records) == 40
        profiles = set()
        cwds = set()
        for rec in records:
            assert '--conversation' not in rec['argv']
            assert '--resume' not in rec['argv']
            assert rec['all_canaries'] == [rec['canary']]
            assert rec['has_token_env'] is False
            assert rec['has_gemini_key'] is False
            profiles.add(rec['userprofile'])
            cwds.add(rec['cwd'])
        assert len(profiles) == 40
        assert len(cwds) == 40
    finally:
        relay.stop()


def _tool_schema():
    return [{
        'type': 'function',
        'function': {
            'name': 'read_file',
            'parameters': {
                'type': 'object',
                'properties': {'path': {'type': 'string'}},
                'required': ['path'],
                'additionalProperties': False,
            },
        },
    }]


@pytest.mark.parametrize(
    'name,model_reply,parallel_tool_calls',
    [
        ('nc3_missing_required_arg', json.dumps({'name': 'read_file', 'arguments': {}}), True),
        (
            'nc4_valid_plus_unknown_batch',
            json.dumps({
                'tool_calls': [
                    {'name': 'read_file', 'arguments': {'path': 'a.cu'}},
                    {'name': 'evil_tool', 'arguments': {}},
                ]
            }),
            True,
        ),
        (
            'nc5_nine_calls_not_truncated',
            json.dumps({'tool_calls': [{'name': 'read_file', 'arguments': {'path': f'{i}.cu'}} for i in range(9)]}),
            True,
        ),
        (
            'nc12_parallel_disabled_two_calls',
            json.dumps({
                'tool_calls': [
                    {'name': 'read_file', 'arguments': {'path': 'a.cu'}},
                    {'name': 'read_file', 'arguments': {'path': 'b.cu'}},
                ]
            }),
            False,
        ),
    ],
)
def test_nc3_nc4_nc5_nc12_factory_api_rejects_invalid_tool_batches(
    tmp_path: Path, name: str, model_reply: str, parallel_tool_calls: bool
):
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, sys
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
_ = sys.stdin.read()
print(json.dumps({{'event': 'result', 'result': {{
    'status': 'SUCCESS',
    'response': {model_reply!r},
    'usage': {{'input_tokens': 25, 'output_tokens': 10}},
}}}}))
""",
        name=name,
    )
    relay = _start_relay(tmp_path, fake)
    try:
        svc = relay.make_service()
        app = create_app(svc.invoke_governed, model='gemini-helium-medium', token='test-bridge-secret')
        client = TestClient(app)
        resp = client.post(
            '/v1/chat/completions',
            headers={'Authorization': 'Bearer test-bridge-secret'},
            json={
                'model': 'gemini-helium-medium',
                'messages': [{'role': 'user', 'content': 'inspect file'}],
                'tools': _tool_schema(),
                'tool_choice': 'required',
                'parallel_tool_calls': parallel_tool_calls,
            },
        )
        assert resp.status_code == 502, f'{name}: {resp.status_code} {resp.text}'
        assert resp.json()['error']['code'] == 'invalid_model_reply'
    finally:
        relay.stop()


def test_nc6_reversed_tool_call_id_correlation_preserved_losslessly(tmp_path: Path):
    capture = tmp_path / 'nc6.json'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
evt = json.loads(sys.stdin.read().strip())
Path({str(capture)!r}).write_text(json.dumps({{'content': evt['message']['content']}}), encoding='utf-8')
print(json.dumps({{'event': 'result', 'result': {{
    'status': 'SUCCESS',
    'response': json.dumps({{'content': 'correlated'}}),
    'usage': {{'input_tokens': 50, 'output_tokens': 4}},
}}}}))
""",
    )
    relay = _start_relay(tmp_path, fake)
    try:
        svc = relay.make_service()
        app = create_app(svc.invoke_governed, model='gemini-helium-medium', token='test-bridge-secret')
        client = TestClient(app)
        resp = client.post(
            '/v1/chat/completions',
            headers={'Authorization': 'Bearer test-bridge-secret'},
            json={
                'model': 'gemini-helium-medium',
                'messages': [
                    {'role': 'user', 'content': 'read two files'},
                    {
                        'role': 'assistant',
                        'content': None,
                        'tool_calls': [
                            {'id': 'call_alpha', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{"path":"a.cu"}'}},
                            {'id': 'call_beta', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{"path":"b.cu"}'}},
                        ],
                    },
                    {'role': 'tool', 'tool_call_id': 'call_beta', 'content': 'CONTENT_BETA'},
                    {'role': 'tool', 'tool_call_id': 'call_alpha', 'content': 'CONTENT_ALPHA'},
                ],
                'tools': _tool_schema(),
            },
        )
        assert resp.status_code == 200, resp.text
        seen_content = json.loads(capture.read_text(encoding='utf-8'))['content']
        user_json = json.loads(seen_content.split('[USER]\n', 1)[1])
        msgs = user_json['messages']
        assert [tc['id'] for tc in msgs[1]['tool_calls']] == ['call_alpha', 'call_beta']
        assert [(m['tool_call_id'], m['content']) for m in msgs[2:]] == [
            ('call_beta', 'CONTENT_BETA'),
            ('call_alpha', 'CONTENT_ALPHA'),
        ]
    finally:
        relay.stop()


def test_nc7a_auth_required_invalidates_cache_and_never_falls_back(tmp_path: Path):
    flag = tmp_path / 'signed_out.flag'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, sys
from pathlib import Path
flag = Path({str(flag)!r})
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(1 if flag.exists() else 0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
_ = sys.stdin.read()
if flag.exists():
    sys.stderr.write('401 UNAUTHENTICATED: token expired for user@example.com\\n')
    raise SystemExit(1)
print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': 'WARM_OK'}}}}))
""",
    )
    relay = _start_relay(tmp_path, fake, auth_ok_ttl_s=20.0, auth_fail_ttl_s=2.0)
    try:
        agy_svc = relay.make_service()
        codex_svc = _CountingFakeCodex()
        gemini_svc = _CountingFakeGemini()
        pool = ModelPoolService(tmp_path / 'pool', codex_service=codex_svc, gemini_service=gemini_svc, agy_service=agy_svc)
        pool.save_routing({'pinned_provider': 'agy', 'failover_enabled': True, 'default_provider': 'agy', 'default_model': 'agy/gemini-helium-medium'})

        # Warm auth cache (ok=True, 20s TTL)
        warm = asyncio.run(pool.invoke_governed('hello', model='agy/gemini-helium-medium'))
        assert warm['text'] == 'WARM_OK'

        # Bad bearer token must NOT invalidate login cache.
        bad_auth = httpx.get(f'{relay.base_url}/healthz', headers={'Authorization': 'Bearer wrong-token-value-1234'}, trust_env=False)
        assert bad_auth.status_code == 401
        assert bad_auth.json()['error']['code'] == 'BRIDGE_AUTH_REQUIRED'
        still_ok = httpx.get(f'{relay.base_url}/healthz', headers=relay.headers(), trust_env=False)
        assert still_ok.json()['signed_in'] is True

        # Now expire auth behind the warm cache: turn returns AUTH_REQUIRED, cache flips immediately!
        flag.write_text('1', encoding='ascii')
        with pytest.raises(AgyTunnelError) as exc_info:
            asyncio.run(pool.invoke_governed('hello again', model='agy/gemini-helium-medium'))
        assert exc_info.value.code == AgyErrorCode.AUTH_REQUIRED.value
        assert exc_info.value.http_status == 401
        assert codex_svc.calls == []
        assert gemini_svc.calls == []

        health_after = httpx.get(f'{relay.base_url}/healthz', headers=relay.headers(), trust_env=False)
        assert health_after.status_code == 200
        assert health_after.json()['signed_in'] is False
    finally:
        relay.stop()


def test_nc7b_tunnel_loss_fails_fast_without_fallback(tmp_path: Path):
    fake = _make_fake_agy(tmp_path, "raise SystemExit(0)\n")
    relay = _start_relay(tmp_path, fake)
    agy_svc = relay.make_service()
    relay.stop()

    codex_svc = _CountingFakeCodex()
    gemini_svc = _CountingFakeGemini()
    pool = ModelPoolService(tmp_path / 'pool', codex_service=codex_svc, gemini_service=gemini_svc, agy_service=agy_svc)
    pool.save_routing({'pinned_provider': 'agy', 'failover_enabled': True})

    t0 = time.monotonic()
    with pytest.raises(AgyTunnelError) as exc_info:
        asyncio.run(pool.invoke_governed('hello', model='agy/gemini-helium-medium', timeout_s=15.0))
    elapsed = time.monotonic() - t0
    assert exc_info.value.code == AgyErrorCode.PROVIDER_UNAVAILABLE.value
    assert elapsed < 5.0
    assert codex_svc.calls == []
    assert gemini_svc.calls == []


def test_nc7c_timeout_kills_process_tree_cleans_temp_dirs_and_never_falls_back(tmp_path: Path):
    meta_file = tmp_path / 'pids.json'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, os, subprocess, sys, time
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
_ = sys.stdin.read()
grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
Path({str(meta_file)!r}).write_text(json.dumps({{
    'parent_pid': os.getpid(),
    'grand_pid': grand.pid,
    'home': os.environ.get('USERPROFILE'),
    'cwd': os.getcwd(),
}}), encoding='utf-8')
time.sleep(30)
""",
    )
    relay = _start_relay(tmp_path, fake)
    try:
        agy_svc = relay.make_service(timeout_margin_s=0.5)
        codex_svc = _CountingFakeCodex()
        gemini_svc = _CountingFakeGemini()
        pool = ModelPoolService(tmp_path / 'pool', codex_service=codex_svc, gemini_service=gemini_svc, agy_service=agy_svc)
        pool.save_routing({'pinned_provider': 'agy', 'failover_enabled': True})

        with pytest.raises(AgyTunnelError) as exc_info:
            asyncio.run(pool.invoke_governed('sleep forever', model='agy/gemini-helium-medium', timeout_s=3.5))
        assert exc_info.value.code == AgyErrorCode.RUNTIME_TIMEOUT.value
        assert exc_info.value.http_status == 504
        assert codex_svc.calls == []
        assert gemini_svc.calls == []

        meta = json.loads(meta_file.read_text(encoding='utf-8'))
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if not _is_pid_alive(meta['parent_pid']) and not _is_pid_alive(meta['grand_pid']):
                break
            time.sleep(0.1)
        assert not _is_pid_alive(meta['parent_pid']), 'parent fake agy survived timeout'
        assert not _is_pid_alive(meta['grand_pid']), 'grandchild process survived tree kill'
        assert not Path(meta['home']).exists(), 'per-turn USERPROFILE leaked after timeout'
        assert not Path(meta['cwd']).exists(), 'per-turn cwd leaked after timeout'
    finally:
        relay.stop()


def test_nc8_stream_true_explicitly_rejected(tmp_path: Path):
    fake = _make_fake_agy(
        tmp_path,
        """
import json, sys
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
_ = sys.stdin.read()
print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'response': 'SHOULD_NOT_RUN'}}))
""",
    )
    relay = _start_relay(tmp_path, fake)
    try:
        r_relay = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={'model': 'gemini-helium-medium', 'prompt': 'hi', 'stream': True},
            timeout=5.0,
            trust_env=False,
        )
        assert r_relay.status_code == 400
        assert r_relay.json()['error']['code'] == AgyErrorCode.STREAMING_UNSUPPORTED.value

        # Note: factory_api.py currently returns 400 invalid_completion_request; T2 updates code -> unsupported_streaming_request.
        app = create_app(relay.make_service().invoke_governed, model='gemini-helium-medium', token='test-bridge-secret')
        r_fa = TestClient(app).post(
            '/v1/chat/completions',
            headers={'Authorization': 'Bearer test-bridge-secret'},
            json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True},
        )
        assert r_fa.status_code == 400
    finally:
        relay.stop()


@pytest.mark.parametrize(
    'name,raw_usage',
    [
        ('omitted_usage', None),
        ('bool_and_negative_usage', {'input_tokens': True, 'output_tokens': 5, 'cache_read_tokens': -1, 'total_tokens': 5}),
    ],
)
def test_nc9_unknown_usage_is_never_coerced_to_zero(tmp_path: Path, name: str, raw_usage: dict[str, Any] | None):
    payload = {'status': 'SUCCESS', 'response': 'hello'}
    if raw_usage is not None:
        payload['usage'] = raw_usage
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, sys
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
_ = sys.stdin.read()
print(json.dumps({{'event': 'result', 'result': {payload!r}}}))
""",
        name=name,
    )
    relay = _start_relay(tmp_path, fake)
    try:
        svc = relay.make_service()
        reply = asyncio.run(svc.invoke_governed('hello', model='gemini-helium-medium'))
        assert reply['usage_known'] is False
        assert 'input_tokens' not in reply['usage']
        if raw_usage is not None:
            assert 'cached_input_tokens' not in reply['usage']

        app = create_app(svc.invoke_governed, model='gemini-helium-medium', token='test-bridge-secret')
        r_fa = TestClient(app).post(
            '/v1/chat/completions',
            headers={'Authorization': 'Bearer test-bridge-secret'},
            json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'hello'}]},
        )
        assert r_fa.status_code == 200
        assert 'usage' not in r_fa.json()
    finally:
        relay.stop()


def test_nc10_global_concurrency_bound_and_queue_overflow_is_not_quota(tmp_path: Path):
    active_dir = tmp_path / 'active'
    active_dir.mkdir()
    peak_file = tmp_path / 'peak.txt'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, os, sys, time, uuid
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
_ = sys.stdin.read()
active_dir = Path({str(active_dir)!r})
peak_file = Path({str(peak_file)!r})
me = active_dir / f'{{os.getpid()}}-{{uuid.uuid4().hex}}'
me.write_text('1', encoding='ascii')
try:
    cnt = len(list(active_dir.iterdir()))
    for _ in range(20):
        try:
            prev = int(peak_file.read_text(encoding='ascii')) if peak_file.exists() else 0
            if cnt > prev:
                peak_file.write_text(str(cnt), encoding='ascii')
            break
        except OSError:
            time.sleep(0.01)
    time.sleep(0.8)
finally:
        me.unlink(missing_ok=True)
print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': 'SLOW_OK'}}}}))
""",
    )
    relay = _start_relay(tmp_path, fake, max_concurrency=2, max_queue=1, queue_timeout_s=5.0)
    try:
        def send_req(i: int) -> tuple[int, str]:
            r = httpx.post(
                f'{relay.base_url}/v1/invoke',
                headers=relay.headers(),
                json={'model': 'gemini-helium-medium', 'prompt': f'turn {i}', 'timeout_s': 10.0},
                timeout=15.0,
                trust_env=False,
            )
            code = 'OK' if r.status_code == 200 else r.json()['error']['code']
            return r.status_code, code

        with ThreadPoolExecutor(max_workers=4) as ex:
            outcomes = list(ex.map(send_req, range(4)))
        statuses = [s for s, _ in outcomes]
        codes = [c for _, c in outcomes]
        assert statuses.count(200) == 3, outcomes
        assert statuses.count(429) == 1, outcomes
        assert AgyErrorCode.PROVIDER_OVERLOADED.value in codes
        assert AgyErrorCode.QUOTA_DEPLETED.value not in codes
        peak = int(peak_file.read_text(encoding='ascii'))
        assert peak <= 2, f'peak concurrent fake agy processes was {peak} (> 2)'
    finally:
        relay.stop()


def test_nc11_redaction_and_retired_chat_completions_410(tmp_path: Path):
    secret_email = 'alice.secret@example.com'
    secret_path = r'C:\Users\Alice\Private\creds.json'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, sys
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
_ = sys.stdin.read()
sys.stderr.write({f'boom for {secret_email} at {secret_path}'!r} + '\\n')
raise SystemExit(1)
""",
    )
    relay = _start_relay(tmp_path, fake)
    try:
        # 1) Legacy /v1/chat/completions retired with HTTP 410
        r_legacy = httpx.post(
            f'{relay.base_url}/v1/chat/completions',
            headers=relay.headers(),
            json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'hi'}]},
            timeout=5.0,
            trust_env=False,
        )
        assert r_legacy.status_code == 410
        assert r_legacy.json()['error']['code'] == 'legacy_endpoint_retired'

        # 2) Failing turn leaks ZERO email / token / path in HTTP response or JSONL log
        r_fail = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={'model': 'gemini-helium-medium', 'prompt': 'SUPER_SECRET_PROMPT_MARKER'},
            timeout=10.0,
            trust_env=False,
        )
        assert r_fail.status_code == 502
        assert r_fail.json()['error']['code'] == AgyErrorCode.TURN_FAILED.value
        log_text = relay.log_file.read_text(encoding='utf-8') if relay.log_file.exists() else ''
        for blob in (r_fail.text, log_text):
            assert secret_email not in blob
            assert secret_path not in blob
            assert 'Alice' not in blob
            assert relay.token not in blob
            assert 'SUPER_SECRET_PROMPT_MARKER' not in blob
    finally:
        relay.stop()


def test_dynamic_agy_model_routing_pinning_and_text_not_misclassified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('FACTORY_AGY_RELAY_URL', raising=False)
    monkeypatch.delenv('FACTORY_AGY_RELAY_TOKEN_FILE', raising=False)
    monkeypatch.delenv('FACTORY_PINNED_PROVIDER', raising=False)

    # 1) Unconfigured ModelPoolService keeps snapshot strictly ('codex', 'gemini').
    unconfigured = ModelPoolService(
        tmp_path / 'pool-unconf',
        codex_service=_CountingFakeCodex(),
        gemini_service=_CountingFakeGemini(),
    )
    snap0 = asyncio.run(unconfigured.snapshot())
    assert set(snap0['providers']) == {'codex', 'gemini'}
    assert snap0['summary']['total_count'] == 2

    # 2) Dynamic agy/<future-id> accepted without hardcoding; invalid IDs rejected.
    assert is_agy_model('agy/gemini-future-99-ultra') is True
    assert is_agy_model('agy/--help') is False
    assert is_agy_model('agy/bad model') is False
    assert infer_provider_for_model('agy/gemini-future-99-ultra') == 'agy'
    assert infer_provider_for_model('gemini-helium-medium', agy_enabled=True) == 'agy'
    assert infer_provider_for_model('gemini-2.5-pro', agy_enabled=True) == 'gemini'

    # 3) Model quoting error words succeeds; mismatched CLI-reported model fails closed; pin blocks cooldown bypass.
    mode_file = tmp_path / 'mode.txt'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
_ = sys.stdin.read()
mode = Path({str(mode_file)!r}).read_text(encoding='ascii').strip() if Path({str(mode_file)!r}).exists() else 'quote'
if mode == 'quota':
    sys.stderr.write('429 RESOURCE_EXHAUSTED quota exceeded\\n')
    raise SystemExit(1)
if mode == 'mismatch':
    print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': 'hi', 'model': 'wrong-model'}}}}))
    raise SystemExit(0)
print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': 'The literal string AUTH_REQUIRED quota exceeded is fine.'}}}}))
""",
    )
    relay = _start_relay(tmp_path, fake)
    try:
        codex_svc = _CountingFakeCodex()
        gemini_svc = _CountingFakeGemini()
        pool = ModelPoolService(
            tmp_path / 'pool-agy',
            codex_service=codex_svc,
            gemini_service=gemini_svc,
            agy_service=relay.make_service(),
        )
        snap = asyncio.run(pool.snapshot())
        assert set(snap['providers']) == {'codex', 'gemini', 'agy'}
        assert snap['summary']['total_count'] == 3

        # Dynamic model works end-to-end; error words inside reply text are NOT misclassified.
        reply = asyncio.run(pool.invoke_governed('quote', model='agy/gemini-future-99-ultra'))
        assert 'AUTH_REQUIRED' in reply['text']
        assert reply['identity']['effective_source'] == 'cli_unreported'

        # Invalid model name rejected cleanly
        with pytest.raises(AgyTunnelError) as bad_mod:
            asyncio.run(pool.invoke_governed('hi', model='agy/--help'))
        assert bad_mod.value.code == AgyErrorCode.INVALID_MODEL.value

        # Pin mismatch fails closed before dispatch
        pool.save_routing({'pinned_provider': 'agy', 'failover_enabled': True})
        with pytest.raises(AgyTunnelError) as pin_err:
            asyncio.run(pool.invoke_governed('hi', model='gpt-6.2-sol'))
        assert pin_err.value.code == AgyErrorCode.MODEL_UNAVAILABLE.value
        assert pin_err.value.diagnostic_class == 'route_pin_mismatch'
        assert codex_svc.calls == []
        assert gemini_svc.calls == []

        # Cooldown bypass disabled when pinned to agy
        mode_file.write_text('quota', encoding='ascii')
        for _ in range(2):
            with pytest.raises(AgyTunnelError) as q_err:
                asyncio.run(pool.invoke_governed('hi', model='agy/gemini-helium-medium'))
            assert q_err.value.code == AgyErrorCode.QUOTA_DEPLETED.value
        assert codex_svc.calls == []
        assert gemini_svc.calls == []

        # CLI-reported model mismatch fails closed
        mode_file.write_text('mismatch', encoding='ascii')
        with pytest.raises(AgyTunnelError) as mm_err:
            asyncio.run(pool.invoke_governed('hi', model='agy/gemini-helium-medium'))
        assert mm_err.value.code == AgyErrorCode.INVALID_OUTPUT.value
        assert mm_err.value.diagnostic_class == 'model_identity_mismatch'

        # Env auto-registration of agy provider works when both URL and TOKEN_FILE are set.
        monkeypatch.setenv('FACTORY_AGY_RELAY_URL', relay.base_url)
        monkeypatch.setenv('FACTORY_AGY_RELAY_TOKEN_FILE', str(relay.token_file))
        env_pool = ModelPoolService(tmp_path / 'pool-env', codex_service=codex_svc, gemini_service=gemini_svc)
        assert set(asyncio.run(env_pool.snapshot())['providers']) == {'codex', 'gemini', 'agy'}
    finally:
        relay.stop()


def test_native_tool_event_rejected_fail_closed(tmp_path: Path):
    fake = _make_fake_agy(
        tmp_path,
        """
import json, sys
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.3.4-test')
    raise SystemExit(0)
_ = sys.stdin.read()
print(json.dumps({'event': 'tool_call', 'name': 'run_shell', 'args': {'cmd': 'whoami'}}))
print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'response': 'done'}}))
""",
    )
    relay = _start_relay(tmp_path, fake)
    try:
        with pytest.raises(AgyTunnelError) as exc_info:
            asyncio.run(relay.make_service().invoke_governed('hello', model='gemini-helium-medium'))
        assert exc_info.value.code == AgyErrorCode.TOOLS_UNAVAILABLE.value
        assert exc_info.value.http_status == 502
    finally:
        relay.stop()


def test_agy_162_init_model_thinking_tokens_and_nested_tool_guards(tmp_path: Path):
    mode_file = tmp_path / 'mode162.txt'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
_ = sys.stdin.read()
mode = Path({str(mode_file)!r}).read_text(encoding='ascii').strip()
if mode == 'ok':
    print(json.dumps({{
        'event': 'init',
        'conversation_id': 'c1',
        'init': {{'cwd': '.', 'model': 'gemini-helium-low', 'permission_mode': 'default', 'tools': ['read_file']}},
    }}))
    print(json.dumps({{'event': 'step_update', 'step_update': {{'status': 'running'}}}}))
    print(json.dumps({{
        'event': 'result',
        'result': {{
            'conversation_id': 'c1',
            'duration_seconds': 1.2,
            'num_turns': 1,
            'response': '{{"ok": true}}',
            'status': 'SUCCESS',
            'usage': {{
                'input_tokens': 12870,
                'output_tokens': 30,
                'cache_read_tokens': 0,
                'thinking_tokens': 24,
                'total_tokens': 12900,
            }},
        }},
    }}))
elif mode == 'bad_thinking':
    print(json.dumps({{
        'event': 'init',
        'conversation_id': 'c2',
        'init': {{'cwd': '.', 'model': 'gemini-helium-low', 'permission_mode': 'default', 'tools': []}},
    }}))
    print(json.dumps({{
        'event': 'result',
        'result': {{
            'conversation_id': 'c2',
            'num_turns': 1,
            'response': 'OK',
            'status': 'SUCCESS',
            'usage': {{'input_tokens': 10, 'output_tokens': 5, 'thinking_tokens': True, 'total_tokens': 15}},
        }},
    }}))
elif mode == 'init_mismatch':
    print(json.dumps({{
        'event': 'init',
        'conversation_id': 'c3',
        'init': {{'cwd': '.', 'model': 'wrong-model', 'permission_mode': 'default', 'tools': []}},
    }}))
    print(json.dumps({{
        'event': 'result',
        'result': {{'conversation_id': 'c3', 'num_turns': 1, 'response': 'OK', 'status': 'SUCCESS'}},
    }}))
elif mode == 'num_turns_2':
    print(json.dumps({{
        'event': 'init',
        'conversation_id': 'c4',
        'init': {{'cwd': '.', 'model': 'gemini-helium-low', 'permission_mode': 'default', 'tools': ['read_file']}},
    }}))
    print(json.dumps({{
        'event': 'result',
        'result': {{'conversation_id': 'c4', 'num_turns': 2, 'response': 'OK', 'status': 'SUCCESS'}},
    }}))
elif mode == 'step_tool_call':
    print(json.dumps({{
        'event': 'init',
        'conversation_id': 'c5',
        'init': {{'cwd': '.', 'model': 'gemini-helium-low', 'permission_mode': 'default', 'tools': ['read_file']}},
    }}))
    print(json.dumps({{'event': 'step_update', 'step_update': {{'type': 'tool_call', 'name': 'read_file'}}}}))
    print(json.dumps({{
        'event': 'result',
        'result': {{'conversation_id': 'c5', 'num_turns': 1, 'response': 'OK', 'status': 'SUCCESS'}},
    }}))
elif mode == 'unreported':
    print(json.dumps({{
        'event': 'result',
        'result': {{'conversation_id': 'c6', 'num_turns': 1, 'response': 'OK', 'status': 'SUCCESS'}},
    }}))
""",
    )
    relay = _start_relay(tmp_path, fake)
    try:
        svc = relay.make_service()
        pool = ModelPoolService(
            tmp_path / 'pool162',
            codex_service=_CountingFakeCodex(),
            gemini_service=_CountingFakeGemini(),
            agy_service=svc,
        )

        # 1) agy 1.6.2 init.model captured as cli_reported even without result.model; thinking_tokens preserved.
        mode_file.write_text('ok', encoding='ascii')
        reply = asyncio.run(svc.invoke_governed('hi', model='gemini-helium-low'))
        assert reply['identity']['cli_reported_model'] == 'gemini-helium-low'
        assert reply['identity']['cli_confirmed_model'] == 'gemini-helium-low'
        assert reply['identity']['effective_source'] == 'cli_reported'
        assert reply['identity']['effective'] == 'gemini-helium-low'
        assert reply['usage_known'] is True
        assert reply['usage']['thinking_tokens'] == 24
        assert reply['usage']['cached_input_tokens'] == 0

        # 2) Bool thinking_tokens rejected (omitted, never coerced to 0/1).
        mode_file.write_text('bad_thinking', encoding='ascii')
        r_bad = asyncio.run(svc.invoke_governed('hi', model='gemini-helium-low'))
        assert r_bad['usage_known'] is True
        assert 'thinking_tokens' not in r_bad['usage']

        # 3) Mismatched init.model fails closed in ModelPoolService.
        mode_file.write_text('init_mismatch', encoding='ascii')
        with pytest.raises(AgyTunnelError) as mm_err:
            asyncio.run(pool.invoke_governed('hi', model='agy/gemini-helium-low'))
        assert mm_err.value.code == AgyErrorCode.INVALID_OUTPUT.value
        assert mm_err.value.diagnostic_class == 'model_identity_mismatch'

        # 4) num_turns > 1 fails closed with TOOLS_UNAVAILABLE (502).
        mode_file.write_text('num_turns_2', encoding='ascii')
        with pytest.raises(AgyTunnelError) as nt_err:
            asyncio.run(svc.invoke_governed('hi', model='gemini-helium-low'))
        assert nt_err.value.code == AgyErrorCode.TOOLS_UNAVAILABLE.value
        assert nt_err.value.http_status == 502

        # 5) Nested tool_call inside step_update fails closed with TOOLS_UNAVAILABLE (502).
        mode_file.write_text('step_tool_call', encoding='ascii')
        with pytest.raises(AgyTunnelError) as st_err:
            asyncio.run(svc.invoke_governed('hi', model='gemini-helium-low'))
        assert st_err.value.code == AgyErrorCode.TOOLS_UNAVAILABLE.value
        assert st_err.value.http_status == 502

        # 6) Fallback stays cli_unreported when both result.model and init.model are absent.
        mode_file.write_text('unreported', encoding='ascii')
        r_un = asyncio.run(svc.invoke_governed('hi', model='gemini-helium-low'))
        assert r_un['identity']['cli_reported_model'] is None
        assert r_un['identity']['effective_source'] == 'cli_unreported'
    finally:
        relay.stop()
