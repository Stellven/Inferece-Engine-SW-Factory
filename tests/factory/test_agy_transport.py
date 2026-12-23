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
            assert node.value not in {'-p', '--print', '--resume', '--continue'}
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


# =============================================================================
# Wave 3.5 (T8 review #55) regression tests: B1, H1, H4, H5, H6, M5
# =============================================================================

START_TUNNEL_SCRIPT = Path(r'C:\Users\HuaWeiClient\.local\bin\bluezone-agy\start_agy_tunnel.ps1')
BLUEZONE_SCRIPT = Path(r'C:\Users\HuaWeiClient\.local\bin\bluezone.ps1')


def _find_free_port() -> int:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def _load_relay_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location('agy_relay_under_test', RELAY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _start_mock_http_server(handler_cls):
    from http.server import ThreadingHTTPServer
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler_cls)
    host, port = server.server_address[0], server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f'http://{host}:{port}', thread


def _ps_ast_errors(ps_path: Path) -> list[str]:
    script = (
        f"$tokens = $null; $errs = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{str(ps_path)}', [ref]$tokens, [ref]$errs) | Out-Null; "
        f"if ($errs) {{ $errs | ForEach-Object {{ Write-Output $_.Message }}; exit 1 }}"
    )
    proc = subprocess.run(
        ['powershell', '-NoProfile', '-Command', script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        return [ln for ln in (proc.stdout + '\n' + proc.stderr).splitlines() if ln.strip()]
    return []


@pytest.mark.skipif(os.name != 'nt', reason='Windows PowerShell launcher tests')
def test_b1_start_agy_tunnel_ast_no_duplicate_nul_and_real_isolated_check(tmp_path: Path):
    assert START_TUNNEL_SCRIPT.is_file()
    assert BLUEZONE_SCRIPT.is_file()
    assert _ps_ast_errors(START_TUNNEL_SCRIPT) == []
    assert _ps_ast_errors(BLUEZONE_SCRIPT) == []

    # Static check: never redirect stdout and stderr to the same NUL destination.
    src = START_TUNNEL_SCRIPT.read_text(encoding='utf-8')
    assert not (
        '-RedirectStandardOutput "NUL"' in src and '-RedirectStandardError "NUL"' in src
    ), 'start_agy_tunnel.ps1 still redirects stdout and stderr to identical NUL path'

    # Test-RelayReady must reject signed_in=false even when ok=true and protocol=agy-relay/1.
    from http.server import BaseHTTPRequestHandler
    class _SignedOutHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_GET(self):
            raw = json.dumps({'ok': True, 'protocol': 'agy-relay/1', 'signed_in': False}).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, base_url, _ = _start_mock_http_server(_SignedOutHandler)
    try:
        port = int(base_url.rsplit(':', 1)[1])
        ps_check = (
            f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{str(START_TUNNEL_SCRIPT)}', [ref]$null, [ref]$null); "
            f"$fn = $ast.Find({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Test-RelayReady' }}, $true); "
            f"if (-not $fn) {{ exit 2 }}; "
            f"Invoke-Expression $fn.Extent.Text; "
            f"$r = Test-RelayReady -ListenPort {port} -Bearer 'tok-0123456789abcdef'; "
            f"if ($r) {{ Write-Output 'READY_TRUE' }} else {{ Write-Output 'READY_FALSE' }}"
        )
        res = subprocess.run(['powershell', '-NoProfile', '-Command', ps_check], capture_output=True, text=True, timeout=15, check=False)
        assert res.returncode == 0, res.stderr
        assert 'READY_FALSE' in res.stdout, f'Test-RelayReady accepted signed_in=false: {res.stdout!r}'
    finally:
        srv.shutdown()
        srv.server_close()

    # Real start_agy_tunnel.ps1 -CheckOnly exercises isolated login --status, ACL token file, relay startup,
    # authenticated /healthz with signed_in=true, and clean exit with zero leaked email/token/files.
    auth_capture = tmp_path / 'auth_env.json'
    real_home = os.environ.get('USERPROFILE', '')
    fake_agy = _make_fake_agy(
        tmp_path,
        f"""
import json, os, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    Path({str(auth_capture)!r}).write_text(json.dumps({{
        'userprofile': os.environ.get('USERPROFILE'),
        'has_secret_env': 'PARENT_SECRET_B1' in os.environ,
        'has_bridge_tok': 'AGY_BRIDGE_TOKEN' in os.environ,
    }}), encoding='utf-8')
    print('signed in as leaked.b1@example.com')
    sys.stderr.write('stderr.b1@example.com\\n')
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
raise SystemExit(1)
""",
        name='fake_agy_b1',
    )
    free_port = _find_free_port()
    token_dir = tmp_path / 'tokdir'
    token_dir.mkdir()
    run_token = token_dir / 'per-run.token'
    env = dict(os.environ)
    env['AGY_BIN'] = str(fake_agy)
    env['PARENT_SECRET_B1'] = 'do-not-leak'
    proc = subprocess.run(
        [
            'powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
            '-File', str(START_TUNNEL_SCRIPT),
            '-Port', str(free_port),
            '-TokenFile', str(run_token),
            '-CheckOnly',
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    combined = proc.stdout + '\n' + proc.stderr
    assert proc.returncode == 0, f'start_agy_tunnel.ps1 -CheckOnly failed: {combined}'
    assert 'leaked.b1@example.com' not in combined
    assert 'stderr.b1@example.com' not in combined
    assert not run_token.exists(), 'token file was not cleaned up after -CheckOnly'
    seen = json.loads(auth_capture.read_text(encoding='utf-8'))
    assert seen['userprofile'] and Path(seen['userprofile']).resolve() != Path(real_home).resolve()
    assert seen['has_secret_env'] is False
    assert seen['has_bridge_tok'] is False


def test_h1_base_url_loopback_only_and_token_file_custody(tmp_path: Path):
    tok_file = tmp_path / 'valid.token'
    tok_file.write_text(secrets.token_hex(32), encoding='ascii')

    # Non-loopback URLs MUST be rejected even over https://.
    for bad_url in ('https://example.com', 'https://10.0.0.5:48888', 'https://attacker.invalid:443', 'http://10.0.0.5:48888'):
        with pytest.raises(ValueError):
            AgyTunnelConfig(base_url=bad_url, token_file=tok_file)

    for good_url in ('http://127.0.0.1:48888', 'http://[::1]:48888', 'https://localhost:48888'):
        cfg = AgyTunnelConfig(base_url=good_url, token_file=tok_file)
        assert cfg.base_url == good_url

    # Directory token path rejected.
    dir_path = tmp_path / 'as_dir'
    dir_path.mkdir()
    with pytest.raises(AgyTunnelError) as dir_err:
        AgyTunnelTransport(AgyTunnelConfig(base_url='http://127.0.0.1:48888', token_file=dir_path))._read_token()
    assert dir_err.value.code == AgyErrorCode.BRIDGE_AUTH_REQUIRED.value

    # Oversized token file rejected.
    big_tok = tmp_path / 'big.token'
    big_tok.write_text('a' * 5000, encoding='ascii')
    with pytest.raises(AgyTunnelError) as big_err:
        AgyTunnelTransport(AgyTunnelConfig(base_url='http://127.0.0.1:48888', token_file=big_tok))._read_token()
    assert big_err.value.code == AgyErrorCode.BRIDGE_AUTH_REQUIRED.value

    # Real reparse-point / junction ancestor or symlink rejected.
    if os.name == 'nt':
        real_dir = tmp_path / 'real_tok_dir'
        real_dir.mkdir()
        (real_dir / 'tok').write_text(secrets.token_hex(32), encoding='ascii')
        junction = tmp_path / 'junction_dir'
        mk = subprocess.run(['cmd', '/c', 'mklink', '/J', str(junction), str(real_dir)], capture_output=True, text=True, check=False)
        assert mk.returncode == 0, mk.stderr
        # Passing a token inside a junction directory or a file symlink must be rejected.
        with pytest.raises(AgyTunnelError) as j_err:
            AgyTunnelTransport(AgyTunnelConfig(base_url='http://127.0.0.1:48888', token_file=junction / 'tok'))._read_token()
        assert j_err.value.code == AgyErrorCode.BRIDGE_AUTH_REQUIRED.value
    else:
        link = tmp_path / 'tok.link'
        link.symlink_to(tok_file)
        with pytest.raises(AgyTunnelError) as s_err:
            AgyTunnelTransport(AgyTunnelConfig(base_url='http://127.0.0.1:48888', token_file=link))._read_token()
        assert s_err.value.code == AgyErrorCode.BRIDGE_AUTH_REQUIRED.value


@pytest.mark.skipif(os.name != 'nt', reason='Windows launcher and bluezone.ps1 checks')
def test_h1_bluezone_no_temp_fallback_unverified_listener_and_refuse_overwrite(tmp_path: Path):
    from http.server import BaseHTTPRequestHandler
    seen_auth: list[str] = []

    class _SpyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_GET(self):
            auth = self.headers.get('Authorization', '')
            if auth:
                seen_auth.append(auth)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            raw = b'{"ok":true,"protocol":"agy-relay/1","signed_in":true}'
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, base_url, _ = _start_mock_http_server(_SpyHandler)
    try:
        port = int(base_url.rsplit(':', 1)[1])
        fake_localappdata = tmp_path / 'localappdata'
        fake_temp = tmp_path / 'temp'
        (fake_localappdata / 'bluezone').mkdir(parents=True)
        fake_temp.mkdir(parents=True)
        legacy_secret = 'legacy-temp-secret-' + secrets.token_hex(16)
        (fake_temp / 'agy-bridge-token.txt').write_text(legacy_secret, encoding='ascii')

        env = dict(os.environ)
        env['LOCALAPPDATA'] = str(fake_localappdata)
        env['TEMP'] = str(fake_temp)
        env['TMP'] = str(fake_temp)
        proc = subprocess.run(
            ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(BLUEZONE_SCRIPT), '-Action', 'status', '-AgyPort', str(port)],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert seen_auth == [], f'bluezone.ps1 sent bearer token to unverified listener / used legacy TEMP fallback: {seen_auth}'
        assert legacy_secret not in (proc.stdout + proc.stderr)
    finally:
        srv.shutdown()
        srv.server_close()

    # start_agy_tunnel.ps1 MUST refuse to overwrite an existing token file.
    existing = tmp_path / 'preexisting.token'
    existing.write_text('KEEP_ME_UNTOUCHED', encoding='ascii')
    fake_agy = _make_fake_agy(tmp_path, "raise SystemExit(0)\n", name='fake_agy_h1')
    env2 = dict(os.environ)
    env2['AGY_BIN'] = str(fake_agy)
    res = subprocess.run(
        [
            'powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
            '-File', str(START_TUNNEL_SCRIPT),
            '-Port', str(_find_free_port()),
            '-TokenFile', str(existing),
            '-CheckOnly',
        ],
        env=env2,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res.returncode != 0
    assert existing.read_text(encoding='ascii') == 'KEEP_ME_UNTOUCHED'


def test_h4_strict_identity_envelope_and_nullable_health_counters(tmp_path: Path):
    from http.server import BaseHTTPRequestHandler
    tok_file = tmp_path / 'h4.token'
    tok_file.write_text(secrets.token_hex(32), encoding='ascii')
    os.chmod(tok_file, 0o600)
    state: dict[str, Any] = {'health': {}, 'invoke': {}}

    class _MockRelay(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_GET(self):
            raw = json.dumps(state['health']).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        def do_POST(self):
            length = int(self.headers.get('Content-Length', '0'))
            _ = self.rfile.read(length)
            raw = json.dumps(state['invoke']).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, base_url, _ = _start_mock_http_server(_MockRelay)
    try:
        transport = AgyTunnelTransport(AgyTunnelConfig(base_url=base_url, token_file=tok_file))

        # Missing health counters stay None (never coerced to 0).
        state['health'] = {'ok': True, 'protocol': 'agy-relay/1', 'signed_in': True}
        h_missing = asyncio.run(transport.health())
        assert h_missing['active_turns'] is None
        assert h_missing['queued_turns'] is None
        assert h_missing['max_concurrency'] is None

        # Explicit zero stays 0.
        state['health'] = {'ok': True, 'protocol': 'agy-relay/1', 'signed_in': True, 'active_turns': 0, 'queued_turns': 0, 'max_concurrency': 4}
        h_zero = asyncio.run(transport.health())
        assert h_zero['active_turns'] == 0
        assert h_zero['queued_turns'] == 0
        assert h_zero['max_concurrency'] == 4

        valid_identity = {
            'provider': 'agy',
            'transport': 'agy-stream-json-stdin',
            'transport_version': '1.6.2',
            'bridge_sha256': 'abc',
            'requested': 'gemini-helium-low',
            'cli_reported_model': 'gemini-helium-low',
            'effective_source': 'cli_reported',
        }
        bad_payloads = [
            ('missing_identity', {'request_id': 'w1', 'text': 'hi', 'usage': {}}),
            ('wrong_provider', {'request_id': 'w1', 'text': 'hi', 'usage': {}, 'identity': {**valid_identity, 'provider': 'codex'}}),
            ('wrong_requested', {'request_id': 'w1', 'text': 'hi', 'usage': {}, 'identity': {**valid_identity, 'requested': 'other-model'}}),
            ('malformed_reported', {'request_id': 'w1', 'text': 'hi', 'usage': {}, 'identity': {**valid_identity, 'cli_reported_model': 'bad model!'}}),
            ('int_reported', {'request_id': 'w1', 'text': 'hi', 'usage': {}, 'identity': {**valid_identity, 'cli_reported_model': 123}}),
            ('source_mismatch', {'request_id': 'w1', 'text': 'hi', 'usage': {}, 'identity': {**valid_identity, 'effective_source': 'cli_unreported'}}),
            ('wire_id_mismatch', {'request_id': 'wrong', 'text': 'hi', 'usage': {}, 'identity': valid_identity}),
        ]
        for label, payload in bad_payloads:
            state['invoke'] = payload
            with pytest.raises(AgyTunnelError, match='INVALID_OUTPUT') as exc_info:
                asyncio.run(transport.invoke_text('hi', model='gemini-helium-low', wire_id='w1'))
            assert exc_info.value.code == AgyErrorCode.INVALID_OUTPUT.value, label

        # Relay-level malformed/conflicting init.model vs result.model fail closed with INVALID_OUTPUT.
        mode_file = tmp_path / 'h4_mode.txt'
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
if mode == 'bad_init':
    print(json.dumps({{'event': 'init', 'init': {{'model': 'bad model!'}}}}))
    print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': 'OK'}}}}))
elif mode == 'bad_result':
    print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': 'OK', 'model': 42}}}}))
elif mode == 'conflict':
    print(json.dumps({{'event': 'init', 'init': {{'model': 'gemini-helium-low'}}}}))
    print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': 'OK', 'model': 'gemini-helium-medium'}}}}))
elif mode == 'tokens':
    print(json.dumps({{'event': 'init', 'init': {{'model': 'gemini-helium-low'}}}}))
    print(json.dumps({{'event': 'result', 'result': {{
        'status': 'SUCCESS', 'response': 'OK', 'model': 'gemini-helium-low',
        'usage': {{'input_tokens': 10, 'output_tokens': 5, 'thinking_tokens': 7, 'total_tokens': 22}},
    }}}}))
""",
            name='fake_agy_h4',
        )
        relay = _start_relay(tmp_path, fake)
        try:
            svc = relay.make_service()
            for bad_mode in ('bad_init', 'bad_result', 'conflict'):
                mode_file.write_text(bad_mode, encoding='ascii')
                with pytest.raises(AgyTunnelError) as err:
                    asyncio.run(svc.invoke_governed('hi', model='gemini-helium-low'))
                assert err.value.code == AgyErrorCode.INVALID_OUTPUT.value, bad_mode
                assert err.value.http_status == 502, bad_mode

            mode_file.write_text('tokens', encoding='ascii')
            ok = asyncio.run(svc.invoke_governed('hi', model='gemini-helium-low'))
            assert ok['usage']['thinking_tokens'] == 7
            assert ok['usage']['total_tokens'] == 22
        finally:
            relay.stop()
    finally:
        srv.shutdown()
        srv.server_close()


def test_h5_minimal_allowlisted_env_for_agy(tmp_path: Path):
    capture = tmp_path / 'env_keys.json'
    extra_path_dir = tmp_path / 'dev-tools-bin'
    extra_path_dir.mkdir()
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, os, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
_ = sys.stdin.read()
Path({str(capture)!r}).write_text(json.dumps({{
    'keys': sorted(os.environ.keys()),
    'path': os.environ.get('PATH', ''),
    'userprofile': os.environ.get('USERPROFILE', ''),
    'appdata': os.environ.get('APPDATA', ''),
    'localappdata': os.environ.get('LOCALAPPDATA', ''),
    'temp': os.environ.get('TEMP', ''),
}}), encoding='utf-8')
print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': 'OK'}}}}))
""",
        name='fake_agy_h5',
    )
    extra = {
        'ANTIGRAVITY_CSRF_TOKEN': 'secret-csrf',
        'CUSTOM_PARENT_SECRET': 'secret-parent',
        'OPENAI_API_KEY': 'sk-secret',
        'GEMINI_API_KEY': 'gm-secret',
        'PATH': str(extra_path_dir) + os.pathsep + os.environ.get('PATH', ''),
    }
    relay = _start_relay(tmp_path, fake, extra_env=extra)
    try:
        res = asyncio.run(relay.make_service().invoke_governed('hi', model='gemini-helium-low'))
        assert res['text'] == 'OK'
        seen = json.loads(capture.read_text(encoding='utf-8'))
        keys = set(seen['keys'])
        for forbidden in ('ANTIGRAVITY_CSRF_TOKEN', 'CUSTOM_PARENT_SECRET', 'OPENAI_API_KEY', 'GEMINI_API_KEY', 'AGY_BRIDGE_TOKEN'):
            assert forbidden not in keys, f'leaked env key {forbidden}'
        assert str(extra_path_dir).lower() not in seen['path'].lower()
        home_p = Path(seen['userprofile']).resolve()
        for sub_key in ('appdata', 'localappdata', 'temp'):
            if seen[sub_key]:
                assert home_p in Path(seen[sub_key]).resolve().parents, f'{sub_key} not isolated under per-turn home'
    finally:
        relay.stop()


def test_h6_auth_generation_race_timeout_output_cap_orphan_kill_and_m5_413(tmp_path: Path):
    mod = _load_relay_module()

    # 1) AuthGate single-flight + stale ok cannot overwrite invalidate().
    count_file = tmp_path / 'auth_count.txt'
    gate_flag = tmp_path / 'release_auth.flag'
    fake_slow_auth = _make_fake_agy(
        tmp_path,
        f"""
import sys, time
from pathlib import Path
cnt_p = Path({str(count_file)!r})
flag_p = Path({str(gate_flag)!r})
if sys.argv[1:3] == ['login', '--status']:
    prev = int(cnt_p.read_text(encoding='ascii')) if cnt_p.exists() else 0
    cnt_p.write_text(str(prev + 1), encoding='ascii')
    for _ in range(50):
        if flag_p.exists():
            break
        time.sleep(0.05)
    raise SystemExit(0)
raise SystemExit(0)
""",
        name='fake_auth_race',
    )
    gate = mod.AuthGate(str(fake_slow_auth), ok_ttl_s=20.0, fail_ttl_s=2.0)
    results: list[bool] = []
    def _run_check():
        results.append(gate.check(timeout_s=5.0))
    threads = [threading.Thread(target=_run_check) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.4)
    # Invalidate while the stale probe is in flight!
    gate.invalidate()
    gate_flag.write_text('go', encoding='ascii')
    for t in threads:
        t.join(timeout=6.0)
    # Only one subprocess should have been spawned for the concurrent miss burst,
    # and the stale ok=True probe MUST NOT leave the cache marked ok=True.
    assert int(count_file.read_text(encoding='ascii')) == 1, 'concurrent auth misses launched multiple subprocesses'
    assert gate._ok is False, 'stale ok probe overwrote invalidate()'

    # 2) Auth probe timeout raises RUNTIME_TIMEOUT (NOT AUTH_REQUIRED / False).
    fake_hang_auth = _make_fake_agy(
        tmp_path,
        """
import sys, time
if sys.argv[1:3] == ['login', '--status']:
    time.sleep(5)
    raise SystemExit(0)
raise SystemExit(0)
""",
        name='fake_auth_timeout',
    )
    hang_gate = mod.AuthGate(str(fake_hang_auth), ok_ttl_s=20.0, fail_ttl_s=2.0)
    with pytest.raises(mod.AgyRelayError) as t_err:
        hang_gate.check(timeout_s=0.4)
    assert t_err.value.code == mod.AgyErrorCode.RUNTIME_TIMEOUT

    # End-to-end via relay HTTP: auth timeout -> HTTP 504 RUNTIME_TIMEOUT.
    relay_hang = _start_relay(tmp_path, fake_hang_auth)
    try:
        r_to = httpx.post(
            f'{relay_hang.base_url}/v1/invoke',
            headers=relay_hang.headers(),
            json={'model': 'gemini-helium-low', 'prompt': 'hi', 'timeout_s': 1.0},
            timeout=8.0,
            trust_env=False,
        )
        assert r_to.status_code == 504, f'expected 504 RUNTIME_TIMEOUT, got {r_to.status_code} {r_to.text}'
        assert r_to.json()['error']['code'] == 'RUNTIME_TIMEOUT'
    finally:
        relay_hang.stop()

    # 3) Parent exited early while grandchild lives: kill_process_tree MUST still reap grandchild.
    pid_file = tmp_path / 'orphan_grand.pid'
    spawner = _make_fake_agy(
        tmp_path,
        f"""
import subprocess, sys
from pathlib import Path
g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
Path({str(pid_file)!r}).write_text(str(g.pid), encoding='ascii')
raise SystemExit(0)
""",
        name='fake_orphan_spawner',
    )
    popen_kw: dict[str, Any] = {}
    if os.name == 'nt':
        popen_kw['creationflags'] = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
    else:
        popen_kw['start_new_session'] = True
    p = subprocess.Popen([str(spawner)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **popen_kw)
    job = mod.attach_job_object(p) if hasattr(mod, 'attach_job_object') else None
    p.wait(timeout=5)
    assert p.poll() is not None
    grand_pid = int(pid_file.read_text(encoding='ascii'))
    assert _is_pid_alive(grand_pid)
    if job is not None:
        mod.kill_process_tree(p, job)
    else:
        mod.kill_process_tree(p)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and _is_pid_alive(grand_pid):
        time.sleep(0.1)
    assert not _is_pid_alive(grand_pid), 'grandchild survived kill_process_tree after parent exited early'

    # 4) Subprocess stdout size cap + M5 413 PAYLOAD_TOO_LARGE semantics.
    fake_flood = _make_fake_agy(
        tmp_path,
        """
import sys
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
_ = sys.stdin.read()
chunk = 'X' * 65536
for _ in range(200):  # ~12.8 MiB (> 8 MiB cap)
    sys.stdout.write(chunk)
sys.stdout.flush()
""",
        name='fake_flood',
    )
    relay = _start_relay(tmp_path, fake_flood)
    try:
        r_flood = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={'model': 'gemini-helium-low', 'prompt': 'flood', 'timeout_s': 15.0},
            timeout=20.0,
            trust_env=False,
        )
        assert r_flood.status_code == 502, r_flood.text
        assert r_flood.json()['error']['code'] == 'INVALID_OUTPUT'

        # M5: oversized body returns HTTP 413 with PAYLOAD_TOO_LARGE (NOT INVALID_MESSAGES).
        import http.client
        hp = relay.base_url.split('://', 1)[1].split(':')
        conn = http.client.HTTPConnection(hp[0], int(hp[1]), timeout=5.0)
        conn.putrequest('POST', '/v1/invoke')
        conn.putheader('Authorization', f'Bearer {relay.token}')
        conn.putheader('Content-Type', 'application/json')
        conn.putheader('Content-Length', str(3 * 1024 * 1024))
        conn.endheaders()
        r413 = conn.getresponse()
        body413 = json.loads(r413.read().decode('utf-8'))
        conn.close()
        assert r413.status == 413
        assert body413['error']['code'] == 'PAYLOAD_TOO_LARGE'

        # Client preserves 413 PAYLOAD_TOO_LARGE via AgyTunnelTransport.
        with pytest.raises(AgyTunnelError) as e413:
            asyncio.run(relay.make_service().invoke_governed('A' * (2 * 1024 * 1024 + 128), model='gemini-helium-low'))
        assert e413.value.code == 'PAYLOAD_TOO_LARGE'
        assert e413.value.http_status == 413
    finally:
        relay.stop()

    # 5) Bounded HTTP worker threads reject excess simultaneous connections instead of unbounded spawning.
    assert hasattr(mod, 'BoundedThreadingHTTPServer'), 'agy_relay.py lacks BoundedThreadingHTTPServer'
    import socket
    class _SlowOkHandler(mod.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_GET(self):
            time.sleep(0.5)
            raw = b'{"ok":true}'
            self.send_response(200)
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    bsrv = mod.BoundedThreadingHTTPServer(('127.0.0.1', 0), _SlowOkHandler, max_workers=2)
    bport = bsrv.server_address[1]
    bt = threading.Thread(target=bsrv.serve_forever, daemon=True)
    bt.start()
    try:
        def _hit(_: int) -> int:
            try:
                r = httpx.get(f'http://127.0.0.1:{bport}/healthz', timeout=3.0, trust_env=False)
                return r.status_code
            except httpx.HTTPError:
                return 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            codes = list(ex.map(_hit, range(6)))
        assert any(c in (429, 503) for c in codes), f'expected overload rejection above max_workers=2, got {codes}'
    finally:
        bsrv.shutdown()
        bsrv.server_close()


def test_m5_bare_client_error_statuses_preserved(tmp_path: Path):
    from http.server import BaseHTTPRequestHandler
    tok_file = tmp_path / 'm5.token'
    tok_file.write_text(secrets.token_hex(32), encoding='ascii')
    os.chmod(tok_file, 0o600)
    cur = {'status': 413}

    class _BareStatusHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_POST(self):
            length = int(self.headers.get('Content-Length', '0'))
            _ = self.rfile.read(length)
            self.send_response(cur['status'])
            self.send_header('Content-Length', '0')
            self.end_headers()

    srv, base_url, _ = _start_mock_http_server(_BareStatusHandler)
    try:
        transport = AgyTunnelTransport(AgyTunnelConfig(base_url=base_url, token_file=tok_file))
        for status, expected_code in (
            (413, 'PAYLOAD_TOO_LARGE'),
            (429, 'PROVIDER_OVERLOADED'),
            (408, 'RUNTIME_TIMEOUT'),
            (404, 'MODEL_UNAVAILABLE'),
        ):
            cur['status'] = status
            with pytest.raises(AgyTunnelError) as exc_info:
                asyncio.run(transport.invoke_text('hi', model='gemini-helium-low'))
            assert exc_info.value.code == expected_code, status
            assert exc_info.value.http_status == status
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.skipif(os.name != 'nt', reason='Windows SSH/relay supervision test')
def test_h6_start_agy_tunnel_supervises_relay_death_and_strips_token_from_ssh(tmp_path: Path):
    import socket

    # Static AST/source guard: launcher must never assign AGY_BRIDGE_TOKEN to its own env,
    # and must remove AGY_BRIDGE_TOKEN from ssh.exe's ProcessStartInfo environment.
    launcher_src = START_TUNNEL_SCRIPT.read_text(encoding='utf-8')
    assert '$env:AGY_BRIDGE_TOKEN' not in launcher_src
    assert '$sshPsi.EnvironmentVariables.Remove("AGY_BRIDGE_TOKEN")' in launcher_src

    # Use the real signed ssh.exe against a loopback TCP tarpit (no unsigned temp binaries).
    tarpit = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tarpit.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    tarpit.bind(('127.0.0.1', 0))
    tarpit.listen(4)
    tarpit_port = int(tarpit.getsockname()[1])
    accepted_conns: list[socket.socket] = []
    accepted_evt = threading.Event()
    stop_tarpit = threading.Event()

    def _accept_loop() -> None:
        tarpit.settimeout(0.2)
        while not stop_tarpit.is_set():
            try:
                conn, _ = tarpit.accept()
                accepted_conns.append(conn)
                accepted_evt.set()
            except socket.timeout:
                continue
            except OSError:
                break

    accept_thread = threading.Thread(target=_accept_loop, daemon=True)
    accept_thread.start()

    fake_agy = _make_fake_agy(
        tmp_path,
        """
import sys
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
raise SystemExit(1)
""",
        name='fake_agy_sup',
    )
    free_port = _find_free_port()
    token_file = tmp_path / 'sup.token'
    env = dict(os.environ)
    env['AGY_BIN'] = str(fake_agy)

    launcher = subprocess.Popen(
        [
            'powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
            '-File', str(START_TUNNEL_SCRIPT),
            '-Port', str(free_port),
            '-Remote', 'dummy@127.0.0.1',
            '-SshPort', str(tarpit_port),
            '-TokenFile', str(token_file),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ssh_pid = 0
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not accepted_evt.is_set():
            if launcher.poll() is not None:
                raise AssertionError(f'launcher exited early: {launcher.stdout.read()} {launcher.stderr.read()}')
            time.sleep(0.15)
        assert accepted_evt.is_set(), 'real ssh.exe never connected to loopback tarpit'

        # Resolve the real ssh.exe PID holding the connection to tarpit_port.
        find_ssh_ps = (
            f"(Get-NetTCPConnection -RemotePort {tarpit_port} -State Established "
            f"-ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess"
        )
        sp = subprocess.run(['powershell', '-NoProfile', '-Command', find_ssh_ps], capture_output=True, text=True, timeout=10, check=False)
        ssh_pid = int(sp.stdout.strip())
        assert _is_pid_alive(ssh_pid)

        # Find and kill the relay listening on free_port.
        find_ps = f"(Get-NetTCPConnection -LocalPort {free_port} -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess"
        rp = subprocess.run(['powershell', '-NoProfile', '-Command', find_ps], capture_output=True, text=True, timeout=10, check=False)
        relay_pid = int(rp.stdout.strip())
        subprocess.run(['taskkill', '/F', '/PID', str(relay_pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

        # Launcher MUST detect relay death, exit non-zero promptly, kill real ssh.exe, and delete its token file.
        launcher.wait(timeout=8.0)
        assert launcher.returncode != 0
        dl2 = time.monotonic() + 3.0
        while time.monotonic() < dl2 and _is_pid_alive(ssh_pid):
            time.sleep(0.1)
        assert not _is_pid_alive(ssh_pid), 'real ssh.exe lingered after relay died'
        assert not token_file.exists(), 'token file was not cleaned up after relay died'
    finally:
        stop_tarpit.set()
        for c in accepted_conns:
            try:
                c.close()
            except OSError:
                pass
        try:
            tarpit.close()
        except OSError:
            pass
        if launcher.poll() is None:
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(launcher.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if ssh_pid > 0 and _is_pid_alive(ssh_pid):
            subprocess.run(['taskkill', '/F', '/PID', str(ssh_pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def test_p0_relay_rejects_combined_prompt_over_input_cap_before_spawning_agy(tmp_path: Path):
    invoked_marker = tmp_path / 'agy_invoked.txt'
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
raw = sys.stdin.read()
Path({str(invoked_marker)!r}).write_text(str(len(raw)), encoding='ascii')
evt = json.loads(raw.splitlines()[0])
content = evt['message']['content']
print(json.dumps({{
    'event': 'result',
    'result': {{
        'status': 'SUCCESS',
        'response': f'len={{len(content.encode(\"utf-8\"))}}',
        'model': 'gemini-helium-low',
    }},
}}))
""",
        name='fake_agy_cap',
    )
    relay = _start_relay(tmp_path, fake)
    try:
        # 1) Combined [SYSTEM] + [USER] over 176_000 decoded UTF-8 bytes fails closed BEFORE spawn.
        r_over = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={'model': 'gemini-helium-low', 'system': 'S' * 1000, 'prompt': 'P' * 175_000, 'timeout_s': 15.0},
            timeout=20.0,
            trust_env=False,
        )
        assert r_over.status_code == 413, r_over.text
        assert r_over.json()['error']['code'] == 'PAYLOAD_TOO_LARGE'
        assert not invoked_marker.exists(), 'agy.exe must not be spawned for over-cap prompt'

        # 2) Multibyte UTF-8 over 176_000 bytes (even though < 176_000 chars) fails closed BEFORE spawn.
        r_utf8 = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={'model': 'gemini-helium-low', 'prompt': '中' * 60_000, 'timeout_s': 15.0},
            timeout=20.0,
            trust_env=False,
        )
        assert r_utf8.status_code == 413, r_utf8.text
        assert r_utf8.json()['error']['code'] == 'PAYLOAD_TOO_LARGE'
        assert not invoked_marker.exists(), 'agy.exe must not be spawned for over-cap UTF-8 byte count'

        # 3) JSON-escaped expansion stays allowed when decoded UTF-8 content <= 176_000 bytes.
        escaped_prompt = 'a"\n' * 50_000  # 150_000 decoded B, ~250_000 raw NDJSON wire B
        assert len(escaped_prompt.encode('utf-8')) == 150_000
        r_esc = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={'model': 'gemini-helium-low', 'prompt': escaped_prompt, 'timeout_s': 15.0},
            timeout=20.0,
            trust_env=False,
        )
        assert r_esc.status_code == 200, r_esc.text
        assert r_esc.json()['text'] == 'len=150000'
        assert invoked_marker.exists()

        # 4) Exact boundary just under 176_000 decoded UTF-8 bytes succeeds without truncation.
        r_ok = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={'model': 'gemini-helium-low', 'prompt': 'A' * 175_990, 'timeout_s': 15.0},
            timeout=20.0,
            trust_env=False,
        )
        assert r_ok.status_code == 200, r_ok.text
        assert r_ok.json()['text'] == 'len=175990'
    finally:
        relay.stop()

    # 5) AGY_MAX_INPUT_BYTES env override is honored symmetrically before spawning agy.exe.
    invoked_override = tmp_path / 'agy_override.txt'
    fake2 = _make_fake_agy(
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
Path({str(invoked_override)!r}).write_text('ran', encoding='ascii')
print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': 'ok', 'model': 'gemini-helium-low'}}}}))
""",
        name='fake_agy_cap_env',
    )
    relay2 = _start_relay(tmp_path, fake2, extra_env={'AGY_MAX_INPUT_BYTES': '4096'})
    try:
        r_env_over = httpx.post(
            f'{relay2.base_url}/v1/invoke',
            headers=relay2.headers(),
            json={'model': 'gemini-helium-low', 'prompt': 'B' * 4097, 'timeout_s': 15.0},
            timeout=20.0,
            trust_env=False,
        )
        assert r_env_over.status_code == 413
        assert r_env_over.json()['error']['code'] == 'PAYLOAD_TOO_LARGE'
        assert not invoked_override.exists()

        r_env_ok = httpx.post(
            f'{relay2.base_url}/v1/invoke',
            headers=relay2.headers(),
            json={'model': 'gemini-helium-low', 'prompt': 'B' * 4096, 'timeout_s': 15.0},
            timeout=20.0,
            trust_env=False,
        )
        assert r_env_ok.status_code == 200
        assert invoked_override.exists()
    finally:
        relay2.stop()


def test_p0_tunnel_normalizes_all_413_error_codes_to_payload_too_large(tmp_path: Path):
    from http.server import BaseHTTPRequestHandler
    tok_file = tmp_path / 'p0-413.token'
    tok_file.write_text(secrets.token_hex(32), encoding='ascii')
    os.chmod(tok_file, 0o600)
    cur: dict[str, Any] = {'body': b''}

    class _Status413Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_POST(self):
            length = int(self.headers.get('Content-Length', '0'))
            _ = self.rfile.read(length)
            self.send_response(413)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(cur['body'])))
            self.end_headers()
            self.wfile.write(cur['body'])

    srv, base_url, _ = _start_mock_http_server(_Status413Handler)
    try:
        transport = AgyTunnelTransport(AgyTunnelConfig(base_url=base_url, token_file=tok_file))
        for raw_code in ('PAYLOAD_TOO_LARGE', 'INVALID_MESSAGES', 'REQUEST_TOO_LARGE'):
            cur['body'] = json.dumps({'error': {'code': raw_code, 'message': raw_code}}).encode('utf-8')
            with pytest.raises(AgyTunnelError) as exc_info:
                asyncio.run(transport.invoke_text('hi', model='gemini-helium-low'))
            assert exc_info.value.code == 'PAYLOAD_TOO_LARGE', raw_code
            assert exc_info.value.http_status == 413
    finally:
        srv.shutdown()
        srv.server_close()


def _sha256_hex(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _make_session_payload(
    *,
    system: str,
    tools_obj: dict[str, Any],
    messages: list[dict[str, Any]],
    scope: str = 'actor',
    model: str = 'gemini-helium-low',
) -> dict[str, Any]:
    tools_header = json.dumps(tools_obj, ensure_ascii=False)
    messages_json = [json.dumps(m, ensure_ascii=False) for m in messages]
    message_hashes = [_sha256_hex(m) for m in messages_json]
    sys_sha = _sha256_hex(system)
    tools_sha = _sha256_hex(tools_header)
    first_user_hash = next(
        (h for m, h in zip(messages, message_hashes) if m.get('role') == 'user'),
        message_hashes[0],
    )
    key = _sha256_hex(f'{scope}\0{model}\0{sys_sha}\0{tools_sha}\0{first_user_hash}')
    return {
        'key': key,
        'system_sha256': sys_sha,
        'tools_sha256': tools_sha,
        'tools_header': tools_header,
        'messages': messages_json,
        'message_hashes': message_hashes,
    }


def test_opt4_delta_session_multiturn_300kb_usage_deltas_and_guards(tmp_path: Path):
    calls_log = tmp_path / 'opt4_calls.jsonl'
    mode_file = tmp_path / 'opt4_mode.txt'
    mode_file.write_text('ok', encoding='ascii')
    fake = _make_fake_agy(
        tmp_path,
        f"""
import hashlib, json, os, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
raw = sys.stdin.read()
evt = json.loads(raw.splitlines()[0])
content = evt['message']['content']
args = sys.argv[1:]
conv = None
for i, a in enumerate(args):
    if a == '--conversation' and i + 1 < len(args):
        conv = args[i + 1]
home = os.environ.get('USERPROFILE', '')
cwd = os.getcwd()
state_file = Path(home) / 'fake_turn_count.txt'
prev_n = int(state_file.read_text()) if state_file.exists() else 0
turn_n = prev_n + 1
state_file.write_text(str(turn_n))
if conv is None:
    conv = 'conv-' + hashlib.sha256(home.encode('utf-8')).hexdigest()[:12]
mode = Path({str(mode_file)!r}).read_text(encoding='ascii').strip()
reported_turns = turn_n + 1 if mode == 'extra_turn' else turn_n
cum_out = {{1: 18, 2: 36, 3: 47, 4: 58, 5: 69, 6: 80}}.get(turn_n, 80 + turn_n)
cum_think = {{1: 16, 2: 32, 3: 41, 4: 50, 5: 59, 6: 70}}.get(turn_n, 70 + turn_n)
inp = {{1: 38000, 2: 64000, 3: 90000, 4: 115000, 5: 141000, 6: 143000}}.get(turn_n, 145000)
cache = {{1: 0, 2: 38000, 3: 102000, 4: 192000, 5: 307000, 6: 448000}}.get(turn_n, 500000)
with Path({str(calls_log)!r}).open('a', encoding='utf-8') as fh:
    fh.write(json.dumps({{
        'argv': args,
        'conv_arg': conv if '--conversation' in args else None,
        'returned_conv': conv,
        'home': home,
        'cwd': cwd,
        'content_bytes': len(content.encode('utf-8')),
        'content': content,
        'turn_n': turn_n,
    }}) + '\\n')
print(json.dumps({{'event': 'init', 'init': {{'model': 'gemini-helium-low'}}}}))
print(json.dumps({{'event': 'result', 'result': {{
    'conversation_id': conv,
    'num_turns': reported_turns,
    'status': 'SUCCESS',
    'response': f'ok-t{{turn_n}}',
    'usage': {{
        'input_tokens': inp,
        'output_tokens': cum_out,
        'thinking_tokens': cum_think,
        'cache_read_tokens': cache,
        'total_tokens': inp + cum_out,
    }},
}}}}))
""",
        name='fake_agy_opt4',
    )
    relay = _start_relay(tmp_path, fake)
    try:
        health = httpx.get(f'{relay.base_url}/healthz', headers=relay.headers(), trust_env=False)
        assert health.status_code == 200
        assert health.json().get('delta_sessions') is True
        h_client = asyncio.run(relay.make_service()._transport.health())
        assert h_client.get('delta_sessions') is True

        system = 'Relay wrapper system instruction.'
        tools_obj = {
            'tools': [{'type': 'function', 'function': {'name': 'read_slice', 'parameters': {'type': 'object'}}}],
            'tool_choice': 'auto',
            'parallel_tool_calls': True,
        }
        messages: list[dict[str, Any]] = [
            {'role': 'system', 'content': 'Actor instructions.'},
            {
                'role': 'user',
                'content': 'Task T1 ' + ('X' * 60_000),
            },
        ]
        # Turn 1 (no --conversation)
        r1 = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={
                'model': 'gemini-helium-low',
                'system': system,
                'prompt': '',
                'timeout_s': 15.0,
                'session': _make_session_payload(system=system, tools_obj=tools_obj, messages=messages),
            },
            timeout=20.0,
            trust_env=False,
        )
        assert r1.status_code == 200, r1.text
        assert r1.json()['usage'] == {
            'input_tokens': 38000,
            'output_tokens': 18,
            'cached_input_tokens': 0,
            'thinking_tokens': 16,
            'total_tokens': 38018,
        }

        # Turns 2..6 (~60 KB delta each -> ~360 KB cumulative >> 192 KiB cliff!)
        expected_usage = {
            2: {'input_tokens': 64000, 'output_tokens': 18, 'cached_input_tokens': 38000, 'thinking_tokens': 16, 'total_tokens': 64018},
            3: {'input_tokens': 90000, 'output_tokens': 11, 'cached_input_tokens': 64000, 'thinking_tokens': 9, 'total_tokens': 90011},
            4: {'input_tokens': 115000, 'output_tokens': 11, 'cached_input_tokens': 90000, 'thinking_tokens': 9, 'total_tokens': 115011},
            5: {'input_tokens': 141000, 'output_tokens': 11, 'cached_input_tokens': 115000, 'thinking_tokens': 9, 'total_tokens': 141011},
            6: {'input_tokens': 143000, 'output_tokens': 11, 'cached_input_tokens': 141000, 'thinking_tokens': 11, 'total_tokens': 143011},
        }
        for t in range(2, 7):
            cid = f'call_opt4_{t}'
            messages.append({
                'role': 'assistant',
                'content': None,
                'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': 'read_slice', 'arguments': '{}'}}],
            })
            messages.append({'role': 'tool', 'tool_call_id': cid, 'content': f'slice-{t}-' + ('Y' * 60_000)})
            rt = httpx.post(
                f'{relay.base_url}/v1/invoke',
                headers=relay.headers(),
                json={
                    'model': 'gemini-helium-low',
                    'system': system,
                    'prompt': '',
                    'timeout_s': 15.0,
                    'session': _make_session_payload(system=system, tools_obj=tools_obj, messages=messages),
                },
                timeout=20.0,
                trust_env=False,
            )
            assert rt.status_code == 200, (t, rt.text)
            assert rt.json()['usage'] == expected_usage[t], (t, rt.json()['usage'])

        calls = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert len(calls) == 6
        assert calls[0]['conv_arg'] is None
        assert 'tools' in calls[0]['content'] and 'tool_choice' in calls[0]['content']
        conv_id = calls[0]['returned_conv']
        session_home = calls[0]['home']
        assert len({c['cwd'] for c in calls}) == 6, 'cwd must be fresh per turn'
        for idx, c in enumerate(calls[1:], start=2):
            assert c['conv_arg'] == conv_id
            assert c['home'] == session_home
            assert c['content_bytes'] < 70_000, f'turn {idx} sent full history instead of delta: {c["content_bytes"]}'
            assert f'call_opt4_{idx}' in c['content']

        # Single delta > 176_000 B fails closed BEFORE spawning agy.exe.
        too_big_msgs = list(messages) + [{'role': 'user', 'content': 'Q' * 180_000}]
        r413 = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={
                'model': 'gemini-helium-low',
                'system': system,
                'prompt': '',
                'timeout_s': 15.0,
                'session': _make_session_payload(system=system, tools_obj=tools_obj, messages=too_big_msgs),
            },
            timeout=20.0,
            trust_env=False,
        )
        assert r413.status_code == 413
        assert r413.json()['error']['code'] == 'PAYLOAD_TOO_LARGE'
        calls_after_413 = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert len(calls_after_413) == 6

        # Resumed turn returning num_turns == expected_turn + 1 fails 502 TOOLS_UNAVAILABLE and evicts home dir.
        mode_file.write_text('extra_turn', encoding='ascii')
        messages.append({'role': 'user', 'content': 'trigger extra turn'})
        r_bad = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={
                'model': 'gemini-helium-low',
                'system': system,
                'prompt': '',
                'timeout_s': 15.0,
                'session': _make_session_payload(system=system, tools_obj=tools_obj, messages=messages),
            },
            timeout=20.0,
            trust_env=False,
        )
        assert r_bad.status_code == 502
        assert r_bad.json()['error']['code'] == 'TOOLS_UNAVAILABLE'
        assert not Path(session_home).exists(), 'evicted session home_dir must be deleted'

        # Eviction proven: replaying the 360 KB history hits fresh Turn 1 -> fails closed 413.
        mode_file.write_text('ok', encoding='ascii')
        r_evicted_413 = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={
                'model': 'gemini-helium-low',
                'system': system,
                'prompt': '',
                'timeout_s': 15.0,
                'session': _make_session_payload(system=system, tools_obj=tools_obj, messages=messages),
            },
            timeout=20.0,
            trust_env=False,
        )
        assert r_evicted_413.status_code == 413
        assert r_evicted_413.json()['error']['code'] == 'PAYLOAD_TOO_LARGE'

        # Subsequent compact call rotates to a fresh session (no --conversation, new home_dir).
        fresh_msgs = [{'role': 'system', 'content': 'Actor instructions.'}, {'role': 'user', 'content': 'Fresh restart'}]
        r_fresh = httpx.post(
            f'{relay.base_url}/v1/invoke',
            headers=relay.headers(),
            json={
                'model': 'gemini-helium-low',
                'system': system,
                'prompt': '',
                'timeout_s': 15.0,
                'session': _make_session_payload(system=system, tools_obj=tools_obj, messages=fresh_msgs),
            },
            timeout=20.0,
            trust_env=False,
        )
        assert r_fresh.status_code == 200, r_fresh.text
        calls_final = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert calls_final[-1]['conv_arg'] is None
        assert calls_final[-1]['home'] != session_home
    finally:
        relay.stop()


def test_opt4_delta_session_isolation_rotation_failure_eviction_and_stateless_mode(tmp_path: Path):
    calls_log = tmp_path / 'opt4_iso.jsonl'
    mode_file = tmp_path / 'opt4_iso_mode.txt'
    mode_file.write_text('ok', encoding='ascii')
    fake = _make_fake_agy(
        tmp_path,
        f"""
import hashlib, json, os, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
raw = sys.stdin.read()
evt = json.loads(raw.splitlines()[0])
content = evt['message']['content']
args = sys.argv[1:]
conv = None
for i, a in enumerate(args):
    if a == '--conversation' and i + 1 < len(args):
        conv = args[i + 1]
home = os.environ.get('USERPROFILE', '')
mode = Path({str(mode_file)!r}).read_text(encoding='ascii').strip()
state_file = Path(home) / 'turn.txt'
turn_n = (int(state_file.read_text()) if state_file.exists() else 0) + 1
state_file.write_text(str(turn_n))
if conv is None:
    conv = 'iso-' + hashlib.sha256(home.encode('utf-8')).hexdigest()[:12]
ret_conv = 'wrong-conv-id' if mode == 'bad_conv' else conv
with Path({str(calls_log)!r}).open('a', encoding='utf-8') as fh:
    fh.write(json.dumps({{
        'conv_arg': conv if '--conversation' in args else None,
        'returned_conv': ret_conv,
        'home': home,
        'content_bytes': len(content.encode('utf-8')),
    }}) + '\\n')
if mode == 'fail_rc1':
    raise SystemExit(1)
print(json.dumps({{'event': 'init', 'init': {{'model': 'gemini-helium-low'}}}}))
print(json.dumps({{'event': 'result', 'result': {{
    'conversation_id': ret_conv,
    'num_turns': turn_n,
    'status': 'SUCCESS',
    'response': f'reply-{{turn_n}}',
    'usage': {{'input_tokens': 100 * turn_n, 'output_tokens': 5 * turn_n}},
}}}}))
""",
        name='fake_agy_iso',
    )
    relay = _start_relay(tmp_path, fake)
    try:
        system = 'Shared relay system.'
        tools_obj = {'tools': [], 'tool_choice': 'none', 'parallel_tool_calls': False}

        # (a) Concurrent identical-system sessions with distinct first user message get distinct home/conv_id.
        def _send(msgs: list[dict[str, Any]], *, model: str = 'gemini-helium-low', t_obj: dict[str, Any] = tools_obj) -> httpx.Response:
            return httpx.post(
                f'{relay.base_url}/v1/invoke',
                headers=relay.headers(),
                json={
                    'model': model,
                    'system': system,
                    'prompt': '',
                    'timeout_s': 15.0,
                    'session': _make_session_payload(system=system, tools_obj=t_obj, messages=msgs, model=model),
                },
                timeout=20.0,
                trust_env=False,
            )

        msgs_a = [{'role': 'system', 'content': 'Same sys'}, {'role': 'user', 'content': 'CANARY_ALPHA'}]
        msgs_b = [{'role': 'system', 'content': 'Same sys'}, {'role': 'user', 'content': 'CANARY_BETA'}]
        with ThreadPoolExecutor(max_workers=2) as ex:
            ra, rb = list(ex.map(_send, [msgs_a, msgs_b]))
        assert ra.status_code == 200 and rb.status_code == 200
        calls = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert len(calls) == 2
        assert calls[0]['home'] != calls[1]['home']
        assert calls[0]['returned_conv'] != calls[1]['returned_conv']
        home_a = calls[0]['home'] if 'home' in calls[0] else ''

        # (b) Prefix divergence on same key rotates cleanly and deletes old home dir.
        msgs_a_t2 = msgs_a + [{'role': 'assistant', 'content': 'r1'}, {'role': 'user', 'content': 'u2'}]
        assert _send(msgs_a_t2).status_code == 200
        calls = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        old_home = calls[2]['home']
        assert calls[2]['conv_arg'] is not None
        assert Path(old_home).exists()

        # Prefix diverge (same messages[0] + messages[1], changed messages[2]) -> rotates & deletes old_home.
        msgs_a_div = msgs_a + [{'role': 'assistant', 'content': 'DIFFERENT'}, {'role': 'user', 'content': 'u2'}]
        assert _send(msgs_a_div).status_code == 200
        calls = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert calls[3]['conv_arg'] is None
        assert calls[3]['home'] != old_home
        assert not Path(old_home).exists(), 'diverged session old home_dir must be deleted'

        # Shrunk messages -> rotates & deletes previous home_dir.
        prev_home = calls[3]['home']
        assert _send(msgs_a).status_code == 200
        calls = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert calls[4]['conv_arg'] is None
        assert not Path(prev_home).exists()

        # (c) Failed resumed turn (rc=1) deletes & evicts session home_dir.
        evict_home_rc1 = calls[4]['home']
        mode_file.write_text('fail_rc1', encoding='ascii')
        r_fail = _send(msgs_a_div)
        assert r_fail.status_code == 502
        assert not Path(evict_home_rc1).exists()

        # conv_id mismatch on resumed turn deletes & evicts session home_dir.
        mode_file.write_text('ok', encoding='ascii')
        assert _send(msgs_a).status_code == 200
        calls = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        evict_home_cid = calls[-1]['home']
        mode_file.write_text('bad_conv', encoding='ascii')
        r_bad_cid = _send(msgs_a_div)
        assert r_bad_cid.status_code == 502
        assert r_bad_cid.json()['error']['code'] == 'INVALID_OUTPUT'
        assert not Path(evict_home_cid).exists()
        mode_file.write_text('ok', encoding='ascii')
    finally:
        relay.stop()

    # (d) AGY_DELTA_SESSIONS=0 advertises False and executes statelessly (no --conversation, 176 KB cap).
    calls_stateless = tmp_path / 'opt4_stateless.jsonl'
    fake_sl = _make_fake_agy(
        tmp_path,
        f"""
import json, os, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
_ = sys.stdin.read()
with Path({str(calls_stateless)!r}).open('a', encoding='utf-8') as fh:
    fh.write(json.dumps({{'argv': sys.argv[1:], 'home': os.environ.get('USERPROFILE', '')}}) + '\\n')
print(json.dumps({{'event': 'result', 'result': {{'conversation_id': 'sl-1', 'num_turns': 1, 'status': 'SUCCESS', 'response': 'sl-ok'}}}}))
""",
        name='fake_agy_stateless',
    )
    relay_sl = _start_relay(tmp_path, fake_sl, extra_env={'AGY_DELTA_SESSIONS': '0'})
    try:
        hs = httpx.get(f'{relay_sl.base_url}/healthz', headers=relay_sl.headers(), trust_env=False)
        assert hs.status_code == 200
        assert hs.json().get('delta_sessions') is False
        sys_txt = 'Stateless sys.'
        t_obj = {'tools': [], 'tool_choice': 'none', 'parallel_tool_calls': False}
        m1 = [{'role': 'user', 'content': 'turn 1'}]
        m2 = m1 + [{'role': 'assistant', 'content': 'a1'}, {'role': 'user', 'content': 'turn 2'}]
        for m in (m1, m2):
            rs = httpx.post(
                f'{relay_sl.base_url}/v1/invoke',
                headers=relay_sl.headers(),
                json={
                    'model': 'gemini-helium-low',
                    'system': sys_txt,
                    'prompt': '',
                    'timeout_s': 15.0,
                    'session': _make_session_payload(system=sys_txt, tools_obj=t_obj, messages=m),
                },
                timeout=20.0,
                trust_env=False,
            )
            assert rs.status_code == 200, rs.text
        sl_rows = [json.loads(line) for line in calls_stateless.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert len(sl_rows) == 2
        assert all('--conversation' not in row['argv'] for row in sl_rows)
        assert all(not Path(row['home']).exists() for row in sl_rows)

        # Retired /v1/chat/completions still returns 410.
        r410 = httpx.post(f'{relay_sl.base_url}/v1/chat/completions', headers=relay_sl.headers(), json={}, trust_env=False)
        assert r410.status_code == 410
    finally:
        relay_sl.stop()


def test_opt4_delta_usage_subtracts_cumulative_uncached_and_cached_and_sweeps_orphan_homes(tmp_path: Path):
    # 1) Cache-miss cumulative input_tokens (matches live task-176: 35117 -> 81135 -> 138019 -> 195189 with cache=0).
    calls_log = tmp_path / 'u_miss.jsonl'
    fake_u = _make_fake_agy(
        tmp_path,
        f"""
import hashlib, json, os, sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
_ = sys.stdin.read()
home = os.environ.get('USERPROFILE', '')
state_file = Path(home) / 'turn.txt'
turn_n = (int(state_file.read_text()) if state_file.exists() else 0) + 1
state_file.write_text(str(turn_n))
conv = 'u-' + hashlib.sha256(home.encode('utf-8')).hexdigest()[:10]
for i, a in enumerate(sys.argv[1:]):
    if a == '--conversation' and i + 1 < len(sys.argv[1:]):
        conv = sys.argv[1:][i + 1]
with Path({str(calls_log)!r}).open('a', encoding='utf-8') as fh:
    fh.write(json.dumps({{'home': home, 'turn_n': turn_n}}) + '\\n')
seq = {{
    1: (35117, 52, 46, 0),
    2: (81135, 97, 85, 0),
    3: (138019, 114, 96, 0),
    4: (195189, 131, 107, 0),
    # Simulated non-cumulative drop (raw < prev) must NOT go negative or raise.
    5: (40000, 20, 10, 0),
}}
inp, out_t, think_t, cache_t = seq[turn_n]
print(json.dumps({{'event': 'init', 'init': {{'model': 'gemini-helium-medium'}}}}))
print(json.dumps({{'event': 'result', 'result': {{
    'conversation_id': conv,
    'num_turns': turn_n,
    'status': 'SUCCESS',
    'response': f'ok-{{turn_n}}',
    'usage': {{
        'input_tokens': inp,
        'output_tokens': out_t,
        'thinking_tokens': think_t,
        'cache_read_tokens': cache_t,
        'total_tokens': inp + out_t,
    }},
}}}}))
""",
        name='fake_agy_umiss',
    )
    relay1 = _start_relay(tmp_path, fake_u)
    orphan_home = ''
    try:
        sys_txt = 'Usage probe sys.'
        t_obj = {'tools': [], 'tool_choice': 'none', 'parallel_tool_calls': False}
        msgs: list[dict[str, Any]] = []
        got_usages: list[dict[str, int]] = []
        for idx in range(1, 6):
            msgs.append({'role': 'user', 'content': f'turn {idx}'})
            resp = httpx.post(
                f'{relay1.base_url}/v1/invoke',
                headers=relay1.headers(),
                json={
                    'model': 'gemini-helium-medium',
                    'system': sys_txt,
                    'prompt': '',
                    'timeout_s': 15.0,
                    'session': _make_session_payload(system=sys_txt, tools_obj=t_obj, messages=msgs, model='gemini-helium-medium'),
                },
                timeout=20.0,
                trust_env=False,
            )
            assert resp.status_code == 200, resp.text
            got_usages.append(resp.json()['usage'])
            msgs.append({'role': 'assistant', 'content': f'ok-{idx}'})

        assert got_usages == [
            {'input_tokens': 35117, 'output_tokens': 52, 'cached_input_tokens': 0, 'thinking_tokens': 46, 'total_tokens': 35169},
            {'input_tokens': 46018, 'output_tokens': 45, 'cached_input_tokens': 0, 'thinking_tokens': 39, 'total_tokens': 46063},
            {'input_tokens': 56884, 'output_tokens': 17, 'cached_input_tokens': 0, 'thinking_tokens': 11, 'total_tokens': 56901},
            {'input_tokens': 57170, 'output_tokens': 17, 'cached_input_tokens': 0, 'thinking_tokens': 11, 'total_tokens': 57187},
            {'input_tokens': 40000, 'output_tokens': 20, 'cached_input_tokens': 0, 'thinking_tokens': 10, 'total_tokens': 40020},
        ]
        orphan_home = json.loads(calls_log.read_text(encoding='utf-8').splitlines()[0])['home']
        assert Path(orphan_home).is_dir()
        # Owner marker records the live relay1 PID (not zero/empty).
        owner_file = Path(orphan_home) / '.agy-relay-owner.json'
        assert owner_file.is_file(), 'delta home dir must carry owner PID marker for safe crash cleanup'
        owner = json.loads(owner_file.read_text(encoding='utf-8'))
        # Note: Windows .venv python.exe is a stub launcher whose child is the real relay PID.
        assert type(owner['pid']) is int and owner['pid'] > 0
        assert _is_pid_alive(owner['pid'])
    finally:
        # Force-kill relay1 tree without graceful shutdown (simulates taskkill /T /F).
        if relay1.proc.poll() is None:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/T', '/F', '/PID', str(relay1.proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            else:
                relay1.proc.kill()
            relay1.proc.wait(timeout=5)
        dl_owner = time.monotonic() + 3.0
        while time.monotonic() < dl_owner and _is_pid_alive(owner['pid']):
            time.sleep(0.05)

    assert not _is_pid_alive(owner['pid'])
    assert Path(orphan_home).is_dir(), 'expected orphan dir left behind after hard kill'

    # Sentinel dirs in a controlled temp root: live PID & markerless dirs MUST survive sweep.
    import importlib.util
    spec = importlib.util.spec_from_file_location('agy_relay_sweep_test', RELAY_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules['agy_relay_sweep_test'] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop('agy_relay_sweep_test', None)
    dead_proc = subprocess.Popen([sys.executable, '-c', 'pass'])
    dead_proc.wait(timeout=5)
    sweep_root = tmp_path / 'sweep_root'
    sweep_root.mkdir()
    d_dead = sweep_root / 'agy-delta-home-dead0001'
    d_live = sweep_root / 'agy-delta-home-live0001'
    d_nomark = sweep_root / 'agy-delta-home-nomark01'
    for d in (d_dead, d_live, d_nomark):
        d.mkdir()
    (d_dead / '.agy-relay-owner.json').write_text(json.dumps({'pid': dead_proc.pid}), encoding='utf-8')
    (d_live / '.agy-relay-owner.json').write_text(json.dumps({'pid': os.getpid()}), encoding='utf-8')
    removed = mod.sweep_stale_delta_homes(str(sweep_root))
    assert removed == 1
    assert not d_dead.exists()
    assert d_live.exists()
    assert d_nomark.exists()

    # Real startup boundary: starting relay2 automatically sweeps relay1's dead orphan dir.
    relay2 = _start_relay(tmp_path, fake_u)
    try:
        assert not Path(orphan_home).exists(), 'relay2 startup sweep must remove dead relay1 orphan dir'
    finally:
        relay2.stop()

