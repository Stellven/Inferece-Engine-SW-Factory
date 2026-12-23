"""Integration tests for the T1-I <-> T2 seam in ``factory_api.py``.

Exercises real boundaries without mocking ``Path``, HTTP, or subprocesses:
- real ``agy_relay.py`` subprocess + fake ``agy`` OS launcher (``.cmd`` on Windows)
- real ``AgyTunnelConfig`` / ``AgyTunnelService`` / ``ModelPoolService``
- real ``factory_api.main(argv)`` CLI parsing & app construction (``uvicorn.run`` only captured)
- real loopback HTTP server probed by ``gui_wave_executor._probe_bridge_health()``
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import socket
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest
import uvicorn

from jiuwenswarm.factory import gui_wave_executor
from jiuwenswarm.server.runtime.codex_subscription import factory_api
from jiuwenswarm.server.runtime.model_pool import ModelPoolService
from tests.factory.test_agy_transport import _is_pid_alive, _make_fake_agy, _start_relay


def _capture_main_app(monkeypatch: pytest.MonkeyPatch, argv: list[str]):
    captured: dict[str, Any] = {}

    def _fake_run(app, **kwargs):
        captured['app'] = app
        captured['uvicorn_kwargs'] = kwargs

    monkeypatch.setattr(uvicorn, 'run', _fake_run)
    factory_api.main(argv)
    return captured['app'], captured['uvicorn_kwargs']


def _write_bridge_token(tmp_path: Path, name: str = 'bridge.token') -> tuple[Path, str]:
    token = secrets.token_hex(24)
    path = tmp_path / name
    path.write_text(token, encoding='ascii')
    return path, token


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _start_uvicorn_thread(app):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    sock.listen(16)
    config = uvicorn.Config(app, log_level='error', access_log=False)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started, 'uvicorn test server failed to start'
    return server, thread, sock, port


def test_standalone_agy_cli_healthz_models_provenance_and_stream_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake = _make_fake_agy(
        tmp_path,
        """
import json, sys
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.4.1-seam')
    raise SystemExit(0)
raw = sys.stdin.read()
assert raw.strip(), 'expected stdin NDJSON payload'
print(json.dumps({
    'event': 'result',
    'result': {
        'status': 'SUCCESS',
        'response': 'seam-ok',
        'model': 'gemini-helium-medium',
    },
}))
""",
    )
    relay = _start_relay(tmp_path, fake)
    try:
        bridge_token_file, bridge_token = _write_bridge_token(tmp_path)
        timings_path = tmp_path / 'timings.jsonl'
        app, run_kwargs = _capture_main_app(
            monkeypatch,
            [
                '--agy-relay-url', relay.base_url,
                '--agy-token-file', str(relay.token_file),
                '--token-file', str(bridge_token_file),
                '--model', 'agy/gemini-helium-medium',
                '--port', '0',
                '--timings', str(timings_path),
            ],
        )
        assert run_kwargs['host'] == '127.0.0.1'
        client = TestClient(app)

        health = client.get('/healthz')
        assert health.status_code == 200
        assert health.json() == {
            'status': 'ready',
            'model': 'agy/gemini-helium-medium',
            'providers': ['agy'],
            'models': ['agy/gemini-helium-medium'],
        }

        models = client.get('/v1/models', headers={'Authorization': f'Bearer {bridge_token}'})
        assert models.status_code == 200
        assert models.json()['data'] == [
            {'id': 'agy/gemini-helium-medium', 'object': 'model', 'owned_by': 'agy', 'ready': True}
        ]

        ok = client.post(
            '/v1/chat/completions',
            headers={'Authorization': f'Bearer {bridge_token}'},
            json={
                'model': 'agy/gemini-helium-medium',
                'messages': [{'role': 'user', 'content': 'ping'}],
            },
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body['choices'][0]['message']['content'] == 'seam-ok'
        assert body['model'] == 'gemini-helium-medium'
        assert 'usage' not in body

        wrong_provider = client.post(
            '/v1/chat/completions',
            headers={'Authorization': f'Bearer {bridge_token}'},
            json={
                'model': 'gpt-6.2-sol',
                'messages': [{'role': 'user', 'content': 'should reject'}],
            },
        )
        assert wrong_provider.status_code == 400
        assert wrong_provider.json()['error']['code'] == 'invalid_model'
        assert wrong_provider.json()['error']['reason_code'] == 'INVALID_MODEL'

        stream = client.post(
            '/v1/chat/completions',
            headers={'Authorization': f'Bearer {bridge_token}'},
            json={
                'model': 'agy/gemini-helium-medium',
                'messages': [{'role': 'user', 'content': 'no stream'}],
                'stream': True,
            },
        )
        assert stream.status_code == 400
        assert stream.json()['error']['code'] == 'unsupported_streaming_request'
        assert stream.json()['error']['reason_code'] == 'STREAMING_UNSUPPORTED'

        rows = _read_jsonl(timings_path)
        assert len(rows) == 3
        ok_row = rows[0]
        assert ok_row['provider'] == 'agy'
        assert ok_row['http_status'] == 200
        assert ok_row['effective_source'] == 'cli_reported'
        assert ok_row['transport'] == 'agy-stream-json-stdin'
        assert ok_row['transport_version'] == '2.4.1-seam'
        assert ok_row['cli_confirmed_model'] == 'gemini-helium-medium'
        assert ok_row['usage_known'] is False
        assert rows[1]['reason_code'] == 'INVALID_MODEL'
        assert rows[2]['reason_code'] == 'STREAMING_UNSUPPORTED'
    finally:
        relay.stop()


def test_cli_rejects_ambiguous_or_partial_agy_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bridge_token_file, _ = _write_bridge_token(tmp_path)
    agy_token_file, _ = _write_bridge_token(tmp_path, 'agy.token')
    timings_path = tmp_path / 'timings.jsonl'
    profile_dir = tmp_path / 'profile'
    profile_dir.mkdir()
    base = [
        '--token-file', str(bridge_token_file),
        '--port', '0',
        '--timings', str(timings_path),
    ]
    bad_argvs = [
        [*base, '--model', 'agy/gemini-helium-medium'],
        [*base, '--model', 'agy/gemini-helium-medium', '--agy-relay-url', 'http://127.0.0.1:18799'],
        [*base, '--model', 'agy/gemini-helium-medium', '--agy-token-file', str(agy_token_file)],
        [*base, '--model', 'agy/gemini-helium-medium', '--agy-relay-url', 'http://127.0.0.1:18799', '--agy-token-file', str(agy_token_file), '--pc-subscription'],
        [*base, '--model', 'agy/gemini-helium-medium', '--agy-relay-url', 'http://127.0.0.1:18799', '--agy-token-file', str(agy_token_file), '--profile', str(profile_dir)],
        [*base, '--model', 'agy/gemini-helium-medium', '--agy-relay-url', 'http://127.0.0.1:18799', '--agy-token-file', str(agy_token_file), '--enable-pool'],
        [*base, '--model', 'gpt-6.2-sol', '--agy-relay-url', 'http://127.0.0.1:18799', '--agy-token-file', str(agy_token_file)],
    ]
    for argv in bad_argvs:
        with pytest.raises(SystemExit):
            _capture_main_app(monkeypatch, argv)


def test_pool_mode_cli_and_healthz_reflect_active_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('FACTORY_AGY_RELAY_URL', raising=False)
    monkeypatch.delenv('FACTORY_AGY_RELAY_TOKEN_FILE', raising=False)
    bridge_token_file, _ = _write_bridge_token(tmp_path)
    agy_token_file, _ = _write_bridge_token(tmp_path, 'agy.token')
    profile_dir = tmp_path / 'profile'
    profile_dir.mkdir()
    pool_root = tmp_path / 'pool'
    timings_path = tmp_path / 'timings.jsonl'

    # Without --agy-relay-url: strictly codex + gemini
    app_no_agy, _ = _capture_main_app(
        monkeypatch,
        [
            '--profile', str(profile_dir),
            '--enable-pool',
            '--pool-root', str(pool_root),
            '--token-file', str(bridge_token_file),
            '--model', 'gpt-6.2-sol',
            '--port', '0',
            '--timings', str(timings_path),
        ],
    )
    assert TestClient(app_no_agy).get('/healthz').json()['providers'] == ['codex', 'gemini']

    # With --agy-relay-url + --agy-token-file: codex + gemini + agy
    app_with_agy, _ = _capture_main_app(
        monkeypatch,
        [
            '--profile', str(profile_dir),
            '--enable-pool',
            '--pool-root', str(pool_root),
            '--agy-relay-url', 'http://127.0.0.1:18799',
            '--agy-token-file', str(agy_token_file),
            '--token-file', str(bridge_token_file),
            '--model', 'gpt-6.2-sol',
            '--port', '0',
            '--timings', str(timings_path),
        ],
    )
    assert TestClient(app_with_agy).get('/healthz').json()['providers'] == ['codex', 'gemini', 'agy']


def test_nc7c_timeout_through_real_agy_service_and_factory_api_returns_504_no_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    meta_file = tmp_path / 'pids.json'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import json, os, subprocess, sys, time
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('2.4.1-timeout')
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
        bridge_token_file, bridge_token = _write_bridge_token(tmp_path)
        timings_path = tmp_path / 'timings.jsonl'
        app, _ = _capture_main_app(
            monkeypatch,
            [
                '--agy-relay-url', relay.base_url,
                '--agy-token-file', str(relay.token_file),
                '--token-file', str(bridge_token_file),
                '--model', 'agy/gemini-helium-medium',
                '--port', '0',
                '--timings', str(timings_path),
            ],
        )
        resp = TestClient(app).post(
            '/v1/chat/completions',
            headers={
                'Authorization': f'Bearer {bridge_token}',
                'X-Rsi-Provider-Timeout-Ms': '3500',
            },
            json={
                'model': 'agy/gemini-helium-medium',
                'messages': [{'role': 'user', 'content': 'hang forever'}],
            },
        )
        assert resp.status_code == 504
        assert resp.json()['error']['code'] == 'model_deadline_exceeded'
        assert resp.json()['error']['reason_code'] == 'RUNTIME_TIMEOUT'

        rows = _read_jsonl(timings_path)
        assert len(rows) == 1
        assert rows[0]['provider'] == 'agy'
        assert rows[0]['http_status'] == 504
        assert rows[0]['reason_code'] == 'RUNTIME_TIMEOUT'
        assert rows[0]['outcome'] == 'timeout'

        meta = json.loads(meta_file.read_text(encoding='utf-8'))
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if not _is_pid_alive(meta['parent_pid']) and not _is_pid_alive(meta['grand_pid']):
                break
            time.sleep(0.1)
        assert not _is_pid_alive(meta['parent_pid'])
        assert not _is_pid_alive(meta['grand_pid'])
        assert not Path(meta['home']).exists()
        assert not Path(meta['cwd']).exists()
    finally:
        relay.stop()


def test_gui_wave_executor_probe_recognizes_factory_api_agy_healthz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv('FACTORY_AGY_RELAY_URL', raising=False)
    monkeypatch.delenv('FACTORY_AGY_RELAY_TOKEN_FILE', raising=False)

    async def _noop(*_a, **_kw):
        raise AssertionError('health probe must not invoke model')

    agy_app = factory_api.create_app(
        _noop,
        model='agy/gemini-helium-medium',
        token='probe-token',
        providers=('agy',),
    )
    no_agy_pool = ModelPoolService(tmp_path / 'pool-no-agy')
    no_agy_app = factory_api.create_app(
        _noop,
        model='gpt-6.2-sol',
        token='probe-token',
        pool=no_agy_pool,
    )

    s1, t1, sock1, port_agy = _start_uvicorn_thread(agy_app)
    s2, t2, sock2, port_no_agy = _start_uvicorn_thread(no_agy_app)
    try:
        agy_base = f'http://127.0.0.1:{port_agy}/v1'
        no_agy_base = f'http://127.0.0.1:{port_no_agy}/v1'

        health = gui_wave_executor._probe_bridge_health(agy_base)
        assert health is not None
        assert health['providers'] == ['agy']

        found = gui_wave_executor._discover_model_pool_bridge_with_health(
            {'FACTORY_MODEL_POOL_OPENAI_BASE_URL': agy_base},
            required_provider='agy',
        )
        assert found is not None
        assert found[0] == agy_base
        assert found[2]['providers'] == ['agy']

        # Negative control: pool without agy must NOT satisfy required_provider='agy'.
        assert (
            gui_wave_executor._discover_model_pool_bridge_with_health(
                {'FACTORY_MODEL_POOL_OPENAI_BASE_URL': no_agy_base},
                required_provider='agy',
            )
            is None
        )

        env = {
            'FACTORY_MODEL_POOL_OPENAI_BASE_URL': agy_base,
            'FACTORY_BRIDGE_FAILOVER': '1',
            'FACTORY_AGENT_MODEL': 'agy/gemini-helium-medium',
        }
        record = gui_wave_executor._apply_campaign_model_routing(
            env,
            spec={'pinned_provider': 'agy'},
            routing_data={},
        )
        assert env['FACTORY_BRIDGE_FAILOVER'] == '0'
        assert record['pinned_provider'] == 'agy'
        assert env['FACTORY_ACTOR_OPENAI_BASE_URL'] == agy_base
    finally:
        for server, thread, sock in ((s1, t1, sock1), (s2, t2, sock2)):
            server.should_exit = True
            thread.join(timeout=3.0)
            sock.close()


def test_standalone_agy_rejects_cli_confirmed_model_mismatch():
    async def _mismatch(*_a, **_kw):
        return {
            'text': 'wrong-model',
            'usage': {},
            'usage_known': False,
            'identity': {
                'provider': 'agy',
                'effective': 'gemini-4-neon-high',
                'effective_source': 'cli_reported',
                'transport': 'agy-stream-json-stdin',
                'transport_version': '2.4.1',
                'cli_confirmed_model': 'gemini-4-neon-high',
            },
        }

    app = factory_api.create_app(
        _mismatch,
        model='agy/gemini-helium-medium',
        token='tok',
        providers=('agy',),
    )
    resp = TestClient(app).post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={
            'model': 'agy/gemini-helium-medium',
            'messages': [{'role': 'user', 'content': 'hi'}],
        },
    )
    assert resp.status_code == 502
    assert resp.json()['error']['code'] == 'invalid_model_reply'
    assert resp.json()['error']['reason_code'] == 'INVALID_OUTPUT'


def test_seam_role_correlation_thinking_tokens_and_413_semantics(tmp_path: Path):
    timings: list[dict[str, Any]] = []

    async def _handler(*_a, **kw):
        if kw.get('model') == 'agy/gemini-4-neon-high':
            from jiuwenswarm.server.runtime.model_pool.agy_tunnel import AgyErrorCode, AgyTunnelError

            raise AgyTunnelError(AgyErrorCode.INVALID_MESSAGES, diagnostic_class='body_limit', http_status=413)
        return {
            'text': 'ok',
            'usage': {
                'input_tokens': 12,
                'output_tokens': 8,
                'thinking_tokens': 7,
                'total_tokens': 27,
            },
            'usage_known': True,
            'identity': {
                'provider': 'agy',
                'effective': 'gemini-helium-medium',
                'effective_source': 'cli_reported',
                'transport': 'agy-stream-json-stdin',
                'transport_version': '2.4.1',
                'cli_confirmed_model': 'gemini-helium-medium',
            },
        }

    app = factory_api.create_app(
        _handler,
        model='agy/gemini-helium-medium',
        token='tok',
        providers=('agy',),
        observe=timings.append,
    )
    client = TestClient(app)

    ok = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok', 'X-Factory-Role': 'reviewer'},
        json={'model': 'agy/gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'check'}]},
    )
    assert ok.status_code == 200
    assert ok.json()['usage']['thinking_tokens'] == 7
    assert ok.json()['usage']['total_tokens'] == 27
    assert timings[-1]['role'] == 'reviewer'
    assert timings[-1]['tokens']['thinking_tokens'] == 7
    assert timings[-1]['tokens']['total_tokens'] == 27

    too_big = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok', 'X-Factory-Role': 'actor'},
        json={'model': 'agy/gemini-4-neon-high', 'messages': [{'role': 'user', 'content': 'huge'}]},
    )
    assert too_big.status_code == 413
    assert too_big.json()['error']['code'] == 'request_too_large'
    assert timings[-1]['role'] == 'actor'
    assert timings[-1]['http_status'] == 413


def test_p0_prompt_serializes_tools_before_messages_and_propagates_413_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv('FACTORY_BRIDGE_RETRIES', '3')
    captured_prompts: list[str] = []

    async def _capture(prompt: str, *_a, **_kw):
        captured_prompts.append(prompt)
        return {
            'text': '{"content":"done"}',
            'usage': {'input_tokens': 10, 'output_tokens': 4},
            'usage_known': True,
            'identity': {
                'provider': 'agy',
                'effective': 'gemini-helium-medium',
                'effective_source': 'cli_reported',
                'transport': 'agy-stream-json-stdin',
                'transport_version': '1.6.2',
                'cli_confirmed_model': 'gemini-helium-medium',
            },
        }

    messages = [
        {'role': 'system', 'content': 'Stay concise.'},
        {'role': 'user', 'content': 'Inspect target.'},
        {
            'role': 'assistant',
            'content': None,
            'tool_calls': [
                {'id': 'call_abc123', 'type': 'function', 'function': {'name': 'read_item', 'arguments': '{"k":"v"}'}}
            ],
        },
        {'role': 'tool', 'tool_call_id': 'call_abc123', 'content': 'payload-data'},
    ]
    tools = [
        {
            'type': 'function',
            'function': {
                'name': 'read_item',
                'parameters': {
                    'type': 'object',
                    'properties': {'k': {'type': 'string'}},
                    'required': ['k'],
                },
            },
        }
    ]
    app_order = factory_api.create_app(
        _capture,
        model='agy/gemini-helium-medium',
        token='tok',
        providers=('agy',),
    )
    resp = TestClient(app_order).post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok', 'X-Factory-Role': 'actor'},
        json={
            'model': 'agy/gemini-helium-medium',
            'messages': messages,
            'tools': tools,
            'tool_choice': 'auto',
            'parallel_tool_calls': False,
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(captured_prompts) == 1
    raw_prompt = captured_prompts[0]
    parsed = json.loads(raw_prompt)
    assert list(parsed.keys()) == ['tools', 'tool_choice', 'parallel_tool_calls', 'messages']
    assert raw_prompt.index('"tools"') < raw_prompt.index('"tool_choice"') < raw_prompt.index('"parallel_tool_calls"') < raw_prompt.index('"messages"')
    assert parsed['messages'] == messages
    assert parsed['tools'] == tools
    assert parsed['tool_choice'] == 'auto'
    assert parsed['parallel_tool_calls'] is False

    # End-to-end real agy_relay.py + factory_api.main: over-cap prompt -> 413 request_too_large, 1 attempt, zero agy spawn.
    invoked_marker = tmp_path / 'seam_agy_invoked.txt'
    fake = _make_fake_agy(
        tmp_path,
        f"""
import sys
from pathlib import Path
if sys.argv[1:3] == ['login', '--status']:
    raise SystemExit(0)
if sys.argv[1:2] == ['--version']:
    print('1.6.2')
    raise SystemExit(0)
_ = sys.stdin.read()
Path({str(invoked_marker)!r}).write_text('ran', encoding='ascii')
raise SystemExit(1)
""",
        name='fake_seam_413',
    )
    relay = _start_relay(tmp_path, fake)
    try:
        bridge_token_file, bridge_token = _write_bridge_token(tmp_path, 'seam-bridge.token')
        timings_path = tmp_path / 'seam-timings.jsonl'
        app, _ = _capture_main_app(
            monkeypatch,
            [
                '--agy-relay-url', relay.base_url,
                '--agy-token-file', str(relay.token_file),
                '--token-file', str(bridge_token_file),
                '--model', 'agy/gemini-helium-medium',
                '--port', '0',
                '--timings', str(timings_path),
            ],
        )
        over_resp = TestClient(app).post(
            '/v1/chat/completions',
            headers={'Authorization': f'Bearer {bridge_token}', 'X-Factory-Role': 'actor'},
            json={
                'model': 'agy/gemini-helium-medium',
                'messages': [{'role': 'user', 'content': 'Z' * 180_000}],
            },
        )
        assert over_resp.status_code == 413, over_resp.text
        err = over_resp.json()['error']
        assert err['code'] == 'request_too_large'
        assert err['reason_code'] == 'PAYLOAD_TOO_LARGE'
        assert not invoked_marker.exists(), 'agy.exe must never spawn on over-cap request'
        rows = _read_jsonl(timings_path)
        assert len(rows) == 1, f'expected exactly 1 non-retried attempt, got {len(rows)}'
        assert rows[0]['http_status'] == 413
        assert rows[0]['reason_code'] == 'PAYLOAD_TOO_LARGE'
        assert rows[0]['role'] == 'actor'
    finally:
        relay.stop()


def test_opt4_factory_api_delta_session_end_to_end_300kb_and_parallel_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    calls_log = tmp_path / 'seam_opt4_calls.jsonl'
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
state_file = Path(home) / 'turn.txt'
turn_n = (int(state_file.read_text()) if state_file.exists() else 0) + 1
state_file.write_text(str(turn_n))
if conv is None:
    conv = 'seam-' + hashlib.sha256(home.encode('utf-8')).hexdigest()[:12]
cum_out = turn_n * 20
cum_think = turn_n * 10
inp = 30000 * turn_n
cache = 0 if turn_n == 1 else (inp + 50000 if turn_n >= 3 else 30000)
with Path({str(calls_log)!r}).open('a', encoding='utf-8') as fh:
    fh.write(json.dumps({{
        'conv_arg': conv if '--conversation' in args else None,
        'returned_conv': conv,
        'home': home,
        'content_bytes': len(content.encode('utf-8')),
        'content': content,
        'turn_n': turn_n,
    }}) + '\\n')
print(json.dumps({{'event': 'init', 'init': {{'model': 'gemini-helium-medium'}}}}))
print(json.dumps({{'event': 'result', 'result': {{
    'conversation_id': conv,
    'num_turns': turn_n,
    'status': 'SUCCESS',
    'response': json.dumps({{'content': f'turn-{{turn_n}}-ok'}}),
    'usage': {{
        'input_tokens': inp,
        'output_tokens': cum_out,
        'thinking_tokens': cum_think,
        'cache_read_tokens': cache,
        'total_tokens': inp + cum_out,
    }},
}}}}))
""",
        name='fake_seam_opt4',
    )
    relay = _start_relay(tmp_path, fake)
    try:
        bridge_token_file, bridge_token = _write_bridge_token(tmp_path, 'seam-opt4.token')
        timings_path = tmp_path / 'seam-opt4-timings.jsonl'
        app, _ = _capture_main_app(
            monkeypatch,
            [
                '--agy-relay-url', relay.base_url,
                '--agy-token-file', str(relay.token_file),
                '--token-file', str(bridge_token_file),
                '--model', 'agy/gemini-helium-medium',
                '--port', '0',
                '--timings', str(timings_path),
            ],
        )
        client = TestClient(app)
        tools = [
            {
                'type': 'function',
                'function': {
                    'name': 'read_slice',
                    'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}},
                },
            }
        ]
        messages: list[dict[str, Any]] = [
            {'role': 'system', 'content': 'Shared actor system prompt.'},
            {'role': 'user', 'content': 'Main task ' + ('A' * 60_000)},
        ]
        for t in range(1, 7):
            if t >= 2:
                cid = f'call_seam_{t}'
                messages.append({
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': 'read_slice', 'arguments': '{"path":"a.cu"}'}}],
                })
                messages.append({'role': 'tool', 'tool_call_id': cid, 'content': f'data-{t}-' + ('B' * 60_000)})
            r = client.post(
                '/v1/chat/completions',
                headers={'Authorization': f'Bearer {bridge_token}', 'X-Factory-Role': 'actor'},
                json={
                    'model': 'agy/gemini-helium-medium',
                    'messages': messages,
                    'tools': tools,
                    'tool_choice': 'auto',
                },
            )
            assert r.status_code == 200, (t, r.text)
            usage = r.json()['usage']
            assert usage['completion_tokens'] == 20, (t, usage)
            assert usage['thinking_tokens'] == 10, (t, usage)
            if t == 1:
                assert usage['prompt_tokens'] == 30000
                assert usage['prompt_tokens_details']['cached_tokens'] == 0
            elif t == 2:
                assert usage['prompt_tokens'] == 60000
                assert usage['prompt_tokens_details']['cached_tokens'] == 30000
            elif t == 3:
                assert usage['prompt_tokens'] == 140000
                assert usage['prompt_tokens_details']['cached_tokens'] == 110000
            else:
                assert usage['prompt_tokens'] == 60000
                assert usage['prompt_tokens_details']['cached_tokens'] == 30000

        calls = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert len(calls) == 6
        assert calls[0]['conv_arg'] is None
        conv_id = calls[0]['returned_conv']
        for idx, c in enumerate(calls[1:], start=2):
            assert c['conv_arg'] == conv_id
            assert c['content_bytes'] < 75_000
            assert f'call_seam_{idx}' in c['content']

        # Two parallel identical-system sessions with distinct user canaries get distinct conv_ids.
        from concurrent.futures import ThreadPoolExecutor

        def _post_canary(tag: str):
            return client.post(
                '/v1/chat/completions',
                headers={'Authorization': f'Bearer {bridge_token}', 'X-Factory-Role': 'actor'},
                json={
                    'model': 'agy/gemini-helium-medium',
                    'messages': [
                        {'role': 'system', 'content': 'Shared actor system prompt.'},
                        {'role': 'user', 'content': f'UNIQUE_CANARY_{tag}'},
                    ],
                    'tools': tools,
                    'tool_choice': 'auto',
                },
            )

        with ThreadPoolExecutor(max_workers=2) as ex:
            ra, rb = list(ex.map(_post_canary, ['ONE', 'TWO']))
        assert ra.status_code == 200 and rb.status_code == 200
        calls_all = [json.loads(line) for line in calls_log.read_text(encoding='utf-8').splitlines() if line.strip()]
        assert len(calls_all) == 8
        assert calls_all[6]['returned_conv'] != calls_all[7]['returned_conv']
        assert calls_all[6]['conv_arg'] is None and calls_all[7]['conv_arg'] is None
    finally:
        relay.stop()

