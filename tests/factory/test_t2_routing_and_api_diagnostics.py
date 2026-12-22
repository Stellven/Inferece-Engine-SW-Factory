"""T2 regression tests: Fresh model_meta, fail-closed routing pin, and factory_api diagnostics.

Routing-contract sketch (architect note):
- Fresh Bluezone `execute_wave()` initializes `(model_meta, wave_model_id)` across BOTH
  `measured=True` and non-measured branches, deriving identity from authoritative pinned
  inputs (`fresh.identity['model']` / `spec['model_id']`) when catalog `model_meta` is
  absent or malformed, and rejecting non-bool residency flags strictly.
- `resolve_campaign_model_routing()` freezes one credential-free `factory.model-routing/1`
  record per campaign from `FACTORY_PINNED_PROVIDER`, `spec`, `model_snapshot`, and
  `routing.json` (plus implicit `agy/` prefix pinning). When pinned (especially `agy`),
  `FACTORY_BRIDGE_FAILOVER` is forced to `'0'`, conflicting role models or snapshots fail
  pre-dispatch with `ValueError`, `:18768` is never used unless `/healthz` advertises the
  pinned provider, stale non-matching role URLs (e.g. `:18769`) are replaced or rejected,
  and legacy `ACTOR_MODEL` defaults never overwrite pinned roles. Unpinned managed routing
  keeps its existing behavior.
- `factory_api.create_app()` handles structured provider errors exposing allowlisted `.code`
  and `.diagnostic_class` (without importing `model_pool.agy_tunnel`), emits distinct safe
  HTTP codes/reason codes without leaking raw stderr/emails/tokens/paths, records `observe()`
  with ISO UTC `ts` + `request_id` on non-metered pre-dispatch rejections, forwards identity
  provenance + `usage_known`, and enforces remaining-deadline math plus non-retryable codes
  inside the retry loop while preserving `#538` HTTP-status-vs-quoted-text semantics.
"""
from __future__ import annotations

import asyncio
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from jiuwenswarm.factory import gui_wave_attempts, gui_wave_executor
from jiuwenswarm.server.runtime.codex_subscription.factory_api import create_app
from jiuwenswarm.server.runtime.codex_subscription.transport import CodexError
from jiuwenswarm.server.runtime.gemini_subscription.transport import GeminiCliError
from jiuwenswarm.server.runtime.model_pool import ModelPoolService


class _FakeAgyTunnelError(RuntimeError):
    """Duck-typed provider error mirroring model_pool.agy_tunnel.AgyTunnelError."""

    def __init__(self, code: str, *, diagnostic_class: str = '', message: str | None = None):
        super().__init__(message if message is not None else code)
        self.code = code
        self.diagnostic_class = diagnostic_class


def _start_health_server(providers: list[str], *, status: int = 200) -> tuple[str, list[str], ThreadingHTTPServer]:
    hits: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            hits.append(self.path)
            if self.path == '/healthz':
                body = json.dumps({'status': 'ready', 'providers': providers}).encode('utf-8')
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, _format, *_args):
            return

    server = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f'http://127.0.0.1:{port}/v1', hits, server


def _clear_routing_env(monkeypatch: pytest.MonkeyPatch, pool_root: Path) -> None:
    for key in (
        'FACTORY_PINNED_PROVIDER',
        'FACTORY_BRIDGE_FAILOVER',
        'FACTORY_MODEL_POOL_OPENAI_BASE_URL',
        'FACTORY_MODEL_POOL_API_KEY_FILE',
        'FACTORY_AGENT_OPENAI_BASE_URL',
        'FACTORY_REVIEW_OPENAI_BASE_URL',
        'FACTORY_INTENT_OPENAI_BASE_URL',
        'FACTORY_PLANNER_OPENAI_BASE_URL',
        'FACTORY_SCHEDULER_OPENAI_BASE_URL',
        'FACTORY_ACTOR_OPENAI_BASE_URL',
        'FACTORY_AGENT_API_KEY',
        'FACTORY_REVIEW_API_KEY',
        'FACTORY_AGENT_API_KEY_FILE',
        'FACTORY_REVIEW_API_KEY_FILE',
        'FACTORY_AGENT_MODEL',
        'FACTORY_ACTOR_MODEL',
        'FACTORY_INTENT_MODEL',
        'FACTORY_PLANNER_MODEL',
        'FACTORY_SCHEDULER_MODEL',
        'FACTORY_REVIEW_MODEL',
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('FACTORY_MODEL_POOL_ROOT', str(pool_root))


def _write_minimal_target_yaml(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '\n'.join([
            'id: bluezone-sm89',
            'contract:',
            '  requirements:',
            '    - quantity: memory_budget',
            '      unit: MiB',
            '      pool: gpu_vram',
            '      value: 24576',
        ]) + '\n',
        encoding='utf-8',
    )


def _setup_fresh_execute_wave(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_meta_mode: str):
    import sys
    import types
    from jiuwenswarm.factory import (
        ai_planner,
        fresh_bluezone,
        fresh_bluezone_evidence,
        intent_compiler,
        release_gate,
        requirements,
        reviewer_preflight,
        scheduler_handoff,
        taskgraph,
        tla_check,
    )
    import jiuwenswarm.factory.agent_runtime as agent_runtime
    import jiuwenswarm.factory.release_gate.ontology as rg_ontology

    # Stub POSIX-only modules (fcntl in lab_dispatcher / controller) strictly inside
    # this test so execute_wave() runs end-to-end on Windows up to gui:wave-context.json.
    fake_dispatch = types.ModuleType('jiuwenswarm.factory.bluezone_wave_dispatch')
    fake_dispatch.preflight = lambda *_a, **_kw: None
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.bluezone_wave_dispatch', fake_dispatch)
    fake_controller_mod = types.ModuleType('jiuwenswarm.factory.controller')
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.controller', fake_controller_mod)

    wave_dir = tmp_path / 'gui-wave-crun-aaaa1111bbbb-iter1'
    wave_dir.mkdir(parents=True)
    model_file = tmp_path / 'granite.gguf'
    model_file.write_bytes(b'x' * 1024)
    profile_file = tmp_path / 'op_profile.json'
    profile_file.write_text('{"top_ops": []}\n', encoding='utf-8')
    captured: dict = {}

    fresh_identity = {
        'model': {
            'id': 'ibm-granite/granite-4.0-h-tiny',
            'filename': 'granite-4.0-h-tiny-Q4_K_M.gguf',
            'quant': 'Q4_K_M',
        },
        'seed': {
            'commit': '1' * 40,
            'tree': '2' * 40,
            'executable_sha256': '3' * 64,
        },
        'stock': {'commit': '4' * 40, 'tree': '5' * 40, 'executable_sha256': '6' * 64},
        'seed_runtime': {'switches': {}},
    }
    fresh_files = {'model': model_file, 'profile': profile_file}
    if model_meta_mode == 'present':
        fresh_files['model_meta'] = {'model_id': 'ibm-granite/granite-4.0-h-tiny', 'size_gb': 4.0}
    elif model_meta_mode == 'malformed':
        fresh_files['model_meta'] = 'corrupt-metadata-string'

    fresh_obj = SimpleNamespace(
        identity=fresh_identity,
        files=fresh_files,
        seed={'id': 'bluezone-seed-111111111111'},
    )

    monkeypatch.setattr(fresh_bluezone, 'request', lambda payload: payload)
    monkeypatch.setattr(fresh_bluezone, 'preflight', lambda _root: fresh_obj)
    monkeypatch.setattr(fresh_bluezone, 'batches', lambda _shape: [((1, 1, 1),)])
    monkeypatch.setattr(fresh_bluezone, 'cells_for', lambda _shape: [(1, 1, 1)])
    monkeypatch.setattr(fresh_bluezone, 'intent_input', lambda bid, goal, _id, _sh: {'task_id': bid, 'goal': goal})
    monkeypatch.setattr(fresh_bluezone, 'verify_lineage', lambda _c, _i: None)
    monkeypatch.setattr(fresh_bluezone, 'bind_cells', lambda _g, _cells: {'d1': (1, 1, 1)})
    monkeypatch.setattr(fresh_bluezone, 'qualify', lambda *_a, **_kw: {'top_ops': []})

    monkeypatch.setattr(agent_runtime, 'runtime_problems', lambda *_a, **_kw: [])
    monkeypatch.setattr(tla_check, 'preflight', lambda _env: None)
    monkeypatch.setattr(reviewer_preflight, 'preflight', lambda: None)
    monkeypatch.setattr(gui_wave_executor, '_gpu_ids', lambda: ['0', '1'])
    monkeypatch.setattr(gui_wave_executor, 'check_isolation', lambda: None)

    class _NoopLock:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(gui_wave_executor, 'gpu_locks', lambda _gpus: _NoopLock())

    onto_dir = tmp_path / 'src-ontology'
    target_yaml = onto_dir / 'examples' / 'specs' / 'bluezone-sm89.target.yaml'
    _write_minimal_target_yaml(target_yaml)
    monkeypatch.setattr(intent_compiler, 'ontology_root', lambda: onto_dir)

    def _prepare_ontology(_src, dst, **_kw):
        dst_target = dst / 'examples' / 'specs' / 'bluezone-sm89.target.yaml'
        _write_minimal_target_yaml(dst_target)
        return dst_target

    monkeypatch.setattr(rg_ontology, 'prepare_ontology', _prepare_ontology)
    monkeypatch.setattr(rg_ontology, 'verify_contract', lambda *_a, **_kw: None)

    async def _fake_compile_intent(_grounding, intent_dir, **_kw):
        intent_dir.mkdir(parents=True, exist_ok=True)
        (intent_dir / 'contract.yaml').write_bytes(b'contract: {}\n')
        return {'state': 'succeeded'}

    monkeypatch.setattr(intent_compiler, 'compile_intent', _fake_compile_intent)
    monkeypatch.setattr(intent_compiler, 'new_intent_id', lambda: 'intent-test-1')
    monkeypatch.setattr(requirements, 'parse_text', lambda _txt: {'contract': {}})
    monkeypatch.setattr(requirements, 'engine_info', lambda _c: {'revision': '1' * 40})
    monkeypatch.setattr(requirements, 'target_info', lambda _c: {'profile': 'bluezone-sm89'})

    async def _fake_synthesize(_contract, plan_dir, **_kw):
        plan_dir.mkdir(parents=True, exist_ok=True)
        (plan_dir / 'graph.json').write_text('{"nodes": []}\n', encoding='utf-8')
        (plan_dir / 'plan-record.json').write_text('{}\n', encoding='utf-8')
        return {'state': 'succeeded', 'round': 1}

    monkeypatch.setattr(ai_planner, 'synthesize', _fake_synthesize)
    monkeypatch.setattr(ai_planner, 'new_plan_id', lambda: 'plan-test-1')
    monkeypatch.setattr(fresh_bluezone_evidence, 'verify_planned_intent', lambda *_a, **_kw: None)
    monkeypatch.setattr(fresh_bluezone_evidence, 'retain_custody', lambda *_a, **_kw: [])
    monkeypatch.setattr(
        scheduler_handoff,
        'ingest_graph_for_scheduler',
        lambda *_a, **_kw: {
            'task_id': 'sched-task-1',
            'run_id': 'run-1',
            'source_contract_digest': __import__('hashlib').sha256(b'contract: {}\n').hexdigest(),
        },
    )
    monkeypatch.setattr(
        taskgraph,
        'plan_get',
        lambda *_a, **_kw: {'nodes': [{'node_id': 'd1', 'kind': 'deliver', 'state': 'done'}]},
    )
    monkeypatch.setattr(gui_wave_executor, '_publish_cuda_profile', lambda *_a, **_kw: None)

    class _FakeStore:
        def __init__(self):
            self.artifacts: dict[str, bytes] = {}
            self.plan_committed = None

        def get_task(self, _tid):
            return {'allowed_effects': [], 'source': {'pre_integration_commit': '1' * 40}}

        def put_artifact(self, _tid, name, data, _ctype, _meta):
            self.artifacts[name] = data
            if name == 'gui:wave-context.json':
                captured['wave_context'] = json.loads(data.decode('utf-8'))

        def close(self):
            return None

    fake_store = _FakeStore()

    class _StopAfterContext(RuntimeError):
        pass

    class _FakeController:
        def __init__(self, _home, grants=None):
            self.store = fake_store

        async def run(self, _tid):
            raise _StopAfterContext('reached_ctrl_run')

    fake_controller_mod.Controller = _FakeController
    spec = {
        'campaign_id': 'crun-aaaa1111bbbb',
        'wave_id': wave_dir.name,
        'iteration': 1,
        'target_profile': 'bluezone-sm89',
        'prompt': 'Optimize decode.',
        'dimension_shape': '2x1x1',
        'deliveries_per_run': 2,
        fresh_bluezone.MODE: fresh_identity,
    }
    _ = release_gate
    return spec, wave_dir, captured, _StopAfterContext


# ---------------------------------------------------------------------------
# NC-1: Fresh model_meta initialization + residency bool validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('mode', ['present', 'absent', 'malformed'])
def test_nc1_fresh_execute_wave_handles_optional_model_meta_without_unbound_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
):
    spec, wave_dir, captured, stop_cls = _setup_fresh_execute_wave(tmp_path, monkeypatch, mode)
    with pytest.raises(stop_cls, match='reached_ctrl_run'):
        asyncio.run(gui_wave_executor.execute_wave(spec, wave_dir))

    ctx = captured['wave_context']
    assert ctx['model_id'] == 'ibm-granite/granite-4.0-h-tiny'
    assert type(ctx['model_fully_resident']) is bool


@pytest.mark.parametrize('bad_residency', ['true', 'false', 1, 0, ['yes'], {}])
def test_nc1_infer_model_fully_resident_rejects_non_bool_residency(tmp_path: Path, bad_residency):
    model = tmp_path / 'm.gguf'
    model.write_bytes(b'0' * 100)
    with pytest.raises(ValueError, match='bool'):
        gui_wave_executor._infer_model_fully_resident({'model': model}, 24576, resident=bad_residency)


@pytest.mark.parametrize('bad_meta', ['oops', 42, ['bad'], None])
def test_nc1_infer_model_fully_resident_survives_absent_or_malformed_model_meta(bad_meta):
    assert gui_wave_executor._infer_model_fully_resident({'model_meta': bad_meta}, 24576, resident=None) is None
    assert gui_wave_executor._infer_model_fully_resident({'model_meta': bad_meta}, 24576, resident=False) is None
    assert gui_wave_executor._infer_model_fully_resident({'model_meta': bad_meta}, 24576, resident=True) is True


# ---------------------------------------------------------------------------
# NC-2: Fail-closed campaign model routing pin (zero silent substitution)
# ---------------------------------------------------------------------------

def test_nc2_pinned_agy_rejects_conflicting_saved_snapshot_and_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    alt_url, _hits, srv = _start_health_server(['codex', 'gemini'])
    try:
        monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
        monkeypatch.setenv('FACTORY_BRIDGE_FAILOVER', '1')
        monkeypatch.setenv('FACTORY_MODEL_POOL_OPENAI_BASE_URL', alt_url)
        conflicting_snapshot = {
            'default_model': 'qwen3-coder-30b-a3b',
            'env': {
                'FACTORY_AGENT_MODEL': 'qwen3-coder-30b-a3b',
                'FACTORY_ACTOR_MODEL': 'gpt-6.2-sol',
            },
        }
        with pytest.raises(ValueError, match='pinned|conflict|agy'):
            gui_wave_executor._worker_environment(model_snapshot=conflicting_snapshot)
    finally:
        srv.shutdown()
        srv.server_close()


def test_nc2_pinned_agy_refuses_pool_bridge_without_agy_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    no_agy_url, hits, srv = _start_health_server(['codex', 'gemini'])
    try:
        monkeypatch.setenv('FACTORY_BRIDGE_FAILOVER', '1')
        monkeypatch.setenv('FACTORY_MODEL_POOL_OPENAI_BASE_URL', no_agy_url)
        snapshot = {
            'pinned_provider': 'agy',
            'env': {'FACTORY_AGENT_MODEL': 'agy/gemini-helium-medium'},
        }
        with pytest.raises(ValueError, match='agy'):
            gui_wave_executor._worker_environment(model_snapshot=snapshot)
        assert '/healthz' in hits
    finally:
        srv.shutdown()
        srv.server_close()


def test_nc2_pinned_agy_retains_route_disables_failover_and_replaces_stale_qwen_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    agy_url, _hits, srv = _start_health_server(['codex', 'gemini', 'agy'])
    try:
        token_file = tmp_path / 'bridge.token'
        token_file.write_text('super-secret-token-value\n', encoding='utf-8')
        monkeypatch.setenv('FACTORY_BRIDGE_FAILOVER', '1')
        monkeypatch.setenv('FACTORY_AGENT_OPENAI_BASE_URL', 'http://127.0.0.1:18769/v1')
        monkeypatch.setenv('FACTORY_REVIEW_OPENAI_BASE_URL', 'http://127.0.0.1:18769/v1')
        monkeypatch.setenv('FACTORY_AGENT_API_KEY', 'sk-secret-must-not-appear')
        monkeypatch.setenv('FACTORY_MODEL_POOL_OPENAI_BASE_URL', agy_url)
        monkeypatch.setenv('FACTORY_MODEL_POOL_API_KEY_FILE', str(token_file))

        snapshot = {
            'pinned_provider': 'agy',
            'default_model': 'agy/gemini-helium-medium',
            'env': {'FACTORY_AGENT_MODEL': 'agy/gemini-helium-medium'},
        }
        frozen = gui_wave_executor.resolve_campaign_model_routing(model_snapshot=snapshot)
        assert frozen['pinned_provider'] == 'agy'
        assert frozen['effective_provider'] == 'agy'
        assert frozen['failover_enabled'] is False
        assert frozen['default_model'] == 'agy/gemini-helium-medium'
        assert frozen['bridge_url'] == agy_url
        assert 'super-secret-token-value' not in json.dumps(frozen)
        assert 'sk-secret-must-not-appear' not in json.dumps(frozen)

        env = gui_wave_executor._worker_environment(model_snapshot=snapshot)
        assert env['FACTORY_PINNED_PROVIDER'] == 'agy'
        assert env['FACTORY_BRIDGE_FAILOVER'] == '0'
        assert env['FACTORY_AGENT_OPENAI_BASE_URL'] == agy_url
        assert env['FACTORY_REVIEW_OPENAI_BASE_URL'] == agy_url
        assert env['FACTORY_PLANNER_MODEL'] == 'agy/gemini-helium-medium'
        assert env['FACTORY_SCHEDULER_MODEL'] == 'agy/gemini-helium-medium'
        assert env['FACTORY_ACTOR_MODEL'] == 'agy/gemini-helium-medium'
        assert 'FACTORY_AGENT_API_KEY' not in env
    finally:
        srv.shutdown()
        srv.server_close()


def test_nc2_agy_prefix_implicitly_pins_and_rejects_gemini_cli_role_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    agy_url, _hits, srv = _start_health_server(['codex', 'gemini', 'agy'])
    try:
        monkeypatch.setenv('FACTORY_BRIDGE_FAILOVER', '1')
        monkeypatch.setenv('FACTORY_MODEL_POOL_OPENAI_BASE_URL', agy_url)
        snapshot = {
            'env': {
                'FACTORY_AGENT_MODEL': 'agy/gemini-helium-medium',
                'FACTORY_REVIEW_MODEL': 'gemini-2.5-pro',
            },
        }
        with pytest.raises(ValueError, match='agy|conflict|pinned'):
            gui_wave_executor._worker_environment(model_snapshot=snapshot)
    finally:
        srv.shutdown()
        srv.server_close()


def test_nc2_agy_prefix_rejects_empty_or_malformed_model_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    agy_url, _hits, srv = _start_health_server(['agy'])
    try:
        monkeypatch.setenv('FACTORY_MODEL_POOL_OPENAI_BASE_URL', agy_url)
        for bad in ('agy/', 'agy/bad model!'):
            with pytest.raises(ValueError):
                gui_wave_executor._worker_environment(
                    model_snapshot={'pinned_provider': 'agy', 'env': {'FACTORY_AGENT_MODEL': bad}}
                )
    finally:
        srv.shutdown()
        srv.server_close()


def test_nc2_unpinned_managed_routing_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    pool = ModelPoolService(tmp_path / 'pool')
    pool.save_routing({
        'default_provider': 'gemini',
        'default_model': 'gemini-2.5-pro',
        'role_models': {'actor': 'gemini-2.5-flash'},
    })
    env = gui_wave_executor._worker_environment()
    assert env['FACTORY_AGENT_MODEL'] == 'gemini-2.5-pro'
    assert env['FACTORY_ACTOR_MODEL'] == 'gemini-2.5-flash'
    assert env.get('FACTORY_PINNED_PROVIDER') in (None, '')


# ---------------------------------------------------------------------------
# NC-3 & NC-4: factory_api safe diagnostic distinctions, redaction, observe()
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ('payload', 'expected_status', 'expected_code', 'expected_reason'),
    [
        (
            {'model': 'gemini-3.5-flash', 'stream': True, 'messages': [{'role': 'user', 'content': 'hi'}]},
            400,
            'unsupported_streaming_request',
            'STREAMING_UNSUPPORTED',
        ),
        (
            {'model': 'gemini-3.5-flash', 'messages': [{'role': 'bogus_role', 'content': 'hi'}]},
            400,
            'invalid_messages',
            'INVALID_MESSAGES',
        ),
        (
            {
                'model': 'gemini-3.5-flash',
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': [
                    {'type': 'function', 'function': {'name': 'dup', 'parameters': {'type': 'object'}}},
                    {'type': 'function', 'function': {'name': 'dup', 'parameters': {'type': 'object'}}},
                ],
            },
            400,
            'invalid_tool_definition',
            'INVALID_TOOLS',
        ),
        (
            {
                'model': 'gemini-3.5-flash',
                'messages': [{'role': 'user', 'content': 'hi'}],
                'tools': [
                    {'type': 'function', 'function': {'name': 'bad', 'parameters': {'type': 'not-a-type'}}},
                ],
            },
            400,
            'invalid_tool_definition',
            'INVALID_TOOLS',
        ),
        (
            {'model': 'totally-unknown-model-xyz', 'messages': [{'role': 'user', 'content': 'hi'}]},
            400,
            'invalid_model',
            'INVALID_MODEL',
        ),
    ],
)
def test_nc3_nc4_pre_dispatch_400_distinct_codes_and_observed_with_ts(
    tmp_path: Path, payload: dict, expected_status: int, expected_code: str, expected_reason: str
):
    timings: list[dict] = []
    pool = ModelPoolService(tmp_path / 'pool')

    async def _never(*_a, **_kw):
        raise AssertionError('invoke must not run for pre-dispatch rejection')

    app = create_app(_never, model='gpt-6.2-sol', token='tok', observe=timings.append, pool=pool)
    client = TestClient(app)
    resp = client.post('/v1/chat/completions', headers={'Authorization': 'Bearer tok'}, json=payload)
    assert resp.status_code == expected_status
    err = resp.json()['error']
    assert err['code'] == expected_code
    assert err['reason_code'] == expected_reason
    assert len(timings) == 1
    row = timings[0]
    assert row['reason_code'] == expected_reason
    assert row['http_status'] == expected_status
    assert row['request_id'].startswith('chatcmpl-')
    assert resp.headers.get('x-request-id') == row['request_id']
    assert row['ts'].endswith('Z')
    datetime.fromisoformat(row['ts'].replace('Z', '+00:00'))


@pytest.mark.parametrize(
    ('exc', 'expected_status', 'expected_code', 'expected_reason'),
    [
        (_FakeAgyTunnelError('AUTH_REQUIRED', diagnostic_class='login_expired'), 401, 'auth_required', 'AUTH_REQUIRED'),
        (_FakeAgyTunnelError('BRIDGE_AUTH_REQUIRED', diagnostic_class='bad_token'), 401, 'bridge_auth_required', 'BRIDGE_AUTH_REQUIRED'),
        (_FakeAgyTunnelError('QUOTA_DEPLETED', diagnostic_class='daily_limit'), 429, 'model_quota_depleted', 'QUOTA_DEPLETED'),
        (_FakeAgyTunnelError('PROVIDER_OVERLOADED', diagnostic_class='queue_full'), 429, 'provider_overloaded', 'PROVIDER_OVERLOADED'),
        (_FakeAgyTunnelError('RUNTIME_TIMEOUT', diagnostic_class='deadline_hit'), 504, 'model_deadline_exceeded', 'RUNTIME_TIMEOUT'),
        (_FakeAgyTunnelError('INVALID_OUTPUT', diagnostic_class='missing_result'), 502, 'invalid_model_reply', 'INVALID_OUTPUT'),
        (_FakeAgyTunnelError('PROVIDER_UNAVAILABLE', diagnostic_class='tunnel_down'), 502, 'provider_unavailable', 'PROVIDER_UNAVAILABLE'),
        (_FakeAgyTunnelError('MODEL_UNAVAILABLE', diagnostic_class='route_pin_mismatch'), 502, 'model_unavailable', 'MODEL_UNAVAILABLE'),
        (_FakeAgyTunnelError('TOOLS_UNAVAILABLE', diagnostic_class='native_tool_seen'), 502, 'tools_unavailable', 'TOOLS_UNAVAILABLE'),
        (_FakeAgyTunnelError('TURN_FAILED', diagnostic_class='nonzero_exit'), 502, 'model_transport_failed', 'TURN_FAILED'),
        (GeminiCliError('AUTH_REQUIRED', diagnostic_class='expired'), 401, 'auth_required', 'AUTH_REQUIRED'),
        (CodexError('QUOTA_DEPLETED'), 429, 'model_quota_depleted', 'QUOTA_DEPLETED'),
    ],
)
def test_nc3_provider_error_distinct_safe_codes(
    tmp_path: Path, exc: BaseException, expected_status: int, expected_code: str, expected_reason: str
):
    timings: list[dict] = []
    pool = ModelPoolService(tmp_path / 'pool')

    async def _fail(*_a, **_kw):
        raise exc

    app = create_app(_fail, model='gpt-6.2-sol', token='tok', observe=timings.append, pool=pool)
    client = TestClient(app)
    resp = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={'model': 'gemini-3.5-flash', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert resp.status_code == expected_status
    err = resp.json()['error']
    assert err['code'] == expected_code
    assert err['reason_code'] == expected_reason
    row = timings[-1]
    assert row['reason_code'] == expected_reason
    assert row['http_status'] == expected_status
    assert row['ts'].endswith('Z')
    assert row['request_id'] == resp.headers.get('x-request-id')


def test_nc3_malformed_provider_error_fields_never_leak_secrets_or_emails(tmp_path: Path):
    timings: list[dict] = []
    pool = ModelPoolService(tmp_path / 'pool')
    secret_tok = 'ya29.secret_token_never_leak'
    email = 'operator@example.org'
    win_path = r'C:\Users\operator\secret.key'

    async def _fail(*_a, **_kw):
        raise _FakeAgyTunnelError(
            'PROVIDER_UNAVAILABLE',
            diagnostic_class=f'bad {email} {win_path}',
            message=f'stderr: {secret_tok} {email} {win_path}',
        )

    app = create_app(_fail, model='gpt-6.2-sol', token='tok', observe=timings.append, pool=pool)
    client = TestClient(app)
    resp = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={'model': 'gemini-3.5-flash', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert resp.status_code == 502
    assert resp.json()['error']['reason_code'] == 'PROVIDER_UNAVAILABLE'
    combined = resp.text + json.dumps(timings)
    for forbidden in (secret_tok, email, 'secret.key', 'stderr:'):
        assert forbidden not in combined


def test_nc4_observe_forwards_identity_provenance_and_usage_known(tmp_path: Path):
    timings: list[dict] = []

    async def _ok(*_a, **_kw):
        return {
            'text': 'hello',
            'usage': {},
            'usage_known': False,
            'identity': {
                'provider': 'agy',
                'effective': 'gemini-helium-medium',
                'effective_source': 'cli_unreported',
                'transport': 'agy-stream-json-stdin',
                'transport_version': '1.2.3',
                'cli_confirmed_model': None,
            },
        }

    app = create_app(_ok, model='gemini-helium-medium', token='tok', observe=timings.append)
    client = TestClient(app)
    resp = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert resp.status_code == 200
    assert 'usage' not in resp.json()
    row = timings[-1]
    assert row['ts'].endswith('Z')
    assert row['provider'] == 'agy'
    assert row['effective_source'] == 'cli_unreported'
    assert row['transport'] == 'agy-stream-json-stdin'
    assert row['transport_version'] == '1.2.3'
    assert 'cli_confirmed_model' in row and row['cli_confirmed_model'] is None
    assert row['usage_known'] is False


# ---------------------------------------------------------------------------
# NC-5: Retry loop refuses non-retryable codes and respects remaining deadline
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'code',
    [
        'AUTH_REQUIRED',
        'BRIDGE_AUTH_REQUIRED',
        'QUOTA_DEPLETED',
        'INVALID_MODEL',
        'MODEL_UNAVAILABLE',
        'CLI_NOT_INSTALLED',
        'TOOLS_UNAVAILABLE',
        'INVALID_OUTPUT',
        'PROVIDER_UNAVAILABLE',
        'PROVIDER_OVERLOADED',
    ],
)
def test_nc5_retry_loop_refuses_non_retryable_codes(monkeypatch: pytest.MonkeyPatch, code: str):
    monkeypatch.setenv('FACTORY_BRIDGE_RETRIES', '3')
    calls = 0

    async def _fail(*_a, **_kw):
        nonlocal calls
        calls += 1
        raise _FakeAgyTunnelError(code)

    app = create_app(_fail, model='gemini-helium-medium', token='tok')
    client = TestClient(app)
    resp = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert resp.status_code in (400, 401, 429, 502)
    assert calls == 1


@pytest.mark.parametrize('code,expected_status', [('TURN_FAILED', 502), ('RUNTIME_TIMEOUT', 504)])
def test_nc5_retry_loop_never_sleep_retries_past_caller_deadline(
    monkeypatch: pytest.MonkeyPatch, code: str, expected_status: int
):
    monkeypatch.setenv('FACTORY_BRIDGE_RETRIES', '3')
    calls = 0
    seen_timeouts: list[float] = []

    async def _fail(*_a, **kw):
        nonlocal calls
        calls += 1
        seen_timeouts.append(kw['timeout_s'])
        raise _FakeAgyTunnelError(code)

    app = create_app(_fail, model='gemini-helium-medium', token='tok')
    client = TestClient(app)
    t0 = time.monotonic()
    resp = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok', 'X-Rsi-Provider-Timeout-Ms': '500'},
        json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    elapsed = time.monotonic() - t0
    assert resp.status_code == expected_status
    assert calls == 1
    assert elapsed < 1.5
    assert seen_timeouts and seen_timeouts[0] <= 0.55


# ---------------------------------------------------------------------------
# NC-6: #538 HTTP-status-vs-quoted-assistant-text semantics preserved
# ---------------------------------------------------------------------------

def test_nc6_quoted_error_text_in_assistant_reply_stays_http_200():
    quoted = 'Error code: 401 AUTH_REQUIRED; quoted Error code: 500 - Failed to parse tool call arguments as JSON; QUOTA_DEPLETED'

    async def _ok(*_a, **_kw):
        return {
            'text': quoted,
            'usage': {'input_tokens': 5, 'output_tokens': 12},
            'usage_known': True,
            'identity': {'effective': 'gemini-helium-medium', 'provider': 'agy'},
        }

    app = create_app(_ok, model='gemini-helium-medium', token='tok')
    client = TestClient(app)
    resp = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'quote errors'}]},
    )
    assert resp.status_code == 200
    assert resp.json()['choices'][0]['message']['content'] == quoted


@pytest.mark.parametrize('status,expected', [(400, 'model_api_bad_request'), (503, 'model_api_unreachable')])
def test_nc6_gui_wave_attempts_http_status_beats_quoted_500(status: int, expected: str):
    text = f'Error code: {status} - quoted Error code: 500 - Failed to parse tool call arguments as JSON'
    assert gui_wave_attempts.failure_details(text, stage='factory')['error_id'] == expected
