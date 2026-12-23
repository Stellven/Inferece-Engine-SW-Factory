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
    profile_file.write_text(
        json.dumps({'top_ops': [{'op': 'MUL_MAT', 'shape': [4096, 1], 'gpu_us_per_token': 12.5}]}) + '\n',
        encoding='utf-8',
    )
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
    assert resp.status_code in (400, 401, 429, 502, 503)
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


# ---------------------------------------------------------------------------
# T8 H2: Pinned routing snapshot, override validation, pool/auto & single load
# ---------------------------------------------------------------------------

def test_h2_capture_model_snapshot_includes_pinned_provider_and_rejects_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from jiuwenswarm.factory.cockpit_adapters import ContinuousRunController

    pool_root = tmp_path / 'pool'
    _clear_routing_env(monkeypatch, pool_root)
    monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
    monkeypatch.setenv('FACTORY_AGENT_MODEL', 'agy/gemini-helium-medium')
    snap_env = ContinuousRunController._capture_model_snapshot()
    assert snap_env['pinned_provider'] == 'agy'

    monkeypatch.delenv('FACTORY_PINNED_PROVIDER', raising=False)
    pool_root.mkdir(parents=True, exist_ok=True)
    (pool_root / 'routing.json').write_text(
        json.dumps({
            'default_provider': 'gemini',
            'default_model': 'gemini-2.5-pro',
            'pinned_provider': 'gemini',
            'role_models': {},
        }),
        encoding='utf-8',
    )
    snap_file = ContinuousRunController._capture_model_snapshot()
    assert snap_file['pinned_provider'] == 'gemini'

    monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
    with pytest.raises(ValueError, match='pinned_provider|conflict'):
        ContinuousRunController._capture_model_snapshot()


def test_h2_cc_factory_override_validated_against_pinned_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import sys
    import types
    from jiuwenswarm.factory import cc_factory

    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    monkeypatch.delenv('FACTORY_CC_FACTORY_MODEL', raising=False)
    called = []

    async def _fake_deep_agent(**kwargs):
        called.append(kwargs)
        return {'result_type': 'answer', 'output': '{"ok": true}'}

    fake_dar = types.ModuleType('jiuwenswarm.factory.deep_agent_runtime')
    fake_dar.invoke_factory_deep_agent = _fake_deep_agent
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.deep_agent_runtime', fake_dar)
    monkeypatch.setenv('FACTORY_AGENT_OPENAI_BASE_URL', 'http://127.0.0.1:18768/v1')
    monkeypatch.setenv('FACTORY_ACTOR_MODEL', 'agy/gemini-helium-medium')
    monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
    monkeypatch.setenv('FACTORY_CC_FACTORY_MODEL', 'gpt-6.2-sol')

    with pytest.raises(ValueError, match='FACTORY_CC_FACTORY_MODEL|pinned|conflict'):
        asyncio.run(cc_factory._jiuwen_turn('actor', 'sess-1', {'instruction': 'test'}, 5.0))
    assert called == []

    # Implicit agy pin (no FACTORY_PINNED_PROVIDER) must also refuse non-agy override.
    monkeypatch.delenv('FACTORY_PINNED_PROVIDER', raising=False)
    monkeypatch.setenv('FACTORY_CC_FACTORY_MODEL', 'gemini-2.5-pro')
    with pytest.raises(ValueError, match='FACTORY_CC_FACTORY_MODEL|agy|conflict'):
        asyncio.run(cc_factory._jiuwen_turn('actor', 'sess-2', {'instruction': 'test'}, 5.0))
    assert called == []

    # Matching override is permitted.
    monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
    monkeypatch.setenv('FACTORY_CC_FACTORY_MODEL', 'agy/gemini-helium-medium')
    res = asyncio.run(cc_factory._jiuwen_turn('actor', 'sess-3', {'instruction': 'test'}, 5.0))
    assert res == {'ok': True}
    assert len(called) == 1 and called[0]['model_name'] == 'agy/gemini-helium-medium'


def test_h2_routing_validator_rejects_cc_factory_override_and_review_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from jiuwenswarm.factory import node_check

    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    monkeypatch.delenv('FACTORY_CC_FACTORY_MODEL', raising=False)
    monkeypatch.delenv('FACTORY_REVIEW_CMD', raising=False)
    agy_url, _hits, srv = _start_health_server(['agy'])
    try:
        monkeypatch.setenv('FACTORY_MODEL_POOL_OPENAI_BASE_URL', agy_url)
        snapshot = {
            'pinned_provider': 'agy',
            'default_model': 'agy/gemini-helium-medium',
            'env': {'FACTORY_AGENT_MODEL': 'agy/gemini-helium-medium'},
        }
        monkeypatch.setenv('FACTORY_CC_FACTORY_MODEL', 'gpt-6.2-sol')
        with pytest.raises(ValueError, match='FACTORY_CC_FACTORY_MODEL|pinned|conflict'):
            gui_wave_executor._worker_environment(model_snapshot=snapshot)

        monkeypatch.delenv('FACTORY_CC_FACTORY_MODEL', raising=False)
        monkeypatch.setenv('FACTORY_REVIEW_CMD', 'python -c "print(1)"')
        with pytest.raises(ValueError, match='FACTORY_REVIEW_CMD|pinned|conflict'):
            gui_wave_executor._worker_environment(model_snapshot=snapshot)

        # node_check.default_reviewer() itself must fail closed when pinned.
        monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
        with pytest.raises(node_check.CheckError, match='FACTORY_REVIEW_CMD|pinned'):
            node_check.default_reviewer()

        monkeypatch.delenv('FACTORY_REVIEW_CMD', raising=False)
        monkeypatch.setenv('FACTORY_REVIEW_OPENAI_BASE_URL', agy_url)
        monkeypatch.setenv('FACTORY_REVIEW_MODEL', 'gpt-6.2-sol')
        with pytest.raises(node_check.CheckError, match='FACTORY_REVIEW_MODEL|pinned|conflict'):
            node_check.default_reviewer()

        # Implicit agy pin via FACTORY_AGENT_MODEL must also block FACTORY_REVIEW_CMD.
        monkeypatch.delenv('FACTORY_PINNED_PROVIDER', raising=False)
        monkeypatch.setenv('FACTORY_AGENT_MODEL', 'agy/gemini-helium-medium')
        monkeypatch.setenv('FACTORY_REVIEW_CMD', 'python -c "print(1)"')
        with pytest.raises(node_check.CheckError, match='FACTORY_REVIEW_CMD|agy|pinned'):
            node_check.default_reviewer()
    finally:
        monkeypatch.delenv('FACTORY_CC_FACTORY_MODEL', raising=False)
        monkeypatch.delenv('FACTORY_REVIEW_CMD', raising=False)
        srv.shutdown()
        srv.server_close()


def test_h2_pool_rejects_contradictory_config_checks_prefix_before_strip_and_loads_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from jiuwenswarm.server.runtime.model_pool.agy_tunnel import AgyTunnelError

    pool_root = tmp_path / 'pool'
    _clear_routing_env(monkeypatch, pool_root)
    pool = ModelPoolService(pool_root)

    for bad_payload in (
        {'default_provider': 'codex', 'default_model': 'agy/gemini-helium-medium'},
        {'default_provider': 'gemini', 'default_model': 'gpt-6.2-sol'},
        {'default_provider': 'agy', 'default_model': 'gemini-2.5-pro'},
        {'default_provider': 'codex', 'default_model': 'gemini-2.5-pro'},
    ):
        with pytest.raises(ValueError):
            pool.save_routing(bad_payload)

    # Hand-edited contradictory routing.json must fail closed on load_routing().
    pool_root.mkdir(parents=True, exist_ok=True)
    (pool_root / 'routing.json').write_text(
        json.dumps({
            'default_provider': 'codex',
            'default_model': 'agy/gemini-helium-medium',
            'failover_enabled': False,
            'role_models': {},
        }),
        encoding='utf-8',
    )
    with pytest.raises(ValueError):
        pool.load_routing()

    # resolve_route('pool/auto') must check prefix BEFORE stripping even with direct routing dict.
    with pytest.raises(ValueError):
        pool.resolve_route(
            'pool/auto',
            routing={
                'default_provider': 'codex',
                'default_model': 'agy/gemini-helium-medium',
                'failover_enabled': False,
            },
        )

    # Conflicting env vs routing.json pinned_provider must fail closed.
    (pool_root / 'routing.json').write_text(
        json.dumps({
            'default_provider': 'codex',
            'default_model': 'gpt-6.2-sol',
            'pinned_provider': 'codex',
            'failover_enabled': False,
            'role_models': {},
        }),
        encoding='utf-8',
    )
    monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
    with pytest.raises(ValueError, match='pinned_provider|conflict'):
        pool.load_routing()

    # invoke_governed must load routing ONCE per invocation.
    monkeypatch.delenv('FACTORY_PINNED_PROVIDER', raising=False)
    calls = {'load': 0, 'codex': 0}

    class _FakeCodex:
        async def invoke_governed(self, _prompt, *, model, system='', timeout_s=30.0):
            calls['codex'] += 1
            return {'text': 'ok', 'usage': {}, 'identity': {'effective': model, 'provider': 'codex'}}

    (pool_root / 'routing.json').write_text(
        json.dumps({
            'default_provider': 'codex',
            'default_model': 'gpt-6.2-sol',
            'failover_enabled': False,
            'role_models': {},
        }),
        encoding='utf-8',
    )
    pool_single = ModelPoolService(pool_root, codex_service=_FakeCodex())
    orig_load = pool_single.load_routing

    def _counting_load():
        calls['load'] += 1
        return orig_load()

    monkeypatch.setattr(pool_single, 'load_routing', _counting_load)
    res = asyncio.run(pool_single.invoke_governed('hello', model='pool/auto'))
    assert res['text'] == 'ok'
    assert calls['load'] == 1
    assert calls['codex'] == 1

    # Explicit pin mismatch on pool/auto fails closed without invoking Codex.
    (pool_root / 'routing.json').write_text(
        json.dumps({
            'default_provider': 'codex',
            'default_model': 'gpt-6.2-sol',
            'pinned_provider': 'agy',
            'failover_enabled': False,
            'role_models': {},
        }),
        encoding='utf-8',
    )
    calls['load'] = 0
    calls['codex'] = 0
    with pytest.raises(AgyTunnelError):
        asyncio.run(pool_single.invoke_governed('hello', model='pool/auto'))
    assert calls['load'] == 1
    assert calls['codex'] == 0


def test_h2_execute_wave_exposes_pinned_routing_env_to_compile_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import os
    from jiuwenswarm.factory import intent_compiler

    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    agy_url, _hits, srv = _start_health_server(['agy'])
    try:
        monkeypatch.setenv('FACTORY_MODEL_POOL_OPENAI_BASE_URL', agy_url)
        spec, wave_dir, _captured, stop_cls = _setup_fresh_execute_wave(tmp_path, monkeypatch, 'present')
        spec['model_snapshot'] = {
            'pinned_provider': 'agy',
            'default_model': 'agy/gemini-helium-medium',
            'env': {'FACTORY_AGENT_MODEL': 'agy/gemini-helium-medium'},
        }
        seen_env: dict[str, str | None] = {}

        async def _spy_compile(_grounding, intent_dir, **_kw):
            seen_env['pinned'] = os.environ.get('FACTORY_PINNED_PROVIDER')
            seen_env['intent_model'] = os.environ.get('FACTORY_INTENT_MODEL')
            seen_env['planner_model'] = os.environ.get('FACTORY_PLANNER_MODEL')
            seen_env['failover'] = os.environ.get('FACTORY_BRIDGE_FAILOVER')
            seen_env['base_url'] = os.environ.get('FACTORY_AGENT_OPENAI_BASE_URL')
            intent_dir.mkdir(parents=True, exist_ok=True)
            (intent_dir / 'contract.yaml').write_bytes(b'contract: {}\n')
            return {'state': 'succeeded'}

        monkeypatch.setattr(intent_compiler, 'compile_intent', _spy_compile)
        with pytest.raises(stop_cls, match='reached_ctrl_run'):
            asyncio.run(gui_wave_executor.execute_wave(spec, wave_dir))

        assert seen_env == {
            'pinned': 'agy',
            'intent_model': 'agy/gemini-helium-medium',
            'planner_model': 'agy/gemini-helium-medium',
            'failover': '0',
            'base_url': agy_url,
        }
        assert os.environ.get('FACTORY_PINNED_PROVIDER') is None
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# T8 H3: Atomic endpoint + auth credential binding
# ---------------------------------------------------------------------------

def test_h3_explicit_agent_fallback_never_forwards_reviewer_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    agy_url, _hits, srv = _start_health_server(['agy'])
    try:
        agent_tok = tmp_path / 'agent.token'
        agent_tok.write_text('agent-bridge-token\n', encoding='utf-8')
        rev_tok = tmp_path / 'reviewer.token'
        rev_tok.write_text('reviewer-secret-token\n', encoding='utf-8')

        # Trigger lines 503-508 explicit_agent fallback (FACTORY_MODEL_POOL_OPENAI_BASE_URL unset).
        monkeypatch.setenv('FACTORY_AGENT_OPENAI_BASE_URL', agy_url)
        monkeypatch.setenv('FACTORY_AGENT_API_KEY_FILE', str(agent_tok))
        monkeypatch.setenv('FACTORY_REVIEW_OPENAI_BASE_URL', 'https://reviewer.example.com/v1')
        monkeypatch.setenv('FACTORY_REVIEW_API_KEY', 'sk-reviewer-only-secret')
        monkeypatch.setenv('FACTORY_REVIEW_API_KEY_FILE', str(rev_tok))

        snapshot = {
            'pinned_provider': 'agy',
            'default_model': 'agy/gemini-helium-medium',
            'env': {'FACTORY_AGENT_MODEL': 'agy/gemini-helium-medium'},
        }
        env = gui_wave_executor._worker_environment(model_snapshot=snapshot)
        assert env['FACTORY_REVIEW_OPENAI_BASE_URL'] == agy_url
        assert env.get('FACTORY_REVIEW_API_KEY') is None
        assert env.get('FACTORY_REVIEW_API_KEY_FILE') == str(agent_tok)
        assert env.get('FACTORY_REVIEW_AUTH_ORIGIN') == agy_url.removesuffix('/v1')

        # Sub-case: agent has NO credential -> reviewer credential must be cleared, never kept.
        monkeypatch.delenv('FACTORY_AGENT_API_KEY_FILE', raising=False)
        env2 = gui_wave_executor._worker_environment(model_snapshot=snapshot)
        assert env2['FACTORY_REVIEW_OPENAI_BASE_URL'] == agy_url
        assert 'FACTORY_REVIEW_API_KEY' not in env2
        assert 'FACTORY_REVIEW_API_KEY_FILE' not in env2
    finally:
        srv.shutdown()
        srv.server_close()


def test_h3_pool_bridge_route_without_token_file_clears_incompatible_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    agy_url, _hits, srv = _start_health_server(['agy'])
    try:
        monkeypatch.setenv('FACTORY_MODEL_POOL_OPENAI_BASE_URL', agy_url)
        monkeypatch.setenv('FACTORY_AGENT_OPENAI_BASE_URL', 'https://agent.example.com/v1')
        monkeypatch.setenv('FACTORY_AGENT_API_KEY', 'sk-agent-foreign-secret')
        monkeypatch.setenv('FACTORY_REVIEW_OPENAI_BASE_URL', 'https://reviewer.example.com/v1')
        monkeypatch.setenv('FACTORY_REVIEW_API_KEY', 'sk-reviewer-foreign-secret')
        monkeypatch.setenv('FACTORY_AGENT_MODEL', 'agy/gemini-helium-medium')

        env = dict(__import__('os').environ)
        assert gui_wave_executor._apply_model_pool_bridge_route(env, required_provider='agy', force_all_urls=True)
        assert env['FACTORY_AGENT_OPENAI_BASE_URL'] == agy_url
        assert env['FACTORY_REVIEW_OPENAI_BASE_URL'] == agy_url
        assert 'FACTORY_AGENT_API_KEY' not in env
        assert 'FACTORY_REVIEW_API_KEY' not in env
    finally:
        srv.shutdown()
        srv.server_close()


def test_h3_node_check_refuses_mismatched_reviewer_credential_origin(
    monkeypatch: pytest.MonkeyPatch
):
    import sys
    import types
    from jiuwenswarm.factory import node_check

    monkeypatch.delenv('FACTORY_PINNED_PROVIDER', raising=False)
    monkeypatch.delenv('FACTORY_REVIEW_CMD', raising=False)
    monkeypatch.setenv('FACTORY_REVIEW_OPENAI_BASE_URL', 'https://reviewer.example.com/v1')
    monkeypatch.setenv('FACTORY_REVIEW_MODEL', 'gpt-6.2-sol')
    monkeypatch.setenv('FACTORY_REVIEW_API_KEY', 'sk-reviewer-bound-secret')
    monkeypatch.setenv('FACTORY_REVIEW_AUTH_ORIGIN', 'http://127.0.0.1:18768')

    with pytest.raises(node_check.CheckError, match='origin|endpoint|credential'):
        node_check.default_reviewer()

    called = []

    async def _never(**kwargs):
        called.append(kwargs)
        return {'result_type': 'answer', 'output': 'ok'}

    fake_dar = types.ModuleType('jiuwenswarm.factory.deep_agent_runtime')
    fake_dar.invoke_factory_deep_agent = _never
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.deep_agent_runtime', fake_dar)
    reviewer = node_check.JiuwenReviewer('https://other.example.com/v1', 'gpt-6.2-sol')
    with pytest.raises(node_check.ExecutionError, match='origin|endpoint|credential'):
        reviewer('check this')
    assert called == []


# ---------------------------------------------------------------------------
# T8 H4 & M5: factory_api attribution, thinking/total tokens, role tag, 413
# ---------------------------------------------------------------------------

def test_h4_failed_auto_and_gemini_routes_not_attributed_to_codex(tmp_path: Path):
    timings: list[dict] = []
    pool = ModelPoolService(tmp_path / 'pool')

    async def _fail(*_a, **_kw):
        raise _FakeAgyTunnelError('PROVIDER_UNAVAILABLE', diagnostic_class='down')

    app = create_app(_fail, model='gpt-6.2-sol', token='tok', observe=timings.append, pool=pool)
    client = TestClient(app)

    r_auto = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={'model': 'pool/auto', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert r_auto.status_code == 502
    assert timings[-1]['provider'] is None

    r_gem = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={'model': 'gemini-3.5-flash', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert r_gem.status_code == 502
    assert timings[-1]['provider'] == 'gemini'


def test_h4_preserves_thinking_tokens_and_provider_total_tokens():
    timings: list[dict] = []

    async def _ok(*_a, **_kw):
        return {
            'text': 'reasoned',
            'usage': {
                'input_tokens': 10,
                'output_tokens': 20,
                'thinking_tokens': 15,
                'total_tokens': 45,
                'cached_input_tokens': 4,
            },
            'usage_known': True,
            'identity': {'provider': 'agy', 'effective': 'gemini-helium-medium'},
        }

    app = create_app(_ok, model='gemini-helium-medium', token='tok', observe=timings.append)
    resp = TestClient(app).post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'think'}]},
    )
    assert resp.status_code == 200
    usage = resp.json()['usage']
    assert usage['prompt_tokens'] == 10
    assert usage['completion_tokens'] == 20
    assert usage['thinking_tokens'] == 15
    assert usage['total_tokens'] == 45
    assert usage['prompt_tokens_details'] == {'cached_tokens': 4}
    assert timings[-1]['tokens']['thinking_tokens'] == 15
    assert timings[-1]['tokens']['total_tokens'] == 45


def test_h4_role_header_allowlisted_and_sanitized(tmp_path: Path):
    timings: list[dict] = []
    pool = ModelPoolService(tmp_path / 'pool')

    async def _ok(*_a, **_kw):
        return {'text': 'ok', 'usage': {}, 'identity': {'provider': 'codex', 'effective': 'gpt-6.2-sol'}}

    app = create_app(_ok, model='gpt-6.2-sol', token='tok', observe=timings.append, pool=pool)
    client = TestClient(app)

    r1 = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok', 'X-Factory-Role': 'planner'},
        json={'model': 'gpt-6.2-sol', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert r1.status_code == 200
    assert timings[-1]['role'] == 'planner'

    r2 = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok', 'X-Factory-Role': 'actor'},
        json={'model': 'gpt-6.2-sol', 'stream': True, 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert r2.status_code == 400
    assert timings[-1]['role'] == 'actor'

    r3 = client.post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok', 'X-Factory-Role': 'operator@example.com'},
        json={'model': 'gpt-6.2-sol', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert r3.status_code == 200
    assert 'role' not in timings[-1]
    assert 'operator@example.com' not in json.dumps(timings)


def test_m5_preserves_413_payload_too_large_and_client_errors_distinctly(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('FACTORY_BRIDGE_RETRIES', '3')
    cases = [
        (_FakeAgyTunnelError('PAYLOAD_TOO_LARGE', diagnostic_class='body_limit'), 413, 'request_too_large', 'PAYLOAD_TOO_LARGE'),
        (_FakeAgyTunnelError('REQUEST_TOO_LARGE', diagnostic_class='body_limit'), 413, 'request_too_large', 'REQUEST_TOO_LARGE'),
        (_FakeAgyTunnelError('INVALID_MESSAGES', diagnostic_class='bad_msg'), 400, 'invalid_messages', 'INVALID_MESSAGES'),
        (_FakeAgyTunnelError('INVALID_TOOLS', diagnostic_class='bad_tool'), 400, 'invalid_tool_definition', 'INVALID_TOOLS'),
        (_FakeAgyTunnelError('INVALID_REQUEST', diagnostic_class='bad_req'), 400, 'invalid_completion_request', 'INVALID_REQUEST'),
        (_FakeAgyTunnelError('CLI_NOT_INSTALLED', diagnostic_class='missing_bin'), 503, 'cli_not_installed', 'CLI_NOT_INSTALLED'),
    ]
    for exc, expected_status, expected_code, expected_reason in cases:
        calls = 0

        async def _fail(*_a, _exc=exc, **_kw):
            nonlocal calls
            calls += 1
            raise _exc

        app = create_app(_fail, model='gemini-helium-medium', token='tok')
        resp = TestClient(app).post(
            '/v1/chat/completions',
            headers={'Authorization': 'Bearer tok'},
            json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        assert resp.status_code == expected_status, (exc.code, resp.status_code, resp.text)
        err = resp.json()['error']
        assert err['code'] == expected_code
        assert err['reason_code'] == expected_reason
        assert calls == 1

    # Also handle legacy AgyTunnelError('INVALID_MESSAGES', http_status=413).
    from jiuwenswarm.server.runtime.model_pool.agy_tunnel import AgyTunnelError

    async def _legacy_413(*_a, **_kw):
        raise AgyTunnelError('INVALID_MESSAGES', diagnostic_class='relay_error', http_status=413)

    app_legacy = create_app(_legacy_413, model='gemini-helium-medium', token='tok')
    r_leg = TestClient(app_legacy).post(
        '/v1/chat/completions',
        headers={'Authorization': 'Bearer tok'},
        json={'model': 'gemini-helium-medium', 'messages': [{'role': 'user', 'content': 'hi'}]},
    )
    assert r_leg.status_code == 413
    assert r_leg.json()['error']['code'] == 'request_too_large'


# ---------------------------------------------------------------------------
# T8 B2 & H8: Managed task_id + Scheduler dispatch receipt + private snapshot
# ---------------------------------------------------------------------------

def _setup_managed_execute_wave(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_attachment: bool = False,
    tamper_shared_after_resolve: bool = False,
    dispatch_mode: str = 'ok',
):
    import hashlib
    import sys
    import types
    from jiuwenswarm.factory import (
        ai_planner,
        attachments,
        cc_scorecard,
        intent_compiler,
        lab_build,
        requirements,
        reviewer_preflight,
        scheduler_handoff,
        taskgraph,
        tla_check,
    )
    import jiuwenswarm.factory.agent_runtime as agent_runtime
    from jiuwenswarm.factory.store import Store

    if __import__('os').name == 'nt':
        monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _path: None))

    _clear_routing_env(monkeypatch, tmp_path / 'pool')
    wave_root = tmp_path / 'waves'
    campaign_id = 'crun-bbbb2222cccc'
    wave_dir = wave_root / f'gui-wave-{campaign_id}-iter1'
    wave_dir.mkdir(parents=True)
    campaign_home = tmp_path / 'scheduler-store'

    model_file = tmp_path / 'granite.gguf'
    model_file.write_bytes(b'm' * 1024)
    profile_file = tmp_path / 'op_profile.json'
    profile_file.write_text(
        json.dumps({'top_ops': [{'op': 'MUL_MAT', 'shape': [4096, 1], 'gpu_us_per_token': 12.5}]}) + '\n',
        encoding='utf-8',
    )
    stock_file = tmp_path / 'llama-server'
    stock_file.write_bytes(b's')
    cuda_bin = tmp_path / 'cuda' / 'bin'
    cuda_bin.mkdir(parents=True)
    (cuda_bin / 'nvcc').write_bytes(b'n')

    manifest = []
    shared_att_path = None
    att_bytes = b'# immutable spec\nexact content\n'
    if with_attachment:
        staged = attachments.stage_campaign_attachments(
            wave_root,
            {'docs': [{'filename': 'spec.md', 'id': 'design-spec', 'role': 'benchmark_spec', 'content_base64': __import__('base64').b64encode(att_bytes).decode('ascii')}]},
        )
        # Project away pre-M4 filename field so this test stays isolated from fix-compiler-docs's M4 patch.
        manifest = [{k: v for k, v in item.items() if k != 'filename'} for item in staged]
        attachments.materialize_campaign_attachments(wave_root, campaign_id, manifest)
        shared_att_path = wave_root / campaign_id / 'attachments' / 'design-spec.md'

    raw_contract = b'contract: {id: wave-contract}\n'
    wave_contract_sha = hashlib.sha256(raw_contract).hexdigest()
    sched_contract_sha = 'a' * 64
    base_commit = '1' * 40
    head_tree = '2' * 40

    captured: dict = {'compile_docs': None, 'handoff': None, 'attachments_in_store': None}

    fake_dispatch = types.ModuleType('jiuwenswarm.factory.bluezone_wave_dispatch')

    class _FakeWaveMeasurementError(RuntimeError):
        def __init__(self, message, board, receipt):
            super().__init__(message)
            self.board = board
            self.receipt = receipt

    fake_dispatch.WaveMeasurementError = _FakeWaveMeasurementError
    fake_dispatch.preflight = lambda *_a, **_kw: None

    def _fake_dispatch_wave(directory, _inputs, _gpus, _deliveries, handoff, **_kw):
        captured['handoff'] = handoff
        receipt = {
            'job_id': 'job-1',
            'task_id': 'wave-task-xyz',
            'wave_task_id': 'wave-task-xyz',
            'package_id': 'pkg-123',
            'request_id': 'req-456',
            'evidence_id': 'req-456:report',
            'manager_report_sha256': 'b' * 64,
            'report_sha256': 'c' * 64,
            'outcome': 'completed' if dispatch_mode == 'ok' else 'failed',
            'attempt_id': handoff.get('attempt_id'),
            'scheduler_task_ids': [b['task_id'] for b in handoff['pipeline'] if b.get('task_id')],
            'scheduler_task_links': [
                {
                    'wave_task_id': 'wave-task-xyz',
                    'wave_id': directory.name,
                    'scheduler_task_id': b['task_id'],
                    'scheduler_run_id': b.get('run_id'),
                    'batch_id': b.get('batch_id'),
                    'attempt_id': handoff.get('attempt_id'),
                    'plan_id': b.get('plan_id'),
                    'intent_id': b.get('intent_id'),
                    'wave_contract_sha256': b.get('wave_contract_sha256'),
                    'scheduler_contract_sha256': b.get('scheduler_contract_sha256'),
                    'contract_sha256': b.get('scheduler_contract_sha256'),
                }
                for b in handoff['pipeline']
                if b.get('task_id')
            ],
        }
        board = {'campaign_id': directory.name, 'results': []}
        if dispatch_mode == 'measurement_error':
            raise _FakeWaveMeasurementError('no paired candidate', board, receipt)
        return handoff, board, [], receipt

    fake_dispatch.dispatch_wave = _fake_dispatch_wave
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.bluezone_wave_dispatch', fake_dispatch)
    # `gui_wave_executor.execute_wave` uses `from . import bluezone_wave_dispatch`, which reads the
    # package attribute before `sys.modules` if an earlier test already imported the real module.
    import jiuwenswarm.factory as factory_pkg
    monkeypatch.setattr(factory_pkg, 'bluezone_wave_dispatch', fake_dispatch, raising=False)

    fake_controller_mod = types.ModuleType('jiuwenswarm.factory.controller')

    class _FakeController:
        def __init__(self, home, grants=None):
            self.store = Store(home)

        async def run(self, _tid):
            return {'outcome': 'delivered'}

    fake_controller_mod.Controller = _FakeController
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.controller', fake_controller_mod)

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
    monkeypatch.setattr(
        gui_wave_executor,
        '_inputs',
        lambda *_a, **_kw: {'model': model_file, 'profile': profile_file, 'stock': stock_file, 'cuda': tmp_path / 'cuda'},
    )
    monkeypatch.setattr(gui_wave_executor, '_source_revision', lambda *_a, **_kw: base_commit)
    monkeypatch.setattr(gui_wave_executor, '_campaign_home', lambda *_a, **_kw: campaign_home)
    monkeypatch.setattr(gui_wave_executor, '_campaign_batch_size', lambda *_a, **_kw: 1)
    monkeypatch.setattr(gui_wave_executor, '_wave_receipt_history', lambda *_a, **_kw: [])
    monkeypatch.setattr(gui_wave_executor, '_lane_offer_history', lambda *_a, **_kw: [])
    monkeypatch.setattr(gui_wave_executor, '_retained_wave_plan', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_record_lane_offers', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_publish_cuda_profile', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_update_cc_scorecard', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_default_profiling_policy', lambda *_a, **_kw: None)
    monkeypatch.setattr(gui_wave_executor, '_ranked', lambda *_a, **_kw: (_ for _ in ()).throw(ValueError('no winner')))
    monkeypatch.setattr(
        gui_wave_executor,
        '_delivery_sources',
        lambda *_a, **_kw: [{
            'node_id': 'd1',
            'package_id': 'pkg-123',
            'bundle_sha256': 'd' * 64,
            'source': {'base_commit': base_commit, 'head_tree': head_tree},
            'runtime': {},
            'arm': 'arm1',
        }],
    )
    monkeypatch.setattr(cc_scorecard, 'compute_scorecard', lambda *_a, **_kw: {})
    monkeypatch.setattr('jiuwenswarm.factory.gui_wave_lab.staged_quant', lambda _p: 'Q4_K_M')
    monkeypatch.setattr('jiuwenswarm.factory.profile_gaps.offer_releases', lambda *_a, **_kw: None)
    monkeypatch.setattr('jiuwenswarm.factory.profile_gaps.qualified_releases', lambda *_a, **_kw: {})
    monkeypatch.setattr('jiuwenswarm.factory.profile_gaps.route_campaign_profiles', lambda *_a, **_kw: None)

    onto_dir = tmp_path / 'src-ontology'
    (onto_dir / 'examples' / 'specs' / 'bluezone-sm89.target.yaml').parent.mkdir(parents=True, exist_ok=True)
    (onto_dir / 'examples' / 'specs' / 'bluezone-sm89.target.yaml').write_text(
        '\n'.join([
            'id: bluezone-sm89',
            'kind: engine_spec',
            'spec_level: target',
            'contract:',
            '  requirements:',
            '    - quantity: memory_budget',
            '      unit: MiB',
            '      pool: gpu_vram',
            '      value: 24576',
        ]) + '\n',
        encoding='utf-8',
    )
    monkeypatch.setattr(intent_compiler, 'ontology_root', lambda: onto_dir)

    async def _fake_compile_intent(_grounding, intent_dir, *, docs=None, **_kw):
        captured['compile_docs'] = docs
        if tamper_shared_after_resolve and shared_att_path is not None:
            import os
            os.chmod(shared_att_path, 0o644)
            shared_att_path.write_bytes(b'TAMPERED-BYTES-AFTER-RESOLVE!!')
        intent_dir.mkdir(parents=True, exist_ok=True)
        (intent_dir / 'contract.yaml').write_bytes(raw_contract)
        return {'state': 'succeeded'}

    monkeypatch.setattr(intent_compiler, 'compile_intent', _fake_compile_intent)
    monkeypatch.setattr(intent_compiler, 'new_intent_id', lambda: 'intent-b2-1')
    monkeypatch.setattr(
        requirements,
        'load',
        lambda _p: {
            'contract': {},
            'workspace_resources': {'documents': manifest},
        },
    )
    monkeypatch.setattr(requirements, 'engine_info', lambda _c: {'revision': base_commit})
    monkeypatch.setattr(requirements, 'target_info', lambda _c: {'profile': 'bluezone-sm89'})
    monkeypatch.setattr(requirements, 'document_citations_info', lambda _c: [])

    async def _fake_synthesize(_contract, plan_dir, **_kw):
        plan_dir.mkdir(parents=True, exist_ok=True)
        (plan_dir / 'graph.json').write_text('{"nodes": []}\n', encoding='utf-8')
        (plan_dir / 'plan-record.json').write_text('{}\n', encoding='utf-8')
        return {'state': 'succeeded', 'round': 1}

    monkeypatch.setattr(ai_planner, 'synthesize', _fake_synthesize)
    monkeypatch.setattr(ai_planner, 'new_plan_id', lambda: 'plan-b2-1')
    monkeypatch.setattr(lab_build, 'sha256_file', lambda _p: 'e' * 64)
    monkeypatch.setattr(taskgraph, 'plan_get', lambda *_a, **_kw: {'nodes': []})

    def _fake_ingest(_graph_path, home, **kwargs):
        tid = kwargs['task_id']
        with Store(home) as st:
            st.create_task({
                'task_id': tid,
                'objective': 'managed wave',
                'allowed_effects': [],
                'source': {'pre_integration_commit': base_commit},
            })
        return {
            'task_id': tid,
            'run_id': 'run-b2-1',
            'source_contract_digest': sched_contract_sha,
        }

    monkeypatch.setattr(scheduler_handoff, 'ingest_graph_for_scheduler', _fake_ingest)

    spec = {
        'campaign_id': campaign_id,
        'wave_id': wave_dir.name,
        'iteration': 1,
        'attempt_id': 'att-b2-1',
        'target_profile': 'bluezone-sm89',
        'prompt': 'Optimize decode.',
        'dimension_shape': '1x1x1',
        'deliveries_per_run': 1,
        **({'attachments': manifest} if manifest else {}),
    }
    return spec, wave_dir, campaign_home, wave_contract_sha, sched_contract_sha, shared_att_path, att_bytes, captured, fake_dispatch.WaveMeasurementError


@pytest.mark.parametrize('dispatch_mode', ['ok', 'measurement_error'])
def test_b2_managed_execute_wave_retains_task_id_and_persists_scheduler_dispatch_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatch_mode: str
):
    from jiuwenswarm.factory.store import Store

    if __import__('os').name == 'nt':
        monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _path: None))

    spec, wave_dir, campaign_home, wave_sha, sched_sha, _shared, _att_bytes, captured, meas_err = (
        _setup_managed_execute_wave(tmp_path, monkeypatch, dispatch_mode=dispatch_mode)
    )
    with pytest.raises(meas_err if dispatch_mode == 'measurement_error' else ValueError):
        asyncio.run(gui_wave_executor.execute_wave(spec, wave_dir))

    handoff = captured['handoff']
    assert handoff is not None
    pipe = handoff['pipeline']
    assert len(pipe) == 1
    expected_tid = f"{wave_dir.name}-batch1-plan-b2-1"
    assert pipe[0]['task_id'] == expected_tid
    assert pipe[0]['wave_contract_sha256'] == wave_sha
    assert pipe[0]['scheduler_contract_sha256'] == sched_sha

    with Store(campaign_home) as st:
        rows = st._db.execute(
            "SELECT obs_id, kind, \"values\" FROM observations WHERE task_id=? AND kind='lab_dispatch'",
            (expected_tid,),
        ).fetchall()
    assert len(rows) == 1
    val = json.loads(rows[0][2])
    assert val['wave_task_id'] == 'wave-task-xyz'
    assert val['wave_id'] == wave_dir.name
    assert val['scheduler_task_id'] == expected_tid
    assert val['attempt_id'] == 'att-b2-1'
    assert val['package_id'] == 'pkg-123'
    assert val['request_id'] == 'req-456'
    assert val['evidence_id'] == 'req-456:report'
    assert val['wave_contract_sha256'] == wave_sha
    assert val['scheduler_contract_sha256'] == sched_sha
    assert val['contract_sha256'] == sched_sha
    assert val['manager_report_sha256'] == 'b' * 64
    assert val['report_sha256'] == 'c' * 64
    assert val['scheduler_task_ids'] == [expected_tid]
    assert val['scheduler_task_links'][0]['wave_contract_sha256'] == wave_sha
    assert val['scheduler_task_links'][0]['scheduler_contract_sha256'] == sched_sha
    assert str(wave_dir) not in json.dumps(val)
    assert str(tmp_path) not in json.dumps(val)


def test_h8_managed_execute_wave_uses_private_readonly_attempt_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import os
    import stat
    from jiuwenswarm.factory.store import Store

    if __import__('os').name == 'nt':
        monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _path: None))

    spec, wave_dir, campaign_home, _wave_sha, _sched_sha, shared_att, att_bytes, captured, _meas_err = (
        _setup_managed_execute_wave(
            tmp_path, monkeypatch, with_attachment=True, tamper_shared_after_resolve=True,
        )
    )
    with pytest.raises(ValueError, match='no winner'):
        asyncio.run(gui_wave_executor.execute_wave(spec, wave_dir))

    docs = captured['compile_docs']
    att_doc = next(d for d in docs if d['id'] == 'design-spec')
    snap_path = Path(att_doc['path'])
    assert snap_path != shared_att
    assert snap_path.is_relative_to(wave_dir)
    assert snap_path.read_bytes() == att_bytes
    st_snap = snap_path.stat()
    assert st_snap.st_nlink == 1
    assert not (st_snap.st_mode & 0o222)
    assert stat.S_IMODE(st_snap.st_mode) & 0o444 == 0o444

    expected_tid = f"{wave_dir.name}-batch1-plan-b2-1"
    with Store(campaign_home) as st:
        stored_bytes = st.artifact_bytes(expected_tid, 'attachment:design-spec')
    assert stored_bytes == att_bytes

    # Negative control: pre-existing hardlink at the private snapshot destination must fail closed.
    tamper_dir = tmp_path / 'bad-snap'
    tamper_dir.mkdir()
    src_file = tmp_path / 'src.md'
    src_file.write_bytes(att_bytes)
    import hashlib
    entry = {
        'id': 'design-spec',
        'role': 'benchmark_spec',
        'format': 'md',
        'sha256': hashlib.sha256(att_bytes).hexdigest(),
        'size_bytes': len(att_bytes),
    }
    os.link(src_file, tamper_dir / 'design-spec.md')
    with pytest.raises(ValueError, match='hardlink|private|link|immutable'):
        gui_wave_executor._materialize_private_attempt_snapshots(
            [{'entry': entry, 'path': src_file, 'bytes': att_bytes, 'media_type': 'text/markdown'}],
            tamper_dir,
        )

