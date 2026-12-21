"""Negative-control tests for P0-1 Cockpit Tailnet / HTTP operator auth hardening."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.factory import cockpit_tailnet_server
from deploy.factory.cockpit_tailnet_server import create_cockpit_app
from jiuwenswarm.gateway.channel_manager.web.factory_cockpit_http import (
    FactoryCockpitService,
    attach_cockpit_routes,
)
from jiuwenswarm.gateway.channel_manager.web.factory_planner_http import is_loopback_host


class _StubModelPool:
    """In-memory stub tracking whether mutating routes were ever reached."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    async def snapshot(self) -> dict[str, Any]:
        return {'schema': 'factory.model-pool/1', 'providers': {}, 'summary': {'ready_count': 0}}

    async def login(self, provider: str) -> dict[str, Any]:
        self.calls.append(('login', provider))
        return {'ok': True, 'provider': provider, 'login_attempt_id': 'att-1'}

    async def complete_login(self, provider: str, code: str, *, login_attempt_id: str | None = None) -> dict[str, Any]:
        self.calls.append(('complete_login', provider, login_attempt_id))
        return {'ok': True, 'provider': provider, 'login_attempt_id': login_attempt_id}

    async def cancel_login(self, provider: str, *, login_attempt_id: str | None = None) -> dict[str, Any]:
        self.calls.append(('cancel_login', provider, login_attempt_id))
        return {'ok': True, 'provider': provider}

    async def logout(self, provider: str) -> dict[str, Any]:
        self.calls.append(('logout', provider))
        return {'ok': True, 'provider': provider}

    async def set_api_key(self, provider: str, api_key: str) -> dict[str, Any]:
        self.calls.append(('set_api_key', provider))
        return {'ok': True, 'provider': provider}

    async def test_provider(self, provider: str, *, model: str | None = None) -> dict[str, Any]:
        self.calls.append(('test_provider', provider, model))
        return {'ok': True, 'provider': provider, 'model': model}

    def save_routing(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(('save_routing', dict(payload)))
        return {'ok': True, 'routing': dict(payload)}


_MUTATING_PROVIDER_ROUTES: list[tuple[str, dict[str, Any]]] = [
    ('/api/factory/cockpit/model-providers/gemini/api-key', {'api_key': 'fake-test-value-not-real'}),
    ('/api/factory/cockpit/model-providers/gemini/login', {}),
    ('/api/factory/cockpit/model-providers/gemini/complete', {'code': 'fake-code-1234', 'login_attempt_id': 'att-1'}),
    ('/api/factory/cockpit/model-providers/gemini/cancel', {'login_attempt_id': 'att-1'}),
    ('/api/factory/cockpit/model-providers/gemini/logout', {}),
    ('/api/factory/cockpit/model-providers/gemini/test', {'model': 'gemini-2.5-pro'}),
    ('/api/factory/cockpit/model-providers/routing', {'default_provider': 'gemini'}),
]


@pytest.mark.parametrize('host', ['100.95.174.50', '0.0.0.0', '::', 'bluezone.tailnet.ts.net', ''])
def test_non_loopback_allow_writes_without_operator_auth_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    with pytest.raises(ValueError, match='non-loopback'):
        create_cockpit_app(
            host=host,
            dist_dir=tmp_path,
            lab_url='',
            rsi_url='',
            read_only=False,
        )


def test_non_loopback_allow_writes_with_whitespace_token_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', '   ')
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    with pytest.raises(ValueError, match='non-loopback'):
        create_cockpit_app(
            host='100.95.174.50',
            dist_dir=tmp_path,
            lab_url='',
            rsi_url='',
            read_only=False,
        )


def test_cli_main_exits_closed_on_non_loopback_allow_writes_without_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'cockpit_tailnet_server.py',
            '--host', '100.95.174.50',
            '--port', '19210',
            '--allow-writes',
            '--dist', str(tmp_path),
            '--lab-url', '',
            '--rsi-url', '',
        ],
    )
    with pytest.raises(SystemExit, match='non-loopback'):
        cockpit_tailnet_server.main()


@pytest.mark.parametrize('auth_mode', ['token_env', 'token_file', 'session_operator', 'release_gate'])
def test_non_loopback_allow_writes_succeeds_when_operator_auth_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    auth_mode: str,
) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    monkeypatch.delenv('FACTORY_CONTINUOUS_RUN_ROOT', raising=False)
    kwargs: dict[str, Any] = {
        'host': '100.95.174.50',
        'dist_dir': tmp_path,
        'lab_url': '',
        'rsi_url': '',
        'read_only': False,
    }
    if auth_mode == 'token_env':
        monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', 'fixture-operator-secret')
    elif auth_mode == 'token_file':
        tok_file = tmp_path / 'op.token'
        tok_file.write_text('fixture-operator-file-secret\n', encoding='utf-8')
        monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN_FILE', str(tok_file))
    elif auth_mode == 'session_operator':
        kwargs['session_operator'] = True
    elif auth_mode == 'release_gate':
        monkeypatch.setenv('FACTORY_CONTINUOUS_RUN_ROOT', str(tmp_path / 'runs'))
        monkeypatch.setenv('COCKPIT_RELEASE_TOKEN', 'fixture-release-secret')
        kwargs['release_gate'] = True
    app = create_cockpit_app(**kwargs)
    assert app.state.cockpit_non_loopback is True
    assert app.state.cockpit_auth_required is True


@pytest.mark.parametrize('host', ['127.0.0.1', '::1', '[::1]', 'localhost'])
def test_loopback_allow_writes_continues_working(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    app = create_cockpit_app(host=host, dist_dir=tmp_path, lab_url='', rsi_url='', read_only=False)
    assert app.state.cockpit_non_loopback is False
    assert app.state.cockpit_auth_required is False
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))
    r = client.get('/healthz')
    assert r.status_code == 200
    assert r.json()['read_only'] is False


def test_non_loopback_read_only_continues_working_and_blocks_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    monkeypatch.setenv('FACTORY_MODEL_POOL_ROOT', str(tmp_path / 'pool'))
    app = create_cockpit_app(host='100.95.174.50', dist_dir=tmp_path, lab_url='', rsi_url='', read_only=True)
    client = TestClient(app, base_url='http://100.95.174.50:19210')
    assert client.get('/healthz').status_code == 200
    assert client.get('/api/factory/cockpit/model-providers').status_code == 200
    for path, body in _MUTATING_PROVIDER_ROUTES:
        r = client.post(path, json=body, headers={'Origin': 'http://100.95.174.50:19210'})
        assert r.status_code == 403, (path, r.status_code, r.text)


def test_spoofed_tailnet_origin_without_auth_rejected_on_tailnet_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', 'fixture-operator-secret')
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    app = create_cockpit_app(host='100.95.174.50', dist_dir=tmp_path, lab_url='', rsi_url='', read_only=False)
    client = TestClient(app, base_url='http://100.95.174.50:19210')
    headers = {'Origin': 'http://100.95.174.50:19210'}
    for path, body in _MUTATING_PROVIDER_ROUTES:
        r = client.post(path, json=body, headers=headers)
        assert r.status_code in {401, 403}, (path, r.status_code, r.text)


def test_spoofed_tailnet_origin_without_auth_rejected_on_direct_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    pool = _StubModelPool()
    app = FastAPI()
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=pool))

    # Matching spoofed Host + Origin (classic Origin-only bypass)
    spoof_client = TestClient(app, base_url='http://100.95.174.50:19210')
    for path, body in _MUTATING_PROVIDER_ROUTES:
        r = spoof_client.post(path, json=body, headers={'Origin': 'http://100.95.174.50:19210'})
        assert r.status_code in {401, 403}, (path, r.status_code, r.text)

    # Spoofed Origin alone against loopback Host
    local_client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))
    for path, body in _MUTATING_PROVIDER_ROUTES:
        r = local_client.post(path, json=body, headers={'Origin': 'http://100.95.174.50:19210'})
        assert r.status_code in {401, 403}, (path, r.status_code, r.text)

    # Spoofed X-Forwarded-Host against loopback Host
    for path, body in _MUTATING_PROVIDER_ROUTES:
        r = local_client.post(path, json=body, headers={'X-Forwarded-Host': '100.95.174.50:19210'})
        assert r.status_code in {401, 403}, (path, r.status_code, r.text)

    assert pool.calls == []


def test_direct_routes_reject_unauthenticated_when_operator_token_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', 'fixture-operator-secret')
    pool = _StubModelPool()
    app = FastAPI()
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=pool))
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))
    for path, body in _MUTATING_PROVIDER_ROUTES:
        r = client.post(path, json=body)
        assert r.status_code in {401, 403}, (path, r.status_code, r.text)
    assert pool.calls == []


def test_direct_routes_reject_non_loopback_peer_even_with_loopback_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    pool = _StubModelPool()
    app = FastAPI()
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=pool))
    client = TestClient(app, base_url='http://127.0.0.1', client=('100.95.174.99', 54321))
    for path, body in _MUTATING_PROVIDER_ROUTES:
        r = client.post(path, json=body)
        assert r.status_code in {401, 403}, (path, r.status_code, r.text)
    assert pool.calls == []


def test_authenticated_operator_allowed_and_bad_origin_still_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', 'fixture-operator-secret')
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    app = create_cockpit_app(host='100.95.174.50', dist_dir=tmp_path, lab_url='', rsi_url='', read_only=False)
    pool = _StubModelPool()
    app.state.factory_cockpit_service._model_pool = pool
    client = TestClient(app, base_url='http://100.95.174.50:19210')
    client.auth = ('operator', 'fixture-operator-secret')

    for path, body in _MUTATING_PROVIDER_ROUTES:
        ok = client.post(path, json=body, headers={'Origin': 'http://100.95.174.50:19210'})
        assert ok.status_code == 200, (path, ok.status_code, ok.text)
        bad = client.post(path, json=body, headers={'Origin': 'https://evil.example'})
        assert bad.status_code == 403, (path, bad.status_code, bad.text)

    assert len(pool.calls) == len(_MUTATING_PROVIDER_ROUTES)


@pytest.mark.parametrize(
    'payload',
    [
        {'code': 'fake-code-1234'},
        {'code': 'fake-code-1234', 'login_attempt_id': ''},
        {'code': 'fake-code-1234', 'login_attempt_id': '   '},
        {'code': 'fake-code-1234', 'login_attempt_id': None},
        {'code': 'fake-code-1234', 'login_attempt_id': 123},
        {},
    ],
)
def test_complete_requires_non_empty_login_attempt_id(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    pool = _StubModelPool()
    app = FastAPI()
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=pool))
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))

    r = client.post('/api/factory/cockpit/model-providers/gemini/complete', json=payload)
    assert r.status_code == 400, r.text
    assert 'login_attempt_id' in r.json()['detail']
    assert pool.calls == []


def test_complete_with_valid_login_attempt_id_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    pool = _StubModelPool()
    app = FastAPI()
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=pool))
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))

    r = client.post(
        '/api/factory/cockpit/model-providers/gemini/complete',
        json={'code': 'fake-code-1234', 'login_attempt_id': 'att-42'},
    )
    assert r.status_code == 200, r.text
    assert pool.calls == [('complete_login', 'gemini', 'att-42')]


# ----------------------------------------------------------------------
# Long-tail HTTP / CSRF / URL / error-redaction negative-control tests
# ----------------------------------------------------------------------


_NON_PROVIDER_COCKPIT_POST_ROUTES: list[tuple[str, dict[str, Any]]] = [
    ('/api/factory/cockpit/lab/requests/labreq-1/export-custody', {}),
    ('/api/factory/cockpit/rsi/orchestration', {'action': 'status'}),
    ('/api/factory/cockpit/slots/rsi.a2_a4_factory_writeback/invoke', {}),
    ('/api/factory/cockpit/continuous-runs', {}),
    ('/api/factory/cockpit/continuous-runs/camp-1/stop-after-current', {}),
    ('/api/factory/cockpit/cc-factory/ingest', {'repo': 'example'}),
    ('/api/factory/cockpit/models/register', {'model_id': 'test-model'}),
    ('/api/factory/cockpit/remote-lab/test', {'lab_url': 'http://127.0.0.1:19220'}),
    ('/api/factory/cockpit/remote-lab/config', {'lab_url': 'http://127.0.0.1:19220'}),
]

_ALL_COCKPIT_MUTATING_ROUTES = _NON_PROVIDER_COCKPIT_POST_ROUTES + _MUTATING_PROVIDER_ROUTES


def test_all_cockpit_mutating_routes_reject_spoofed_origin_and_cross_site(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    pool = _StubModelPool()
    app = FastAPI()
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=pool))

    spoof_client = TestClient(app, base_url='http://100.95.174.50:19210')
    for path, body in _ALL_COCKPIT_MUTATING_ROUTES:
        r = spoof_client.post(path, json=body, headers={'Origin': 'http://100.95.174.50:19210'})
        assert r.status_code == 403, (path, r.status_code, r.text)

    local_client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))
    for path, body in _ALL_COCKPIT_MUTATING_ROUTES:
        r = local_client.post(path, json=body, headers={'Sec-Fetch-Site': 'cross-site'})
        assert r.status_code == 403, (path, r.status_code, r.text)
    assert pool.calls == []


def test_all_planner_mutating_routes_require_operator_auth_when_non_loopback_or_cross_site(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jiuwenswarm.gateway.channel_manager.web import factory_planner_http as fph
    from jiuwenswarm.gateway.channel_manager.web import production_studio

    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    monkeypatch.setattr(production_studio, 'attach', lambda app: None)
    app = FastAPI()
    svc = fph.FactoryPlannerService(root=tmp_path / 'planner', intent_root=tmp_path / 'intent')
    fph.attach_planner_routes(app, service=svc)

    routes = [
        ('/api/factory/planner/codex/login', {}),
        ('/api/factory/planner/codex/cancel', {'login_attempt_id': 'att-1'}),
        ('/api/factory/planner/codex/logout', {}),
        ('/api/factory/planner/ablation/run', {}),
        ('/api/factory/planner/runs', {}),
        ('/api/factory/planner/runs/plan-1/resume', {}),
    ]

    spoof_client = TestClient(app, base_url='http://100.95.174.50:19210')
    for path, body in routes:
        r = spoof_client.post(path, json=body, headers={'Origin': 'http://100.95.174.50:19210'})
        assert r.status_code == 403, (path, r.status_code, r.text)

    net_client = TestClient(app, base_url='http://127.0.0.1', client=('100.95.174.99', 43210))
    for path, body in routes:
        r = net_client.post(path, json=body, headers={'X-Forwarded-For': '127.0.0.1'})
        assert r.status_code == 403, (path, r.status_code, r.text)

    local_client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))
    for path, body in routes:
        r = local_client.post(path, json=body, headers={'Sec-Fetch-Site': 'cross-site'})
        assert r.status_code == 403, (path, r.status_code, r.text)
        r_fwd = local_client.post(path, json=body, headers={'Forwarded': 'for=127.0.0.1;host=100.95.174.50:19210'})
        assert r_fwd.status_code == 403, (path, r_fwd.status_code, r_fwd.text)


@pytest.mark.parametrize(
    'headers, client_host',
    [
        ({'Origin': 'null'}, '127.0.0.1'),
        ({'Origin': 'http://user:pass@127.0.0.1:5175', 'Host': '127.0.0.1:5175'}, '127.0.0.1'),
        ({'Origin': 'http://127.0.0.1:5175/evil', 'Host': '127.0.0.1:5175'}, '127.0.0.1'),
        ({'Sec-Fetch-Site': 'cross-site', 'Origin': 'http://127.0.0.1:5175', 'Host': '127.0.0.1:5175'}, '127.0.0.1'),
        ({'Host': 'localhost.:19210'}, '127.0.0.1'),
        ({'Host': '127.0.0.1:19210, 100.95.174.50:19210'}, '127.0.0.1'),
        ({'Forwarded': 'for=127.0.0.1;host=100.95.174.50:19210', 'Host': '127.0.0.1:19210'}, '127.0.0.1'),
        ({'X-Forwarded-For': '127.0.0.1', 'Host': '127.0.0.1:19210'}, '100.95.174.99'),
    ],
)
def test_header_spoofing_variants_rejected_by_require_operator_auth(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    client_host: str,
) -> None:
    from types import SimpleNamespace
    from fastapi import HTTPException
    from starlette.datastructures import Headers
    from jiuwenswarm.gateway.channel_manager.web.factory_planner_http import require_operator_auth

    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    host_val = headers.get('Host', '127.0.0.1:19210').split(',')[0].strip()
    hostname = host_val.split(':')[0]
    req = SimpleNamespace(
        headers=Headers(headers),
        client=SimpleNamespace(host=client_host),
        state=SimpleNamespace(),
        app=SimpleNamespace(state=SimpleNamespace()),
        url=SimpleNamespace(hostname=hostname),
    )
    with pytest.raises(HTTPException) as exc:
        require_operator_auth(req)
    assert exc.value.status_code == 403


def test_loopback_bind_host_rejects_trailing_dot_and_numeric_obfuscation() -> None:
    fn = is_loopback_host
    assert cockpit_tailnet_server.is_loopback_host is is_loopback_host
    assert fn('127.0.0.1') is True
    assert fn('::1') is True
    assert fn('[::1]') is True
    assert fn('localhost') is True
    assert fn('::ffff:127.0.0.1') is True
    for bad in ('testclient', 'testserver', 'localhost.', '127.0.0.1.', '0x7f000001', '2130706433', '0.0.0.0', '::', '100.95.174.50', ''):
        assert fn(bad) is False, bad


@pytest.mark.parametrize(
    'headers, client_addr',
    [
        ({'Host': 'testserver'}, ('127.0.0.1', 50000)),
        ({'Host': 'testclient'}, ('127.0.0.1', 50000)),
        ({'Origin': 'http://testserver'}, ('127.0.0.1', 50000)),
        ({'X-Forwarded-Host': 'testserver'}, ('127.0.0.1', 50000)),
        ({'Forwarded': 'host=testclient'}, ('127.0.0.1', 50000)),
        ({}, ('testclient', 50000)),
    ],
)
def test_synthetic_test_hostnames_rejected_on_unauthenticated_mutations(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    client_addr: tuple[str, int],
) -> None:
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    pool = _StubModelPool()
    app = FastAPI()
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=pool))

    real_loopback = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))
    assert real_loopback.post('/api/factory/cockpit/model-providers/gemini/login', json={}).status_code == 200
    pool.calls.clear()

    client = TestClient(app, base_url='http://127.0.0.1', client=client_addr)
    for path, body in _MUTATING_PROVIDER_ROUTES:
        r = client.post(path, json=body, headers=headers)
        assert r.status_code == 403, (headers, client_addr, path, r.status_code, r.text)
    assert pool.calls == []


def test_safe_codex_auth_url_strict_validation() -> None:
    from jiuwenswarm.gateway.channel_manager.web.factory_planner_http import _safe_codex_auth_url

    good = 'https://auth.openai.com/oauth/authorize?response_type=code&state=abc123'
    assert _safe_codex_auth_url(good) == good
    assert _safe_codex_auth_url('https://auth.chatgpt.com:443/oauth/authorize?state=ok') is not None
    bad_urls = [
        'http://auth.openai.com/oauth/authorize',
        'https://user:pass@auth.openai.com/oauth/authorize',
        'https://auth.openai.com:8443/oauth/authorize',
        'https://auth.openai.com/oauth/authorize?x=1\r\nInjected: 1',
        'https://auth.openai.com/oauth/authorize?x=1 2',
        'https://auth.openai.com./oauth/authorize',
        'https://evil.example/oauth/authorize',
        'https://auth.openai.com/oauth/authorize?p=' + ('a' * 2048),
        '',
        None,
    ]
    for bad in bad_urls:
        assert _safe_codex_auth_url(bad) is None, bad


def test_model_provider_errors_are_sanitized_and_bad_inputs_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jiuwenswarm.server.runtime.gemini_subscription.transport import GeminiCliError

    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    fake_secret = 'sk-proj-1234567890abcdef1234567890abcdef'
    fake_path = '/home/tcpuser01/.config/factory-cockpit/secret.token'

    class _ErrorPool(_StubModelPool):
        async def login(self, provider: str):
            raise GeminiCliError(f'failed with {fake_secret} at {fake_path}')

        async def test_provider(self, provider: str, *, model: str | None = None):
            raise GeminiCliError(f'probe failed {fake_secret} at {fake_path}')

        async def set_api_key(self, provider: str, api_key: str):
            raise ValueError(f'rejected {api_key} at {fake_path}')

    app = FastAPI()
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=_ErrorPool()))
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))

    r_login = client.post('/api/factory/cockpit/model-providers/gemini/login')
    assert r_login.status_code == 422
    assert fake_secret not in r_login.text and fake_path not in r_login.text

    r_test = client.post('/api/factory/cockpit/model-providers/gemini/test', json={'model': 'gemini-3.5-flash'})
    assert r_test.status_code == 422
    assert fake_secret not in r_test.text and fake_path not in r_test.text

    r_key_err = client.post('/api/factory/cockpit/model-providers/gemini/api-key', json={'api_key': fake_secret})
    assert r_key_err.status_code == 400
    assert fake_secret not in r_key_err.text and fake_path not in r_key_err.text

    # Input validation on control chars, non-strings, and oversized values
    assert client.post('/api/factory/cockpit/model-providers/gemini/api-key', json={'api_key': 'bad\r\nkey'}).status_code == 400
    assert client.post('/api/factory/cockpit/model-providers/gemini/api-key', json={'api_key': 12345}).status_code == 400
    assert client.post('/api/factory/cockpit/model-providers/gemini/api-key', json={'api_key': 'k' * 2049}).status_code == 400
    assert client.post('/api/factory/cockpit/model-providers/gemini/complete', json={'code': 'abc\ndef', 'login_attempt_id': 'att-1'}).status_code == 400
    assert client.post('/api/factory/cockpit/model-providers/gemini/complete', json={'code': 12345, 'login_attempt_id': 'att-1'}).status_code == 400
    assert client.post('/api/factory/cockpit/model-providers/gemini/cancel', json={'login_attempt_id': 123}).status_code == 400

    # Body size limits (413)
    assert client.post('/api/factory/cockpit/model-providers/gemini/api-key', content=b'{"api_key":"' + b'a' * 5000 + b'"}', headers={'content-type': 'application/json'}).status_code == 413
    assert client.post('/api/factory/cockpit/model-providers/gemini/complete', content=b'{"code":"' + b'a' * 5000 + b'","login_attempt_id":"x"}', headers={'content-type': 'application/json'}).status_code == 413
    assert client.post('/api/factory/cockpit/model-providers/routing', content=b'{"x":"' + b'a' * 9000 + b'"}', headers={'content-type': 'application/json'}).status_code == 413


def test_no_wildcard_cors_headers_on_cockpit_responses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', 'fixture-operator-secret')
    monkeypatch.setenv('FACTORY_MODEL_POOL_ROOT', str(tmp_path / 'pool'))
    app = create_cockpit_app(host='100.95.174.50', dist_dir=tmp_path, lab_url='', rsi_url='', read_only=False)
    client = TestClient(app, base_url='http://100.95.174.50:19210')
    for resp in (
        client.get('/healthz', headers={'Origin': 'https://evil.example'}),
        client.get('/api/factory/cockpit/model-providers', auth=('operator', 'fixture-operator-secret'), headers={'Origin': 'https://evil.example'}),
        client.post('/api/factory/cockpit/model-providers/gemini/api-key', json={'api_key': 'x'}, headers={'Origin': 'https://evil.example'}),
    ):
        assert 'access-control-allow-origin' not in {k.lower() for k in resp.headers}


def test_authenticated_operator_with_cross_site_fetch_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', 'fixture-operator-secret')
    app = create_cockpit_app(host='100.95.174.50', dist_dir=tmp_path, lab_url='', rsi_url='', read_only=False)
    app.state.factory_cockpit_service._model_pool = _StubModelPool()
    client = TestClient(app, base_url='http://100.95.174.50:19210')
    client.auth = ('operator', 'fixture-operator-secret')
    r = client.post(
        '/api/factory/cockpit/model-providers/gemini/login',
        headers={'Origin': 'http://100.95.174.50:19210', 'Sec-Fetch-Site': 'cross-site'},
    )
    assert r.status_code == 403


def test_release_gate_auth_propagates_only_after_scope_and_ownership_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release-mode POSTs pass require_operator_auth iff token, route, and campaign ownership pass."""
    import json
    from jiuwenswarm.factory.release_gate import http as release_http
    from jiuwenswarm.factory.release_gate.contract import CAP, MODEL, RUNS, TARGET, campaign_id, prompt

    sha = 'a' * 40
    other_sha = 'b' * 40
    owned_cid = campaign_id(sha)
    other_cid = campaign_id(other_sha)
    token = 'release-gate-test-token-123'
    stub_dep = {'executor_sha': sha, 'dist_sha256': '0' * 64}

    monkeypatch.setenv('FACTORY_CONTINUOUS_RUN_ROOT', str(tmp_path / 'release-runs'))
    monkeypatch.setenv('COCKPIT_RELEASE_TOKEN', token)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    monkeypatch.setattr(release_http, 'deployment', lambda _dist: dict(stub_dep))
    monkeypatch.setattr(release_http, 'admission', lambda _sha, _dist: {'m2_sha': _sha, **stub_dep, **release_http.workload()})

    app = create_cockpit_app(
        host='100.95.174.50',
        dist_dir=tmp_path,
        lab_url='',
        rsi_url='',
        read_only=False,
        release_gate=True,
    )
    assert app.state.cockpit_auth_required is True
    svc = app.state.factory_cockpit_service
    launched: list[dict[str, Any]] = []
    stopped: list[str] = []

    def _stub_start(payload: dict[str, Any], release_gate=None) -> dict[str, Any]:
        assert isinstance(release_gate, dict) and release_gate.get('m2_sha') == sha
        launched.append(dict(payload))
        return {'campaign_id': owned_cid, 'status': 'running'}

    def _stub_stop(cid: str) -> dict[str, Any]:
        stopped.append(cid)
        return {'campaign_id': cid, 'status': 'stopping_after_current'}

    monkeypatch.setattr(svc, 'start_continuous_run', _stub_start)
    monkeypatch.setattr(svc, 'stop_continuous_run_after_current', _stub_stop)

    # Write owned active campaign record into the release store so stop-after-current ownership passes.
    store = svc.continuous_controller.release_campaigns
    store.path(sha).parent.mkdir(parents=True, exist_ok=True)
    store.path(sha).write_text(
        json.dumps({'campaign_id': owned_cid, 'status': 'running'}),
        encoding='utf-8',
    )

    client = TestClient(app, base_url='http://100.95.174.50:19444')
    same_origin = {'Origin': 'http://100.95.174.50:19444'}
    valid_headers = {
        **same_origin,
        'X-Bluezone-Release-Token': token,
        'X-Bluezone-Release-Sha': sha,
    }
    valid_release_payload = {
        'prompt': prompt(),
        'target_profile': TARGET,
        'iterations_k': 1,
        'deliveries_per_run': CAP,
        'dimension_shape': '4x1x4',
        'weight_quant': MODEL['quant'],
        'kv_cache': MODEL['kv']['k'],
        'carry_over_best': False,
    }

    # 1) Invalid release token -> 401
    r_bad_tok = client.post(
        RUNS,
        json=valid_release_payload,
        headers={**same_origin, 'X-Bluezone-Release-Token': 'wrong-token', 'X-Bluezone-Release-Sha': sha},
    )
    assert r_bad_tok.status_code == 401

    # 2) Valid release token + allowed campaign launch -> 200 (not 403 from require_operator_auth)
    r_launch = client.post(RUNS, json=valid_release_payload, headers=valid_headers)
    assert r_launch.status_code == 200, r_launch.text
    assert r_launch.json()['campaign_id'] == owned_cid
    assert len(launched) == 1

    # 3) Valid release token + owned active campaign stop -> 200 (while campaign holds its lease)
    with store.claim():
        r_stop = client.post(f'{RUNS}/{owned_cid}/stop-after-current', headers=valid_headers)
        assert r_stop.status_code == 200, r_stop.text
        assert stopped == [owned_cid]

        # 4) Valid release token + wrong campaign ID (route mismatch) -> 403
        r_wrong_cid = client.post(f'{RUNS}/{other_cid}/stop-after-current', headers=valid_headers)
        assert r_wrong_cid.status_code == 403
        assert r_wrong_cid.json()['reason'] == 'release_route_forbidden'

        # 5) Valid release token + unowned campaign record for other_sha -> 403
        r_unowned = client.post(
            f'{RUNS}/{other_cid}/stop-after-current',
            headers={**same_origin, 'X-Bluezone-Release-Token': token, 'X-Bluezone-Release-Sha': other_sha},
        )
        assert r_unowned.status_code == 403
        assert r_unowned.json()['reason'] == 'release_campaign_not_owned'

        # 6) Valid release token + unrelated mutation -> 403
        for path in ('/api/factory/cockpit/model-providers/routing', '/api/factory/cockpit/models/register'):
            r_unrelated = client.post(path, json={}, headers=valid_headers)
            assert r_unrelated.status_code == 403, f'{path} -> {r_unrelated.status_code}'
            assert r_unrelated.json()['reason'] == 'release_route_forbidden'


def test_complete_and_cancel_validate_login_attempt_id_bounds_and_control_chars() -> None:
    app = FastAPI()
    attach_cockpit_routes(app, service=FactoryCockpitService(model_pool=_StubModelPool()))
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))

    # Reject oversized or control-char login_attempt_id on both complete and cancel
    for bad_id in ('a' * 129, 'att\r\n1', 'att\x001', 123):
        r_comp = client.post(
            '/api/factory/cockpit/model-providers/gemini/complete',
            json={'code': 'valid-code-1234', 'login_attempt_id': bad_id},
        )
        assert r_comp.status_code == 400, f'complete bad_id={bad_id!r} -> {r_comp.status_code}'
        r_canc = client.post(
            '/api/factory/cockpit/model-providers/gemini/cancel',
            json={'login_attempt_id': bad_id},
        )
        assert r_canc.status_code == 400, f'cancel bad_id={bad_id!r} -> {r_canc.status_code}'

    # Optional cancellation semantics preserved when login_attempt_id is omitted
    r_cancel_opt = client.post('/api/factory/cockpit/model-providers/gemini/cancel', json={})
    assert r_cancel_opt.status_code == 200

