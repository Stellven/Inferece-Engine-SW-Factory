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
    client = TestClient(app)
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
    local_client = TestClient(app)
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
    client = TestClient(app)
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
    client = TestClient(app, client=('100.95.174.99', 54321))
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
    client = TestClient(app)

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
    client = TestClient(app)

    r = client.post(
        '/api/factory/cockpit/model-providers/gemini/complete',
        json={'code': 'fake-code-1234', 'login_attempt_id': 'att-42'},
    )
    assert r.status_code == 200, r.text
    assert pool.calls == [('complete_login', 'gemini', 'att-42')]
