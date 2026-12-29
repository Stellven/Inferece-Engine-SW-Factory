"""Offline native Actor routing, including real Jiuwen/OpenAI calls over loopback."""
import asyncio
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from jiuwenswarm.factory import (
    agent_runtime, ai_planner, cc_factory, fresh_bluezone, gui_wave_executor, node_check, scheduler_agent,
)
from jiuwenswarm.factory.cockpit_adapters import ContinuousRunController
from jiuwenswarm.factory.controller import Controller


ACTOR_URL = 'FACTORY_ACTOR_OPENAI_BASE_URL'
ACTOR_KEY = 'FACTORY_ACTOR_API_KEY_FILE'
ENDPOINTS = {'AGENT': '127.0.0.2', 'ACTOR': '127.0.0.3', 'REVIEW': '127.0.0.4'}


@pytest.fixture
def routes(tmp_path, monkeypatch):
    monkeypatch.delenv('FACTORY_REVIEW_CMD', raising=False)
    monkeypatch.delenv('FACTORY_ACTOR_API_KEY', raising=False)
    monkeypatch.setenv('NO_PROXY', '*')
    monkeypatch.setenv('no_proxy', '*')
    for role, host in ENDPOINTS.items():
        key = tmp_path / f'{role}.key'
        key.write_text(f'fixture-{role}\n')
        monkeypatch.setenv(f'FACTORY_{role}_OPENAI_BASE_URL', f'http://{host}:5175/v1')
        monkeypatch.setenv(f'FACTORY_{role}_API_KEY_FILE', str(key))
    for role in ('SCHEDULER', 'PLANNER', 'ACTOR', 'REVIEW', 'CC_FACTORY'):
        monkeypatch.setenv(f'FACTORY_{role}_MODEL', f'pinned-{role}')
    return tmp_path / 'ACTOR.key'


@pytest.fixture
def calls(routes):
    received = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            role = self.server.role
            authorized = self.headers.get('Authorization') == f'Bearer fixture-{role}'
            received.append((role, self.path, request['model'], authorized))
            if authorized:
                message = dict(role='assistant', content='{"ok":true}')
                data = dict(id='offline', object='chat.completion', created=1, model=request['model'],
                            choices=[dict(index=0, finish_reason='stop', message=message)])
            else:
                data = {'error': {'message': 'Rejected fixture-wrong', 'type': 'authentication_error'}}
            body = json.dumps(data).encode()
            self.send_response(200 if authorized else 401)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ExitStack() as stack:
        for role, host in ENDPOINTS.items():
            server = stack.enter_context(ThreadingHTTPServer((host, 5175), Endpoint))
            server.role = role
            thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
        yield received


@pytest.mark.parametrize('mode', ['shared', 'private', 'sealed', 'wrong-key'])
def test_native_actor_uses_one_route_and_preserves_model(store, monkeypatch, routes, calls, mode):
    model = 'pinned-ACTOR'
    if mode == 'shared':
        monkeypatch.delenv(ACTOR_URL)
        monkeypatch.delenv(ACTOR_KEY)
    elif mode == 'sealed':
        model = gui_wave_executor.ACTOR_MODEL
        monkeypatch.setenv('FACTORY_ACTOR_MODEL', gui_wave_executor._worker_environment(release=True)['FACTORY_ACTOR_MODEL'])
    elif mode == 'wrong-key':
        routes.write_text('fixture-wrong')
    error = asyncio.run(Controller(store=store)._turn('t', 'Reply with JSON.', 1))
    expected = 'AGENT' if mode == 'shared' else 'ACTOR'
    assert calls == [(expected, '/v1/chat/completions', model, mode != 'wrong-key')]
    assert error == ('ACTOR_UNAVAILABLE' if mode == 'wrong-key' else None)
    session = (store.home / 'sessions' / 't.jsonl').read_text()
    assert 'fixture-' not in session and str(routes) not in session


def test_private_route_does_not_capture_other_model_callers(store, calls):
    assert asyncio.run(scheduler_agent.turn(store.home, 't', 'inspect')) == 'ok'
    asyncio.run(ai_planner._jiuwen_replan_invoke('Reply with JSON.', 'Offline planner'))
    node_check.default_reviewer()('Reply with JSON.')
    asyncio.run(cc_factory._jiuwen_turn('author', 'test-cc', {}, 30))
    assert calls == [(role, '/v1/chat/completions', f'pinned-{model}', True)
                     for role, model in [('AGENT', 'SCHEDULER'), ('AGENT', 'PLANNER'),
                                         ('REVIEW', 'REVIEW'), ('AGENT', 'CC_FACTORY')]]


@pytest.mark.parametrize('bad', [
    'no-url', 'no-file', 'inline-only', 'empty', 'unreadable', 'directory', 'invalid-encoding', 'multiline',
    'http', 'userinfo', 'query',
])
def test_invalid_private_pair_stops_before_model_dispatch(routes, monkeypatch, bad):
    if bad == 'no-url':
        monkeypatch.delenv(ACTOR_URL)
    elif bad in ('no-file', 'inline-only'):
        monkeypatch.delenv(ACTOR_KEY)
        monkeypatch.setenv('FACTORY_ACTOR_API_KEY', 'inline-is-not-a-file')
        if bad == 'inline-only':
            monkeypatch.delenv(ACTOR_URL)
    elif bad == 'empty':
        routes.write_text('  \n')
    elif bad == 'unreadable':
        routes.unlink()
    elif bad == 'directory':
        monkeypatch.setenv(ACTOR_KEY, str(routes.parent))
    elif bad == 'invalid-encoding':
        routes.write_bytes(b'\xff')
    elif bad == 'multiline':
        routes.write_text('secret\nsecond line')
    else:
        monkeypatch.setenv(ACTOR_URL, {'http': 'http://untrusted.invalid/v1',
                                      'userinfo': 'https://secret@untrusted.invalid/v1',
                                      'query': 'https://untrusted.invalid/v1?token=secret'}[bad])

    dispatch = AsyncMock()
    monkeypatch.setattr(agent_runtime, '_run', dispatch)

    async def turn():
        request = SimpleNamespace(params={}, session_id='offline')
        return [event async for event in agent_runtime.runtime_stream(request, None, role='actor')]

    events = asyncio.run(turn())
    dispatch.assert_not_called()
    event, = events
    assert event['event_type'] == 'chat.error' and event['code'] == 'TURN_FAILED'
    assert 'FACTORY_ACTOR_' in event['detail']
    assert 'secret' not in event['detail'] and str(routes) not in event['detail']


@pytest.mark.parametrize('frozen', [True, False])
def test_queued_launch_keeps_private_pair_when_pool_routes_other_roles(routes, monkeypatch, frozen):
    routing = {'FACTORY_AGENT_MODEL': 'pool/auto'}
    monkeypatch.setattr(gui_wave_executor, '_pool_routing_model_overrides', lambda: routing)
    bridge = 'http://127.0.0.1:5175/v1'
    monkeypatch.setattr(gui_wave_executor, '_discover_model_pool_bridge', lambda env: (bridge, 'pool.token'))
    snapshot = {'env': routing} if frozen else None
    env = gui_wave_executor._worker_environment(model_snapshot=snapshot)
    assert env['FACTORY_AGENT_OPENAI_BASE_URL'] == env['FACTORY_REVIEW_OPENAI_BASE_URL'] == bridge
    assert env['FACTORY_AGENT_API_KEY_FILE'] == 'pool.token'
    assert env[ACTOR_URL] == os.environ[ACTOR_URL] and env[ACTOR_KEY] == str(routes)
    monkeypatch.setenv(ACTOR_URL, 'http://untrusted.invalid/v1')
    with pytest.raises(ValueError, match=ACTOR_URL):
        gui_wave_executor._worker_environment(model_snapshot=snapshot)


def test_fresh_worker_rechecks_key_after_admission(routes, monkeypatch, tmp_path):
    monkeypatch.setattr(gui_wave_executor.tla_check, 'preflight', lambda env: None)
    monkeypatch.delenv('FACTORY_CONTINUOUS_RUN_EXECUTOR', raising=False)
    monkeypatch.delenv('FACTORY_CONTINUOUS_RUN_MOCK', raising=False)
    assert gui_wave_executor.WaveExecutor(tmp_path).command_for(gui_wave_executor.BLUEZONE)
    routes.unlink()
    with pytest.raises(ValueError, match=ACTOR_KEY):
        fresh_bluezone.preflight(tmp_path)


@pytest.mark.skipif(os.name == 'nt', reason='The managed executor requires POSIX leases')
@pytest.mark.parametrize('custom', [False, True])
def test_queued_launch_rechecks_private_key_before_spawning(routes, monkeypatch, tmp_path, custom):
    executor = gui_wave_executor.WaveExecutor(tmp_path / 'waves')
    monkeypatch.delenv('FACTORY_CONTINUOUS_RUN_MOCK', raising=False)
    monkeypatch.setenv('FACTORY_CONTINUOUS_RUN_EXECUTOR', sys.executable if custom else 'builtin')
    monkeypatch.setattr(gui_wave_executor.tla_check, 'preflight', lambda env: None)
    monkeypatch.setattr(gui_wave_executor.reviewer_preflight, 'preflight', lambda: None)
    command = executor.command_for(gui_wave_executor.BLUEZONE)
    routes.unlink()
    monkeypatch.setattr(gui_wave_executor.subprocess, 'Popen', lambda *a, **kw: pytest.fail('worker spawned'))
    with pytest.raises(ValueError, match=ACTOR_KEY):
        executor.run({'campaign_id': 'crun-0123456789ab'}, 1, {'iteration': 1}, command)
    assert not executor._processes


@pytest.mark.parametrize('fresh', [False, True])
def test_managed_start_rejects_invalid_actor_before_allocating_campaign(routes, monkeypatch, tmp_path, fresh):
    root = tmp_path / 'waves'
    controller = ContinuousRunController(wave_executor=gui_wave_executor.WaveExecutor(root))
    monkeypatch.delenv('FACTORY_CONTINUOUS_RUN_EXECUTOR', raising=False)
    monkeypatch.delenv('FACTORY_CONTINUOUS_RUN_MOCK', raising=False)
    monkeypatch.setattr(gui_wave_executor.tla_check, 'preflight', lambda env: None)
    monkeypatch.setattr(controller, '_launch_campaign_thread_locked', lambda *a, **kw: pytest.fail('dispatched'))
    routes.unlink()
    with pytest.raises(ValueError, match=ACTOR_KEY):
        controller.start_campaign({'prompt': 'Offline request'}, fresh=fresh)
    assert not controller.list_campaigns()['campaigns']
    assert not root.exists()
