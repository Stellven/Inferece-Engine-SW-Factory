"""Cockpit launch regressions for model selection and remote desktop submission."""
from __future__ import annotations

from base64 import b64encode
from contextlib import closing
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import shlex
import socket
from threading import Thread

from fastapi.testclient import TestClient
import pytest

from deploy.factory import cockpit_desktop, cockpit_tailnet_server, lab_agent_bootstrap
from jiuwenswarm.factory import intent_compiler, model_catalog


def _write_fake_gguf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Minimal GGUF v3 magic header so inspector accepts it cleanly
    path.write_bytes(b'GGUF\x03\x00\x00\x00' + b'\x00' * 16)


def test_ontology_pack_resolves_to_staged_local_gguf_and_excludes_350m(tmp_path: Path):
    models_dir = tmp_path / 'models'
    tiny_q4 = models_dir / 'granite-4.0-h-tiny' / 'granite-4.0-h-tiny-Q4_K_M.gguf'
    small_350m = models_dir / 'granite-4.0-h-350m-Q4_K_M.gguf'
    _write_fake_gguf(tiny_q4)
    _write_fake_gguf(small_350m)

    cat = model_catalog.build_model_catalog(
        registry_path=tmp_path / 'registry.json',
        search_dirs=[models_dir],
    )
    tiny_models = [m for m in cat['models'] if m['model_id'] == 'model/granite-4.0-h-tiny']
    assert len(tiny_models) == 1
    packs = tiny_models[0]['packs']
    # 350m must NOT be grouped under granite-4.0-h-tiny
    assert not any('350m' in str(p.get('pack_id', '')).lower() for p in packs)
    # Staged local GGUF pack must sort first
    assert packs[0]['staged_locally'] is True
    assert Path(packs[0]['local_path']).resolve() == tiny_q4.resolve()

    # Ontology pack_id ('granite-q4-k-m', local_path=None) must resolve via quant fallback to staged local GGUF
    resolved_path, meta = model_catalog.resolve_model_pack_path(
        model_id='model/granite-4.0-h-tiny',
        pack_id='granite-q4-k-m',
        target_profile='bluezone-sm89',
        registry_path=tmp_path / 'registry.json',
        search_dirs=[models_dir],
    )
    assert resolved_path.resolve() == tiny_q4.resolve()
    assert meta['quant'].upper() == 'Q4_K_M'


def test_resolve_target_spec_selects_quant_agnostic_bluezone_target():
    from jiuwenswarm.factory import gui_wave_executor as gwe

    ontology = intent_compiler.ontology_root()
    q4_spec = gwe.resolve_target_spec(
        'bluezone-sm89', ontology, model_id='model/granite-4.0-h-tiny', quant='Q4_K_M'
    )
    assert q4_spec.name == 'granite-4.0-h-tiny-on-bluezone-sm89.target.yaml'

    q2_spec = gwe.resolve_target_spec(
        'bluezone-sm89', ontology, model_id='model/granite-4.0-h-tiny', quant='Q2_K'
    )
    assert q2_spec.name == 'granite-4.0-h-tiny-on-bluezone-sm89.target.yaml'

    lfm_spec = gwe.resolve_target_spec(
        'bluezone-sm89', ontology, model_id='model/lfm2.5-24b-a2b', quant='Q4_K_M'
    )
    assert lfm_spec.name == 'lfm2.5-24b-a2b-on-bluezone-sm89.target.yaml'


# Follow the printed laptop command through a local desktop session to an HTTP Factory.
STUDIO = 'https://factory.example:19210/team'
RUNS = '/api/factory/cockpit/continuous-runs'
BOOTSTRAP = pytest.mark.skipif(os.name == 'nt', reason='Linux Lab installer')


@BOOTSTRAP
def test_remote_launch_command_preserves_mailbox_inspection(tmp_path, capsys):
    main = lab_agent_bootstrap.main
    state = tmp_path / 'agent'
    args = ['--state-dir', str(state)]
    init = ['--init', '--cpu-only', '--gpu-lock-dir', str(tmp_path / 'locks'), *args]
    assert main(init) == 0
    capsys.readouterr()
    assert main(['--print-connect-cmd', *args]) == 0
    assert capsys.readouterr().out == 'factory-cockpit --lab-url http://127.0.0.1:8790\n'
    before = (state / 'config.json').read_bytes()
    assert main(['--print-connect-cmd', '--studio-url', STUDIO + '/', *args]) == 0
    expected = f'factory-cockpit --thin-client --studio-url {STUDIO} --allow-writes'
    assert capsys.readouterr().out.strip() == expected
    assert (state / 'config.json').read_bytes() == before

    assert main([*init, '--studio-url', STUDIO]) == 0
    assert expected in capsys.readouterr().out.splitlines()
    assert main(['--print-connect-cmd', *args]) == 0
    assert capsys.readouterr().out.strip() == expected
    with pytest.raises(SystemExit):
        main(['--print-connect-cmd', '--show-token', *args])
    assert not capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(['--check', '--studio-url', STUDIO, *args])
    (state / 'config.json').write_text('[]')
    with pytest.raises(SystemExit):
        main(['--print-connect-cmd', '--studio-url', STUDIO, *args])
    assert 'Invalid Lab config' in capsys.readouterr().err


@BOOTSTRAP
@pytest.mark.parametrize('url', [
    'https://user:secret@host', 'https://host/?token=secret', 'https://host/#secret',
    'file:///tmp', 'https://host:65536', 'http://host:0', 'http://host/../team',
    'https://host;echo', 'http://host/a&b', 'http://host/$(id)', 'https://host/%PATH%',
    'http://host/\nother', '',
])
def test_unsafe_studio_url_rejected_before_install_or_reprint(tmp_path, capsys, url):
    state = tmp_path / 'state'
    with pytest.raises(SystemExit):
        lab_agent_bootstrap.main(['--init', '--state-dir', str(state), '--cpu-only', '--studio-url', url])
    assert not state.exists()
    assert 'secret' not in capsys.readouterr().err
    with pytest.raises(ValueError):
        lab_agent_bootstrap.connect_command({'studio_url': url, 'connect_host': 'lab', 'port': 8790})


@pytest.mark.parametrize('extra', [
    [], ['--studio-url', STUDIO, '--lab-url', 'http://lab.example'],
    ['--studio-url', STUDIO, '--model-url', 'http://model.example'],
])
def test_thin_client_requires_one_explicit_factory(monkeypatch, extra):
    monkeypatch.setenv('COCKPIT_STUDIO_URL', STUDIO)
    with pytest.raises(SystemExit) as failure:
        cockpit_desktop.main(['--thin-client', *extra])
    assert failure.value.code == 2


@pytest.mark.parametrize('credential', ['file', 'env', 'wrong', 'missing', 'offline'])
def test_printed_command_submits_to_factory_only(tmp_path, monkeypatch, credential):
    # Use the real HTTP client and parser over a socket pair, without a listening port.
    seen = []
    threads = []
    expected_auth = 'Basic ' + b64encode(b'operator:correct').decode()

    class Factory(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append((self.path, body, self.headers))
            if self.headers.get('Authorization') == expected_auth:
                self.send_response_only(201)
                self.end_headers()
                self.wfile.write(b'{"campaign_id":"fixture-1"}')
            else:
                self.send_response_only(401)
                self.send_header('WWW-Authenticate', 'Basic realm="Factory"')
                self.end_headers()
                self.wfile.write(b'private upstream detail')

    def connect(conn):
        assert (conn.host, conn.port) == ('factory.example', 19210)
        if credential == 'offline':
            raise ConnectionRefusedError('private upstream detail')
        conn.sock, peer = socket.socketpair()

        def serve():
            with peer:
                peer.settimeout(5)
                Factory(peer, ('127.0.0.1', 0), None)

        threads.append(Thread(target=serve, daemon=True))
        threads[-1].start()

    monkeypatch.setattr(cockpit_tailnet_server.http.client.HTTPConnection, 'connect', connect)
    monkeypatch.setenv('FACTORY_LAB_MANAGER_URL', 'http://old-lab.invalid')
    monkeypatch.setenv('FACTORY_LAB_TOKEN', 'private-lab-token')
    monkeypatch.setattr(cockpit_desktop, 'load_config', lambda: {'lab_url': 'http://saved-lab.invalid'})
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    if credential in ('env', 'file'):
        monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', 'correct' if credential == 'env' else 'overridden')
    if credential in ('file', 'wrong'):
        key = tmp_path / 'operator'
        key.write_text('correct' if credential == 'file' else 'wrong')
        monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN_FILE', str(key))
    (tmp_path / 'index.html').write_text('<html></html>')
    command = lab_agent_bootstrap.connect_command({
        'studio_url': 'http://factory.example:19210/team', 'connect_host': 'lab.example', 'port': 8790,
    })
    payload = {'prompt': 'Granite', 'deliveries_per_run': 4}

    def exercise(app, parser):
        origin = 'http://127.0.0.1:5175'
        # Exercise HTTP routing in process. The desktop replay covers Uvicorn startup.
        with closing(TestClient(app, base_url=origin, headers={'Origin': origin})) as client:
            assert client.get('/healthz').json()['remote_cockpit_proxy'] is True
            assert client.post(RUNS, json=payload).status_code == 401
            assert not seen
            assert client.get('/', params={'launch_token': app.state.desktop_launch_token}).is_success
            assert client.post(RUNS, json=payload, headers={'origin': 'https://elsewhere.test'}).status_code == 403
            response = client.post(RUNS, json=payload, headers={'Authorization': 'Bearer browser-only'})
            if credential in ('file', 'env'):
                assert response.status_code == 201
                assert response.json()['campaign_id'] == 'fixture-1'
            elif credential == 'offline':
                assert response.status_code == 502
                assert response.json()['code'] == 'desktop_factory_unreachable'
            else:
                assert response.status_code == 401
                assert response.json()['code'] == 'desktop_factory_auth'
                assert 'www-authenticate' not in response.headers
            assert 'private' not in response.text
        return 0

    monkeypatch.setattr(cockpit_desktop, '_serve', exercise)
    assert cockpit_desktop.main([*shlex.split(command)[1:], '--dist', str(tmp_path)]) == 0
    for thread in threads:
        thread.join(timeout=5)
    if credential != 'offline':
        assert len(seen) == 1
        path, sent, headers = seen[0]
        assert (path, sent) == ('/team' + RUNS, payload)
        assert headers['origin'] == 'http://factory.example:19210'
        assert 'cookie' not in headers
        assert 'private-lab-token' not in str(headers) and 'browser-only' not in str(headers)
