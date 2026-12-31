import asyncio
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time

import pytest
from fastapi import FastAPI, HTTPException

from jiuwenswarm.gateway.channel_manager.web import production_studio as studio
from jiuwenswarm.gateway.channel_manager.web.factory_planner_http import FactoryPlannerService
from test_planner_bugfixes import _pure_build_contract


def make_plan(root: Path, label: str, conflicting_limits: bool = False) -> Path:
    doc = _pure_build_contract(
        contract_id='local-planner-' + label,
        model_name=label + '-GGUF',
        request_text='Build a pinned stock image for ' + label + ' and deliver its reference.',
    )
    deliver = dict(id='deliver', kind='deliver', objective='Deliver the pinned image.', depends_on=['build_candidate'])
    ir = {
        'format': 'factory.plan-ir/1',
        'preflight': [],
        'steps': [
            dict(id='build_candidate', kind='build', objective='Build the pinned image.', depends_on=[]),
            deliver,
        ],
    }
    if conflicting_limits:
        deliver['limits'] = {'turns': 4}
        ir['limits'] = {'deliver': {'turns': 8}}

    async def invoke(prompt, system):
        return {'text': json.dumps(ir), 'identity': {'effective': 'recorded-test-reply'}}

    async def launch():
        service = FactoryPlannerService(root=root, intent_root=root / 'intent', invoke=invoke)
        plan_id = service.start({'requirements': doc})['id']
        await service.active[plan_id]
        folder = root / plan_id
        assert json.loads((folder / 'status.json').read_text())['state'] == 'succeeded'
        return folder

    return asyncio.run(launch())


@pytest.mark.skipif(sys.platform != 'linux', reason='systemd production Studio')
def test_production_start_requires_service_and_exclusive_process_lock(tmp_path, monkeypatch):
    config = dict(socket=str(tmp_path / 'production.sock'))
    monkeypatch.setattr(studio, 'settings', lambda: config)
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path))
    monkeypatch.setattr(studio, '_in_service', lambda: False)
    with pytest.raises(RuntimeError, match='Use the production Studio'):
        studio.attach(FastAPI())
    monkeypatch.setattr(studio, '_in_service', lambda: True)
    first = FastAPI()
    studio.attach(first)
    try:
        studio.attach(first)
        with pytest.raises(RuntimeError, match='Use the production Studio'):
            studio.attach(FastAPI())
    finally:
        first.state.production_studio_lock.close()
    replacement = FastAPI()
    studio.attach(replacement)
    replacement.state.production_studio_lock.close()


def test_production_active_version_is_always_builtin():
    assert studio.active_version(None) == 'builtin'
    assert studio.active_version({'socket': '/tmp/studio.sock'}) == 'builtin'


def test_managed_plans_and_handoffs_pin_builtin_compiler(tmp_path, monkeypatch):
    from jiuwenswarm.factory import tla_check
    from jiuwenswarm.gateway.channel_manager.web.factory_scheduler_http import FactorySchedulerService

    try:
        tla_check.tools()
    except tla_check.TlaUnavailable as exc:
        pytest.skip(str(exc))

    monkeypatch.setattr(studio, 'settings', lambda: {'socket': str(tmp_path / 'studio.sock')})
    plans = tmp_path / 'plans'
    scheduler = FactorySchedulerService(tmp_path / 'scheduler', planner_root=plans)

    folder = make_plan(plans, 'initial', conflicting_limits=False)
    for name in ('graph.json', 'plan-record.json'):
        assert json.loads((folder / name).read_text())['compiler_version'] == 'builtin'
    result = scheduler.init_from_payload({'plan_id': folder.name, 'mode': 'rehearse'})
    meta = Path(result['factory_home']) / 'planner_handoff/metadata.json'
    assert json.loads(meta.read_text())['compiler_version'] == 'builtin'


@pytest.mark.parametrize('version', ['builtin', 'a' * 64, ''])
def test_campaign_client_validates_builtin_pin_before_handoff(monkeypatch, version):
    from deploy.factory import submit_campaign

    handoffs = []

    def request(socket, path, payload=None):
        if path == 'planner/runs':
            return {'id': 'plan-1', 'compiler_version': version}
        if path == 'planner/runs/plan-1':
            return {'status': {'state': 'succeeded'}}
        assert path == 'scheduler/init'
        handoffs.append(payload)
        return {'run_id': 'run-1'}

    monkeypatch.setattr(sys, 'argv', ['submit_campaign.py', '--intent-run-id', 'intent-1'])
    monkeypatch.setattr(submit_campaign, 'settings', lambda: {'socket': '/test.sock'})
    monkeypatch.setattr(submit_campaign, 'request', request)
    if version == 'builtin':
        submit_campaign.main()
        assert handoffs == [{'plan_id': 'plan-1', 'mode': 'live'}]
    else:
        with pytest.raises(RuntimeError, match='invalid compiler pin'):
            submit_campaign.main()
        assert not handoffs


def test_handoff_rejects_uploaded_missing_and_non_builtin_plans_before_allocating(tmp_path, monkeypatch):
    from jiuwenswarm.gateway.channel_manager.web.factory_scheduler_http import FactorySchedulerService

    scheduler = FactorySchedulerService(tmp_path / 'scheduler', planner_root=tmp_path / 'planner')
    monkeypatch.setattr(studio, 'settings', lambda: {'socket': '/tmp/studio.sock'})
    plan_id = 'plan-20261208T120000Z-123abc'
    folder = scheduler.planner_root / plan_id
    folder.mkdir(parents=True)
    (folder / 'graph.json').write_text(json.dumps({'compiler_version': 'b' * 64}))
    for payload in ({'graph_json': {}}, {'plan_id': plan_id}):
        with pytest.raises(HTTPException) as rejected:
            scheduler.init_from_payload(payload)
        assert rejected.value.status_code == 409
    (folder / 'plan-record.json').write_text(json.dumps({'compiler_version': 'b' * 64}))
    with pytest.raises(HTTPException) as stale:
        scheduler.init_from_payload({'plan_id': plan_id})
    assert stale.value.status_code == 409
    assert list(scheduler.root.iterdir()) == []


def test_managed_studio_disables_legacy_launch_even_with_configured_templates(tmp_path, monkeypatch):
    from jiuwenswarm.gateway.channel_manager.web.factory_http import FactoryHttpService

    templates = tmp_path / 'templates'
    templates.mkdir()
    (templates / 'prepared-template.json').write_text('{}')
    monkeypatch.setenv('FACTORY_LAUNCH_ENABLED', '1')
    monkeypatch.setattr(studio, 'settings', lambda: None)
    factory = FactoryHttpService(
        roots=[tmp_path],
        launch_root=templates,
        launch_home_root=tmp_path / 'launches',
        historical_roots=[],
    )
    assert factory.listing()['launch_enabled'] is True
    assert [template['id'] for template in factory.listing()['launch_templates']] == ['prepared-template']

    monkeypatch.setattr(studio, 'settings', lambda: {'socket': '/tmp/studio.sock'})
    listing = factory.listing()
    assert listing['launch_enabled'] is False
    assert listing['launch_templates'] == []
    with pytest.raises(HTTPException) as rejected:
        factory.launch('prepared-template')
    assert rejected.value.status_code == 409


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux managed Studio')
def test_cli_handoff_over_socket_accepts_builtin_plan_and_resumes(tmp_path, monkeypatch, capsys):
    import uvicorn
    from jiuwenswarm.factory import cli, node_worker, scheduler_handoff, tla_check
    from jiuwenswarm.factory.store import Store
    from jiuwenswarm.gateway.channel_manager.web.factory_scheduler_http import (
        FactorySchedulerService,
        attach_scheduler_routes,
    )

    if not shutil.which('curl'):
        pytest.skip('requires curl')
    try:
        tla_check.tools()
    except tla_check.TlaUnavailable as exc:
        pytest.skip(str(exc))

    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path))
    monkeypatch.setattr(studio, '_in_service', lambda: True)
    monkeypatch.setattr(scheduler_handoff, 'prepare_owned_checkout', lambda *a, **kw: {'prepared': False})
    monkeypatch.setattr(scheduler_handoff, 'prepare_worker_login', lambda home: {'prepared': False})
    plans = tmp_path / 'planner'
    homes = tmp_path / 'scheduler'
    local_home = tmp_path / 'cli-home'
    init = ['--home', str(local_home), 'init']
    with tempfile.TemporaryDirectory(dir='/tmp') as socket_dir:
        socket = str(Path(socket_dir) / 'studio.sock')
        config = tmp_path / '.config/jiuwenswarm/production-studio.json'
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps({'socket': socket}))
        plan = make_plan(plans, 'cli', conflicting_limits=False)
        app = FastAPI()
        attach_scheduler_routes(app, FactorySchedulerService(homes, planner_root=plans))
        server = uvicorn.Server(uvicorn.Config(app, uds=socket, log_level='error'))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.started
            cli.main([*init, '--planner-run', str(plan / 'graph.json')])
            home, = homes.iterdir()
            meta_file = home / 'planner_handoff/metadata.json'
            original = meta_file.read_bytes()
            meta = json.loads(original)
            task = meta['task_id']
            output = capsys.readouterr()
            assert output.out.strip().endswith(task)
            assert meta['run_id'] in output.err and str(home) in output.err
            assert meta['compiler_version'] == 'builtin'
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            app.state.production_studio_lock.close()
        with pytest.raises(SystemExit) as unavailable:
            cli.main([*init, '--planner-run', str(plan / 'graph.json')])
        assert unavailable.value.code == 2
        assert not local_home.exists()

    cli.main(['--home', str(home), 'pause', task, 'test pause'])
    with Store(home) as store:
        grants = store.get_task(task)['allowed_effects']
    resumed = []

    def worker_boundary(run_home, work):
        resumed.append(run_home)
        return 'offline worker boundary'

    monkeypatch.setattr(node_worker, 'worker_start_problem', worker_boundary)
    cli.main(['--home', str(home), 'resume', task, *(arg for grant in grants for arg in ('--grant', grant))])
    assert resumed == [home]
    assert meta_file.read_bytes() == original
