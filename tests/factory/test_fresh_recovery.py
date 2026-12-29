"""A synthetic fresh wave with real campaign history, native Store, leases and pause records."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from jiuwenswarm.factory import (
    fresh_bluezone as fresh, fresh_recovery as recovery, gui_wave_executor as wave,
    run_pause, run_record, scheduler, scheduler_handoff,
)
from jiuwenswarm.factory.cockpit_adapters import ContinuousRunController
from jiuwenswarm.factory.controller import Controller
from jiuwenswarm.factory.file_lock import exclusive_file_lock
from jiuwenswarm.factory.release_gate import ontology
from jiuwenswarm.factory.store import Store
from jiuwenswarm.gateway.channel_manager.web.factory_cockpit_http import attach_cockpit_routes, PREFIX


pytestmark = pytest.mark.skipif(os.name == 'nt', reason='The managed Bluezone worker requires POSIX')
REQUEST = {'prompt': 'Retain my exact campaign.', 'dimension_shape': '2x1x1'}
TASK = 'original-factory-job'
PINS = {'seed': {'commit': 'a' * 40, 'tree': 'b' * 40}, 'model': {'quant': 'Q4_K_M'}}
GPU = {'gpu-one': '0', 'gpu-two': '1'}


def _configuration(root):
    return SimpleNamespace(identity=PINS, seed={'id': 'seed'}, seed_binary=root / 'seed',
                           files={'model': root / 'model.gguf'})


def _park(root, campaign, iteration, spec, admit=None):
    cid = campaign['campaign_id']
    directory = root / wave.wave_id(cid, iteration)
    directory.mkdir()
    (root / f'.gui-wave-{directory.name}.lock').touch()
    packet = dict(spec, campaign_id=cid, wave_id=directory.name, parent=None)
    wave.write_json(directory / 'wave-request.json', packet)
    wave.write_json(directory / 'intent.json', {'objective': spec['prompt'], 'dimension_shape': spec['dimension_shape']})
    wave.write_json(directory / 'requested-cells.json', {'cells': fresh.cells_for(spec['dimension_shape'])})
    evidence = directory / 'qualification/lab/stock.json'
    wave.write_json(evidence, {'role': 'baseline'})
    profile = dict(schema='factory.bluezone-measured-profile/1', inputs=PINS, gpu_ids=list(GPU),
                   stock={'role': 'baseline'}, seed={'id': 'seed', 'parity': True},
                   receipts={evidence.name: recovery.digest(evidence.read_bytes())})
    (directory / 'op-profile-sm89.md').write_text('# Paired Bluezone decode profile\n\n' + json.dumps(profile))
    (directory / 'seed-source').mkdir()
    target = directory / 'ontology/examples/specs/bluezone-sm89.target.yaml'
    target.parent.mkdir(parents=True)
    target.write_text('contract: {requirements: [{quantity: memory_budget, unit: MiB, pool: gpu_vram, value: 100}]}')
    intent, plan = 'intent-20261215T090000Z-abcdef', 'plan-20261215T090001Z-123456'
    (directory / intent).mkdir()
    (directory / intent / 'contract.yaml').write_bytes(b'approved')
    contract = recovery.digest(b'approved')
    origin = dict(intent_run_id=intent, contract_digest=contract)
    cells = fresh.batches(spec['dimension_shape'])[0]
    nodes = [dict(node_id=f'deliver_{i}' if i else 'deliver', kind='deliver') for i in range(len(cells))]
    route = dict(delivery_mode='source_only', pack_id=ontology.PACK, pack_manifest_sha256=ontology._digest(ontology.MANIFEST))
    graph = dict(origin, nodes=nodes, delivery_routes=[dict(route, deliver_node_id=n['node_id']) for n in nodes])
    record = dict(origin, format='factory.plan-record/1', outcome='accepted')
    wave.write_json(directory / plan / 'graph.json', graph)
    wave.write_json(directory / plan / 'plan-record.json', record)
    graph_sha = recovery.digest((directory / plan / 'graph.json').read_bytes())
    home = directory / 'factory-1'
    wave.write_json(home / 'planner_handoff/graph.json', graph)
    run_id = scheduler_handoff.compute_run_id(home, TASK)
    admission = dict(run_id=run_id, source_intent_id=intent, source_plan_id=plan,
                     outputs={'graph.json': graph_sha},
                     plan_record_sha256=recovery.digest((directory / plan / 'plan-record.json').read_bytes()))
    batch = dict(batch_id=directory.name + '-batch1', wave_id=directory.name, requested_size=len(cells),
                 requested_cells=cells, cells=fresh.bind_cells(graph, cells), intent_id=intent, plan_id=plan,
                 contract_sha256=contract, graph_sha256=graph_sha, task_id=TASK, run_id=run_id,
                 admitted=[], source_custody=[], scheduler_outcome='paused')
    wave.write_json(directory / 'batch-1.json', batch)
    scheduler_contract = home / 'planner_handoff/contract.json'
    scheduler_contract.write_bytes((Path(wave.__file__).parent / 'contracts/star-deepseek-v2.json').read_bytes())
    with Store(home) as store:
        task = dict(task_id=TASK, objective='Do not redispatch', source={'pre_integration_commit': PINS['seed']['commit']},
                    contract_id='planner_handoff/contract.json',
                    constraints={'contract_sha256': recovery.digest(scheduler_contract.read_bytes())})
        if admit:
            admit(store, task, batch)
        else:
            store.create_task(task)
        scheduler.host_record(store, TASK, run_record.CONTRACT_KIND,
                              dict(sha256=task['constraints']['contract_sha256'], planner_handoff=admission),
                              by='scheduler_handoff', module=run_record.__name__, limitations='test')
        ctrl = Controller(store=store)
        ctrl.pause(TASK, 'Paused at the original checkpoint')
        with ctrl._lock():
            state = ctrl._load(TASK)
            assert ctrl._paused(TASK, state)
            ctrl._finish(TASK, state, 'paused')
        marker = recovery.pause_marker(directory, 1, store, TASK)
    marker.update(recovery._identity(packet))
    wave.write_json(directory / 'worker-result.json', marker)
    wave.write_json(directory / 'wave-result.json', marker)
    return marker


@pytest.fixture
def paused(tmp_path, monkeypatch, request):
    return start_paused(tmp_path, monkeypatch, getattr(request, 'param', REQUEST['dimension_shape']))


def start_paused(tmp_path, monkeypatch, shape, admit=None):
    executor = wave.WaveExecutor(tmp_path)
    monkeypatch.setattr(executor, 'command_for', lambda target: list(wave.BUILTIN_WORKER))
    monkeypatch.setattr(fresh, 'preflight', _configuration)
    monkeypatch.setattr(fresh, '_build_pin', lambda *args: PINS['seed'])
    monkeypatch.setattr(wave, '_gpu_ids', lambda: GPU)
    monkeypatch.setattr(wave, 'gpu_locks', lambda gpus: nullcontext())
    ctrl = ContinuousRunController(wave_executor=executor)
    failures = []

    def park(campaign, iteration, spec, command):
        try:
            return _park(tmp_path, campaign, iteration, spec, admit)
        except Exception as exc:
            failures.append(exc)
            raise

    with monkeypatch.context() as setup:
        setup.setattr(executor, 'run', park)
        if shape == '8x1x8':
            # Simulate a previously admitted 64-cell wave. Never expand the public Start API.
            setup.setattr(fresh, 'SHAPE', fresh.RETAINED_SHAPE)
        cid = ctrl.start_campaign(dict(REQUEST, dimension_shape=shape), fresh=True)['campaign_id']
        campaign = ctrl.wait_for_campaign(cid, timeout=12)
    if failures:
        raise failures[0]
    assert campaign['status'] == 'paused', str(campaign)
    assert campaign['completed_iterations'] == 0
    directory = tmp_path / wave.wave_id(cid, 1)
    ledger, start, receipt = recovery._paths(tmp_path, cid)
    return SimpleNamespace(root=tmp_path, cid=cid, directory=directory, home=directory / 'factory-1',
                           ledger=ledger, start=start, receipt=receipt, executor=executor, campaign=campaign,
                           controller=ctrl)


def _client(item, *, operator=True):
    app = FastAPI()

    @app.middleware('http')
    async def auth(request, call_next):
        request.state.cockpit_operator_authenticated = operator
        return await call_next(request)

    service = attach_cockpit_routes(app, wave_executor=item.executor)
    return TestClient(app, headers={'origin': 'http://testserver'}), service.continuous_controller


def _resume(confirmation):
    return {'action': 'resume', 'confirmation': confirmation}


def ready_worker(*args):
    """Only transaction-level tests replace the already waiting worker."""
    return nullcontext(SimpleNamespace(process=SimpleNamespace(poll=lambda: None)))


def test_recovery_shares_the_dispatch_lock_only_with_its_own_wave(paused):
    other = wave.wave_id(paused.cid, 2)
    confirmation = recovery.preview(paused.root, paused.cid)
    with exclusive_file_lock(paused.root / f'.gui-wave-{other}.lock'):
        claim = recovery.claim(paused.root, confirmation, launch=ready_worker)
        with claim.locks, pytest.raises(RuntimeError, match='Another Cockpit worker owns the wave lab'):
            paused.executor.run(paused.campaign, 1, {}, wave.BUILTIN_WORKER)


@pytest.mark.parametrize('paused', ['2x1x1', '8x1x8'], indirect=True)
def test_operator_recovers_one_matching_task_after_restart(paused, monkeypatch):
    item = paused
    path = PREFIX + '/campaign-recovery'
    client, controller = _client(item)
    retained, = client.get(PREFIX + '/continuous-runs').json()['campaigns']
    assert retained['status'] == retained['wave_attempts'][0]['status'] == 'paused'
    assert retained['factory_pause']['task_id'] == TASK
    reply = client.post(path, json={'action': 'preview', 'campaign_id': item.cid})
    assert reply.status_code == 200, reply.text
    confirmation = reply.json()
    assert confirmation['task_id'] == TASK
    marker = (item.directory / 'wave-result.json').read_bytes()
    start = item.start.read_bytes()
    request = (item.directory / 'wave-request.json').read_bytes()
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[2]))
    monkeypatch.setattr(wave, 'BUILTIN_WORKER', (sys.executable, str(Path(__file__).resolve())))
    response = client.post(path, json=_resume(confirmation))
    assert response.status_code == 200, response.text
    result = controller.wait_for_campaign(item.cid, timeout=30)
    assert result['status'] == 'paused', (item.directory / 'worker.log').read_text()
    assert result['factory_pause']['pause_id'] != confirmation['pause_id']
    assert [r['attempt_id'] for r in result['wave_attempts']] == [confirmation['attempt_id']]
    assert json.loads(item.receipt.read_bytes()) == response.json()
    assert item.start.read_bytes() == start and (item.directory / 'wave-request.json').read_bytes() == request
    assert (item.directory / 'wave-result.paused.json').read_bytes() == marker
    with Store.open_readonly(item.home) as store:
        original, release, again = run_pause.records(store, TASK)
        assert original['obs_id'] == release['pause'] == confirmation['pause_id']
        assert release['obs_id'] == response.json()['release_id']
        assert again['action'] == 'pause'
    assert client.post(path, json=_resume(confirmation)).status_code == 409
    repeat = dict(REQUEST, dimension_shape=result['dimension_shape'])
    assert client.post(PREFIX + '/continuous-runs/fresh-bluezone', json=repeat).status_code == 400
    assert len(list(item.root.glob('gui-wave-crun-*'))) == 1


@pytest.mark.parametrize('bad', ['campaign', 'task', 'pause', 'ledger', 'marker', 'request', 'start', 'graph',
                                 'session', 'native', 'wave-lock', 'attempt-lock', 'controller-lock', 'race',
                                 'gpu-lock', 'qualification', 'receipt-failure', 'commit-failure', 'worker',
                                 'other-task', 'changed-pause', 'malformed'])
def test_stale_or_busy_checkpoint_cannot_release(paused, monkeypatch, bad):
    item = paused
    monkeypatch.setattr(item.executor, 'prepare_recovery', ready_worker)
    confirm = recovery.preview(item.root, item.cid)
    paths = {'ledger': item.ledger, 'marker': item.directory / 'wave-result.json',
             'request': item.directory / 'wave-request.json', 'start': item.start,
             'qualification': item.directory / 'qualification/lab/stock.json',
             'graph': item.home / 'planner_handoff/graph.json', 'session': item.home / 'sessions' / f'{TASK}.state.json'}
    locks = {'wave-lock': item.root / f'.gui-wave-{item.directory.name}.lock', 'attempt-lock': paths['request'],
             'controller-lock': item.home / 'controller.lock'}
    if bad in paths:
        with paths[bad].open('ab') as stream:
            stream.write(b' ')
    elif bad in ('campaign', 'task', 'pause'):
        confirm[bad + '_id'] = 'different'
    elif bad == 'native':
        with Store(item.home) as store:
            store.append_observation(TASK, {'kind': 'note', 'values': {'detail': 'changed'}})
    elif bad == 'changed-pause':
        with Store(item.home) as store:
            run_pause.resume(store, TASK)
            run_pause.pause(store, TASK, 'Different native pause')
    elif bad == 'other-task':
        marker = item.campaign['factory_pause']
        marker['task_id'] = 'another-task'
        for name in ('wave-result.json', 'worker-result.json'):
            wave.write_json(item.directory / name, marker)
        item.campaign['pause_sha256'] = recovery.digest((item.directory / 'wave-result.json').read_bytes())
        wave.write_json(item.ledger, item.campaign)
        with pytest.raises(ValueError):
            recovery.preview(item.root, item.cid)
    elif bad == 'malformed':
        confirm['iteration'] = True
    elif bad == 'worker':
        (item.directory / 'recovery-worker-result.json').touch()
    elif bad == 'gpu-lock':
        def busy(gpus):
            raise BlockingIOError
        monkeypatch.setattr(wave, 'gpu_locks', busy)
    elif bad in ('receipt-failure', 'commit-failure'):
        def fail(*args):
            raise OSError('Injected failure')
        if bad == 'receipt-failure':
            monkeypatch.setattr(recovery, 'atomic_json', fail)
        else:
            monkeypatch.setattr(Store, '_fault', lambda self, stage: fail() if stage == 'before_commit' else None)
    elif bad == 'race':
        def changed(root):
            paths['marker'].write_text('{}')
            return _configuration(root)
        monkeypatch.setattr(fresh, 'preflight', changed)
    with exclusive_file_lock(locks[bad]) if bad in locks else nullcontext():
        client, _ = _client(item)
        assert client.post(PREFIX + '/campaign-recovery', json=_resume(confirm)).status_code == 409
    assert not item.receipt.exists() and not (item.directory / 'wave-result.paused.json').exists()
    assert (item.home / 'PAUSE.md').is_file()
    with Store.open_readonly(item.home) as store:
        expected = ['pause', 'resume', 'pause'] if bad == 'changed-pause' else ['pause']
        assert [r['action'] for r in run_pause.records(store, TASK)] == expected
    if bad in ('receipt-failure', 'commit-failure'):
        assert recovery.preview(item.root, item.cid) == confirm


@pytest.mark.parametrize('unfinished', [{'tick': 1}, {'pending_attempts': ['still-active']}, {'outcome': 'partial'}])
def test_a_pause_request_requires_a_settled_native_session(paused, unfinished):
    path = paused.home / 'sessions' / f'{TASK}.state.json'
    wave.write_json(path, dict(json.loads(path.read_bytes()), **unfinished))
    with Store.open_readonly(paused.home) as store, pytest.raises(ValueError):
        recovery.pause_marker(paused.directory, 1, store, TASK)
    assert not paused.receipt.exists()


def test_changed_pause_bytes_after_release_prevent_worker_execution(paused):
    claim = recovery.claim(paused.root, recovery.preview(paused.root, paused.cid), launch=ready_worker)
    with claim.locks:
        with (paused.directory / 'wave-result.json').open('ab') as marker:
            marker.write(b' ')
        with pytest.raises(ValueError):
            recovery.released(paused.directory, claim.request, recovery.digest(claim.receipt),
                              claim.controller_lock.fileno())
        with pytest.raises(ValueError):
            recovery.preview(paused.root, paused.cid)
    with Store.open_readonly(paused.home) as store:
        assert [row['action'] for row in run_pause.records(store, TASK)] == ['pause', 'resume']


@pytest.mark.parametrize('change', ['deleted', 'replaced', 'symlink'])
def test_scheduler_contract_is_pinned_at_confirmation(paused, change):
    confirmation = recovery.preview(paused.root, paused.cid)
    contract = paused.home / 'planner_handoff/contract.json'
    copy = contract.with_suffix('.backup')
    contract.rename(copy)
    if change == 'replaced':
        contract.write_bytes(copy.read_bytes() + b' ')
    elif change == 'symlink':
        contract.symlink_to(copy)
    with pytest.raises((ValueError, OSError)):
        recovery.preview(paused.root, paused.cid)
    client, _ = _client(paused)
    assert client.post(PREFIX + '/campaign-recovery', json=_resume(confirmation)).status_code == 409
    assert not paused.receipt.exists()


@pytest.mark.parametrize('key,value', [('model_path', '/other/model'), ('model_id', 'different'), ('pack_id', 'other'),
                                      ('submitted_by', 'another'), ('profiling', {'profile_tier': 'full'}),
                                      ('bluezone_resident', True)])
def test_complete_worker_request_is_checked_before_preview(paused, key, value):
    recovery.atomic_json(paused.ledger, dict(paused.campaign, **{key: value}))
    with pytest.raises(ValueError):
        recovery.preview(paused.root, paused.cid)


def test_later_native_pause_cannot_be_replayed_as_first_recovery(paused):
    with Store(paused.home) as store:
        run_pause.resume(store, TASK, 'Earlier release')
        ctrl = Controller(store=store)
        ctrl.pause(TASK, 'Another pause')
        state = ctrl._load(TASK)
        assert ctrl._paused(TASK, state)
        ctrl._finish(TASK, state, 'paused')
        marker = dict(recovery.pause_marker(paused.directory, 1, store, TASK),
                      **recovery._identity(paused.campaign['factory_pause']))
    for name in ('worker-result.json', 'wave-result.json'):
        wave.write_json(paused.directory / name, marker)
    paused.campaign.update(factory_pause=marker, pause_sha256=recovery.digest((paused.directory / 'wave-result.json').read_bytes()))
    recovery.atomic_json(paused.ledger, paused.campaign)
    with pytest.raises(ValueError):
        recovery.preview(paused.root, paused.cid)


def test_stop_after_round_leaves_a_settled_pause_unchanged(paused):
    before = paused.ledger.read_bytes()
    confirmation = recovery.preview(paused.root, paused.cid)
    stopped = paused.controller.stop_after_current(paused.cid)
    assert stopped['status'] == 'paused' and not stopped['stop_after_current']
    assert paused.ledger.read_bytes() == before
    assert recovery.preview(paused.root, paused.cid) == confirmation


def test_cancel_queued_fresh_start_and_retry(paused, monkeypatch):
    ctrl = paused.controller
    monkeypatch.setattr(ctrl, 'max_concurrent_runs', lambda: 0)
    payload = dict(REQUEST, prompt='Queued until cancelled')
    first = ctrl.start_campaign(payload, fresh=True)
    assert first['status'] == 'queued'
    ctrl.stop_after_current(first['campaign_id'])
    ledger, _, _ = recovery._paths(paused.root, first['campaign_id'])
    assert recovery.read(ledger)['status'] == 'stopped_gracefully'
    assert ctrl.start_campaign(payload, fresh=True)['status'] == 'queued'


def _fail_start(*args, **kwargs):
    raise OSError('injected worker startup failure')


@pytest.mark.parametrize('fault', ['initial-save', 'thread'])
def test_retry_after_failed_initial_launch(paused, monkeypatch, fault):
    ctrl = paused.controller
    payload = dict(REQUEST, prompt='Start with setup error')
    with monkeypatch.context() as setup:
        if fault == 'thread':
            setup.setattr(threading.Thread, 'start', _fail_start)
        else:
            setup.setattr(recovery.CampaignHistory, 'save', _fail_start)
        with pytest.raises((ValueError, OSError)):
            ctrl.start_campaign(payload, fresh=True)
    monkeypatch.setattr(ctrl, 'max_concurrent_runs', lambda: 0)
    assert ctrl.start_campaign(payload, fresh=True)['status'] == 'queued'


def check_start_failure(item, monkeypatch, failure, *, follow_up=False):
    confirmation = recovery.preview(item.root, item.cid, follow_up=follow_up)
    route = PREFIX + '/campaign-recovery'
    payload = dict(action='resume_follow_up' if follow_up else 'resume', confirmation=confirmation)
    client, ctrl = _client(item)
    before = item.ledger.read_bytes()
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[2]))
    monkeypatch.setattr(wave, 'BUILTIN_WORKER', (sys.executable, str(Path(__file__).resolve())))
    with monkeypatch.context() as setup:
        if failure == 'thread':
            setup.setattr(ctrl, '_launch_campaign_thread_locked', _fail_start)
        elif failure == 'spawn':
            setup.setattr(wave.subprocess, 'Popen', _fail_start)
        elif failure == 'history':
            setup.setattr(recovery.CampaignHistory, 'save', _fail_start)
        else:
            setup.setattr(wave, 'BUILTIN_WORKER', (sys.executable, '-c', 'raise SystemExit(1)'))
        assert client.post(route, json=payload).status_code == 409
    assert not (item.second if follow_up else item.receipt).exists()
    assert item.ledger.read_bytes() == before and not item.executor._processes
    assert item.cid not in ctrl._active_ids and item.cid not in ctrl._threads
    with Store.open_readonly(item.home) as store:
        assert run_pause.current(store, TASK)['obs_id'] == confirmation['pause_id']
    restarted, owner = _client(item)
    assert restarted.post(route, json=payload).status_code == 200
    assert owner.wait_for_campaign(item.cid, timeout=30)['status'] == 'paused'


@pytest.mark.parametrize('failure', ['thread', 'spawn', 'exit', 'history'])
def test_worker_start_failure_keeps_the_same_pause_retryable(paused, monkeypatch, failure):
    check_start_failure(paused, monkeypatch, failure)


def test_authenticated_same_origin_only(paused):
    path = PREFIX + '/campaign-recovery'
    payload = {'action': 'preview', 'campaign_id': paused.cid}
    client, _ = _client(paused, operator=False)
    assert client.post(path, json=payload).status_code == 403
    client, _ = _client(paused)
    assert client.post(path, json=payload, headers={'origin': 'http://other.invalid'}).status_code == 403
    assert client.post(path, json=payload, headers={'origin': ''}).status_code == 403
    assert client.post(path, content=json.dumps(payload), headers={'content-type': 'text/plain'}).status_code == 403
    assert not paused.receipt.exists()


@pytest.mark.skipif(os.getenv('COCKPIT_TEST_BUILT_SPA') != '1', reason='Requires the built Cockpit and Chromium')
def test_browser_reviews_then_resumes_without_start(paused, monkeypatch):
    browser_resume(paused, monkeypatch)


def browser_resume(paused, monkeypatch, *, follow_up=False):
    from playwright.sync_api import expect, sync_playwright

    receipt = paused.second if follow_up else paused.receipt
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / 'deploy/factory'))
    from cockpit_tailnet_server import create_cockpit_app

    monkeypatch.setenv('PYTHONPATH', str(root))
    monkeypatch.setenv('FACTORY_CONTINUOUS_RUN_ROOT', str(paused.root))
    monkeypatch.setenv('FACTORY_EXTRA_SCHEDULER_HOMES', '')
    monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', 'fixture-operator')
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    monkeypatch.setattr(wave, 'BUILTIN_WORKER', (sys.executable, str(Path(__file__).resolve())))
    monkeypatch.setattr(wave.WaveExecutor, 'reviewer_blocker', lambda self: None)
    monkeypatch.setattr(wave.WaveExecutor, 'command_for', lambda self, target: list(wave.BUILTIN_WORKER))
    app = create_cockpit_app(lab_url='', rsi_url='', rsi_ops_dir=paused.root / 'rsi', read_only=False)
    origin = 'http://cockpit.test'
    posts = []
    with TestClient(app, base_url=origin) as client, sync_playwright() as playwright:
        client.auth = ('operator', 'fixture-operator')
        browser = playwright.chromium.launch()
        page = browser.new_page()

        def forward(route):
            req = route.request
            if req.method == 'POST':
                posts.append(req.url)
            reply = client.request(req.method, req.url, headers=req.headers, content=req.post_data_buffer)
            route.fulfill(status=reply.status_code, headers=dict(reply.headers), body=reply.content)

        page.route(f'{origin}/**', forward)
        page.goto(origin)
        page.get_by_test_id('cockpit-nav-factory').click()
        page.get_by_role('button', name='1. Intent (Contract)', exact=True).click()
        page.get_by_test_id('factory-runs-recovery-preview').click()
        expect(page.get_by_test_id('factory-runs-recovery-checkpoint')).to_contain_text(TASK)
        assert not receipt.exists()
        if follow_up:
            expect(page.get_by_test_id('factory-runs-recovery-checkpoint')).to_contain_text(paused.binding['digest'])
        endpoint = origin + PREFIX + '/campaign-recovery'
        with page.expect_response(endpoint) as result:
            page.get_by_test_id('factory-runs-recovery-confirm').click()
        assert result.value.status == 200
        assert json.loads(receipt.read_bytes())['release_id'] == result.value.json()['release_id']
        message = 'already used' if follow_up else 'paused again'
        expect(page.get_by_test_id('factory-runs-recovery')).to_contain_text(message, timeout=25000)
        assert posts == [endpoint, endpoint]
        browser.close()


def _test_worker():
    """Run the normal worker and Controller in a child process, stopping before any model turns."""
    from jiuwenswarm.factory import agent_runtime, taskgraph

    def no_restart(*args, **kwargs):
        raise AssertionError('Must use original qualification and Scheduler admission')

    def reconcile(ctrl, task_id):
        assert task_id == TASK and not run_pause.current(ctrl.store, task_id)
        with pytest.raises(BlockingIOError), exclusive_file_lock(ctrl.home / 'controller.lock', blocking=False):
            pass
        ctrl.pause(task_id, 'Second checkpoint')

    directory = Path(sys.argv[1]).parent
    batch = json.loads((directory / 'batch-1.json').read_bytes())
    nodes = [dict(node_id=node, kind='deliver', state='pending') for node in batch['cells']]
    with pytest.MonkeyPatch.context() as mock:
        mock.delenv('FACTORY_GPU_LOCK_DIR', raising=False)
        mock.setattr(agent_runtime, 'runtime_problems', lambda *a, **kw: [])
        mock.setattr(wave, 'check_isolation', lambda: None)
        mock.setattr(wave.reviewer_preflight, 'preflight', lambda: None)
        mock.setattr(wave.tla_check, 'preflight', lambda env: None)
        mock.setattr(wave, '_gpu_ids', lambda: GPU)
        mock.setattr(wave, 'gpu_locks', lambda gpus: nullcontext())
        mock.setattr(fresh, 'preflight', _configuration)
        mock.setattr(fresh, '_build_pin', lambda *args: PINS['seed'])
        mock.setattr(fresh, 'qualify', no_restart)
        mock.setattr(scheduler_handoff, 'ingest_graph_for_scheduler', no_restart)
        with Store.open_readonly(directory / 'factory-1') as store:
            if not taskgraph.plan_get(store, TASK)['nodes']:
                mock.setattr(taskgraph, 'plan_get', lambda *a, **kw: {'nodes': nodes})
        mock.setattr(Controller, '_reconcile', reconcile)
        return wave.main()


if __name__ == '__main__':
    sys.exit(_test_worker())
