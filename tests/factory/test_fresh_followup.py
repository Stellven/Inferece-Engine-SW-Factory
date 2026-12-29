"""Protected follow-up against a real native dispatch and a #357 release in a disposable campaign."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from threading import Barrier

import pytest

from jiuwenswarm.factory import (
    component_seals, final_binding, fresh_followup, fresh_recovery as recovery, gui_wave_executor as wave,
    node_contract, node_finalize, run_pause, scheduler, scheduler_actions, taskgraph,
)
from jiuwenswarm.factory.controller import Controller
from jiuwenswarm.factory.file_lock import exclusive_file_lock
from jiuwenswarm.factory.store import Store

import test_fresh_recovery as first
from test_node_contracts import write_contract
from test_node_evidence_roots import inspection


pytestmark = pytest.mark.skipif(os.name == 'nt', reason='The managed Bluezone worker requires POSIX')
TASK = first.TASK
NODE = 'inspect_engine'
ROUTE = first.PREFIX + '/campaign-recovery'


def _admit(store, task, batch):
    deliveries = [dict(node_id=node, stage='preliminary', kind='deliver', objective='Deliver evidence',
                       predecessors=[NODE], hands_to='lab_manager', verifier=dict(review=True),
                       outputs=[dict(name='request', kind='lab_request')],
                       ccs=[dict(cc='factory.evidence', outputs=['request'], checker=dict(tools=[]))])
                  for node in batch['cells']]
    contract = write_contract(store.home / 'planner_handoff',
                              dict(format=node_contract.FORMAT, nodes=[inspection(), *deliveries]))
    task['constraints']['contract_sha256'] = recovery.digest(Path(contract).read_bytes())
    task.update(allowed_effects=['workspace.read', 'workspace.write', 'process.exec'])
    taskgraph.seed_plan(store, store.create_task(task))
    store.advance_decision(TASK, 0, {'hypothesis': 'Inspect the pinned source checkout'})
    final = node_finalize.draft_final(inspection())
    result = scheduler.finalize(store, TASK, NODE, final, 'Bind source inspection')
    assert result['admitted'], result
    node = next(row for row in taskgraph.plan_get(store, TASK)['nodes'] if row['node_id'] == NODE)
    scheduler.bind_dispatch(store, TASK, node)


@pytest.fixture
def protected(tmp_path, monkeypatch, request):
    (tmp_path / 'runs').mkdir()
    item = first.start_paused(tmp_path / 'runs', monkeypatch, getattr(request, 'param', '2x1x1'), _admit)
    item.original = recovery.preview(item.root, item.cid)
    claim = recovery.claim(item.root, item.original, launch=first.ready_worker)
    with claim.locks, Store(item.home) as store:
        item.binding = final_binding.frozen_binding(store, TASK, NODE)
        ctrl = Controller(store=store)
        ctrl.pause(TASK, 'Operator protected checkpoint')
        state = ctrl._load(TASK)
        state.update(turns=7, finalize_tries={NODE: 1}, revise_tries={NODE + ':check': 2})
        assert ctrl._paused(TASK, state)
        ctrl._finish(TASK, state, 'paused')
        marker = dict(recovery.pause_marker(item.directory, 1, store, TASK), **recovery._identity(claim.request))
        for name in ('recovery-worker-result.json', 'wave-result.json'):
            wave.write_json(item.directory / name, marker)
        item.pause = marker['pause_id']
        item.first = claim.receipt
        item.campaign.update(recovery_receipt=claim.receipt, factory_pause=marker,
                             pause_sha256=recovery.digest((item.directory / 'wave-result.json').read_bytes()))
        claim.history.save(item.campaign)
    item.second = recovery._receipt_path(item.root, item.cid, True)
    item.registry = tmp_path / 'host-verification.json'
    monkeypatch.setenv('FACTORY_RECOVERY_SEALS_FILE', str(item.registry))
    registry = component_seals.new_registry()
    component_seals.record_run(registry, 'inspect_engine', passed=True, receipt_id='offline-verified-fix',
                               evidence='fixture replay report',
                               run_kind=f"correction:{item.pause}:{item.binding['digest']}")
    component_seals.save_registry(registry, item.registry)
    return item


def _preview(item):
    return {'action': 'preview_follow_up', 'campaign_id': item.cid}


def _resume(confirmation):
    return {'action': 'resume_follow_up', 'confirmation': confirmation}


@pytest.mark.parametrize('protected', ['2x1x1', '8x1x8'], indirect=True)
def test_continues_the_original_bound_task_once(protected, monkeypatch):
    item = protected
    client, controller = first._client(item)
    old_files = [item.start, item.receipt, *(item.directory / name for name in (
        'wave-request.json', 'wave-result.paused.json', 'worker-result.json', 'recovery-worker-result.json'))]
    before = {path: path.read_bytes() for path in old_files}
    marker = (item.directory / 'wave-result.json').read_bytes()
    with Store.open_readonly(item.home) as store:
        prior_budget = store.get_task(TASK)['budget']
    assert client.post(ROUTE, json={'action': 'preview', 'campaign_id': item.cid}).status_code == 409
    confirmation = recovery.preview(item.root, item.cid, follow_up=True)
    assert client.post(ROUTE, json=_preview(item)).json() == confirmation
    assert confirmation['previous_receipt_id'] == item.first['receipt_id']
    assert confirmation['previous_release_id'] == item.first['release_id']
    assert confirmation['dispatch_digest'] == item.binding['digest']
    assert confirmation['pause_id'] == item.pause
    assert client.post(ROUTE, json=first._resume(confirmation)).status_code == 409
    assert client.post(ROUTE, json=_resume(item.original)).status_code == 409
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[2]))
    monkeypatch.setattr(wave, 'BUILTIN_WORKER', (sys.executable, str(Path(first.__file__).resolve())))
    result = client.post(ROUTE, json=_resume(confirmation))
    assert result.status_code == 200, result.text
    assert client.post(ROUTE, json=_resume(confirmation)).status_code == 409
    campaign = controller.wait_for_campaign(item.cid, timeout=30)
    assert campaign['status'] == 'paused', (item.directory / 'worker.log').read_text()
    assert campaign['factory_pause']['pause_id'] != item.pause
    assert campaign['recovery_receipt'] == item.first
    assert campaign['follow_up_receipt'] == json.loads(item.second.read_bytes()) == result.json()
    assert len(campaign['wave_attempts']) == 1
    assert before == {path: path.read_bytes() for path in old_files}
    assert recovery._archive(item.directory, True).read_bytes() == marker
    assert client.post(ROUTE, json=_preview(item)).status_code == 409
    with Store.open_readonly(item.home) as store:
        assert store.get_task(TASK)['budget'] == prior_budget
        assert final_binding.frozen_binding(store, TASK, NODE) == item.binding
        records = run_pause.records(store, TASK)
        assert [row['action'] for row in records] == ['pause', 'resume', 'pause', 'resume', 'pause']
        assert records[1]['obs_id'] == item.first['release_id']
        assert records[3]['pause'] == item.pause
        assert records[3]['obs_id'] == result.json()['release_id']
    state = json.loads((item.home / 'sessions' / f'{TASK}.state.json').read_bytes())
    assert state['turns'] == 7 and state['finalize_tries'] == {NODE: 1} and state['revise_tries'] == {NODE + ':check': 2}


def test_prepared_evidence_includes_the_external_seed_profile(protected, tmp_path, monkeypatch):
    item = protected
    kernel = tmp_path / 'kernel.json'
    kernel.write_bytes(b'{"schema":"factory.kernel-profile/1"}')
    monkeypatch.setenv('FACTORY_BLUEZONE_SEED_KERNEL_PROFILE', str(kernel))
    path = item.directory / 'op-profile-sm89.md'
    header, body = path.read_bytes().split(b'\n', 1)
    profile = json.loads(body)
    profile['receipts']['seed-kernel-profile.json'] = recovery.digest(kernel.read_bytes())
    path.write_bytes(header + b'\n' + json.dumps(profile).encode())
    prior = dict(item.first, profile_sha256=recovery.digest(profile))
    args = item.directory, recovery.read(item.directory / 'wave-request.json'), prior
    assert fresh_followup._prepared(*args)
    kernel.write_bytes(b'{}')
    with pytest.raises(ValueError):
        fresh_followup._prepared(*args)


def test_concurrent_confirmations_release_only_once(protected):
    item = protected
    confirmation = recovery.preview(item.root, item.cid, follow_up=True)
    start = Barrier(2)

    def submit():
        start.wait(timeout=10)
        try:
            claim = recovery.claim(item.root, confirmation, follow_up=True, launch=first.ready_worker)
        except (ValueError, BlockingIOError):
            return None
        with claim.locks:
            return claim.receipt['release_id']

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [future.result() for future in (pool.submit(submit), pool.submit(submit))]
    release_id = recovery.read(item.second)['release_id']
    assert results.count(None) == results.count(release_id) == 1
    with Store.open_readonly(item.home) as store:
        releases = [r['obs_id'] for r in run_pause.records(store, TASK) if r['action'] == 'resume']
    assert releases == [item.first['release_id'], release_id]


def test_worker_rechecks_prior_receipt_after_release(protected):
    item = protected
    confirmation = recovery.preview(item.root, item.cid, follow_up=True)
    claim = recovery.claim(item.root, confirmation, follow_up=True, launch=first.ready_worker)
    with claim.locks:
        claim.campaign.update(status='running', follow_up_receipt=claim.receipt)
        claim.history.save(claim.campaign)
        args = item.directory, claim.request, recovery.digest(claim.receipt), claim.controller_lock.fileno()
        assert recovery.released(*args) == claim.receipt
        with item.receipt.open('ab') as stream:
            stream.write(b' ')
        with pytest.raises(ValueError):
            recovery.released(*args)


def _assert_still_paused(item):
    assert not item.second.exists()
    assert not recovery._archive(item.directory, True).exists()
    assert not recovery.worker_result(item.directory, True).exists()
    with Store.open_readonly(item.home) as store:
        assert [r['action'] for r in run_pause.records(store, TASK)] == ['pause', 'resume', 'pause']
        assert run_pause.current(store, TASK)['obs_id'] == item.pause


@pytest.mark.parametrize('change', ['missing', 'failed', 'stale', 'unrelated', 'drift', 'empty', 'old-pause'])
def test_requires_host_correction_for_this_pause_and_deployed_code(protected, change):
    item = protected
    registry = component_seals.load_registry(item.registry)
    receipt = registry['components']['inspect_engine']['receipts'][-1]
    if change == 'missing':
        item.registry.unlink()
    else:
        edits = {'failed': dict(passed=False), 'stale': dict(recorded_at='2020-01-01T00:00:00+00:00'),
                 'unrelated': dict(run_kind='live'), 'drift': dict(digest='0' * 64), 'empty': dict(evidence=''),
                 'old-pause': dict(run_kind=receipt['run_kind'].replace(item.pause, item.first['pause_id']))}
        receipt.update(edits[change])
        component_seals.save_registry(registry, item.registry)
    client, _ = first._client(item)
    assert client.post(ROUTE, json=_preview(item)).status_code == 409
    _assert_still_paused(item)


def test_no_browser_supplied_correction_or_raw_repeat_start(protected):
    item = protected
    client, _ = first._client(item, operator=False)
    assert client.post(ROUTE, json=_preview(item)).status_code == 403
    client, _ = first._client(item)
    checked = client.post(ROUTE, json=_preview(item)).json()
    assert client.post(ROUTE, json=_resume(checked), headers={'origin': 'https://other.invalid'}).status_code == 403
    assert client.post(ROUTE, json=dict(_preview(item), corrected=True)).status_code == 409
    assert client.post(first.PREFIX + '/continuous-runs/fresh-bluezone', json=first.REQUEST).status_code == 400
    for key in ('previous_release_id', 'previous_receipt_id', 'previous_receipt_sha256', 'node_id', 'task_id',
                'dispatch_digest', 'final_digest', 'prepared_sha256', 'correction_sha256', 'checkpoint', 'pause_id'):
        assert client.post(ROUTE, json=_resume(dict(checked, **{key: 'another'}))).status_code == 409
    _assert_still_paused(item)


@pytest.mark.parametrize('bad', ['foreign-release', 'wrong-pause', 'missing-receipt', 'prior-archive', 'worker',
                                 'profile', 'evidence', 'new-evidence', 'counters', 'wave-lock', 'request-lock',
                                 'controller-lock', 'changed-during-preflight', 'receipt-failure'])
def test_rechecks_the_exact_checkpoint_under_lease(protected, monkeypatch, bad):
    item = protected
    monkeypatch.setattr(item.executor, 'prepare_recovery', first.ready_worker)
    confirm = recovery.preview(item.root, item.cid, follow_up=True)
    old = item.receipt.read_bytes()
    locks = {'wave-lock': wave.wave_lock_path(item.directory), 'request-lock': item.directory / 'wave-request.json',
             'controller-lock': item.home / 'controller.lock'}
    paths = {'prior-archive': recovery._archive(item.directory, False), 'worker': item.directory / 'recovery-worker-result.json',
             'profile': item.directory / 'op-profile-sm89.md', 'evidence': item.directory / 'qualification/lab/stock.json',
             'new-evidence': item.directory / 'qualification/lab/another.json'}
    if bad in paths:
        with paths[bad].open('ab') as stream:
            stream.write(b'X')
    elif bad == 'missing-receipt':
        item.receipt.unlink()
    elif bad in ('foreign-release', 'wrong-pause'):
        # Edit both receipt copies. The actual native release must still match.
        prior = item.campaign['recovery_receipt']
        prior['release_id' if bad == 'foreign-release' else 'pause_id'] = 'other'
        recovery.atomic_json(item.receipt, prior)
        recovery.atomic_json(item.ledger, item.campaign)
        with pytest.raises(ValueError):
            recovery.preview(item.root, item.cid, follow_up=True)
    elif bad == 'counters':
        path = item.home / 'sessions' / f'{TASK}.state.json'
        recovery.atomic_json(path, dict(recovery.read(path), revise_tries={}))
    elif bad == 'changed-during-preflight':
        def changed(root):
            with item.receipt.open('ab') as stream:
                stream.write(b' ')
            return first._configuration(root)
        monkeypatch.setattr(first.fresh, 'preflight', changed)
    elif bad == 'receipt-failure':
        def fail(path, data):
            raise OSError('Injected receipt failure')
        monkeypatch.setattr(recovery, 'atomic_json', fail)
    with exclusive_file_lock(locks[bad]) if bad in locks else nullcontext():
        client, _ = first._client(item)
        assert client.post(ROUTE, json=_resume(confirm)).status_code == 409
    _assert_still_paused(item)
    if bad in locks or bad == 'receipt-failure':
        assert item.receipt.read_bytes() == old
        assert recovery.preview(item.root, item.cid, follow_up=True) == confirm


@pytest.mark.parametrize('invalid', ['ended', 'terminal', 'binding', 'missing-binding'])
def test_new_marker_cannot_override_a_terminal_or_foreign_dispatch(protected, invalid):
    item = protected
    with Store(item.home) as store:
        if invalid == 'ended':
            scheduler.host_record(store, TASK, scheduler_actions.END_KIND, dict(node_id=NODE, reason='finished'),
                                  by='scheduler-agent', module=scheduler_actions.MODULE, limitations='test')
        elif invalid == 'terminal':
            store.advance_decision(TASK, 1, dict(action={'type': 'reject'}))
        elif invalid == 'missing-binding':
            taskgraph.operator_patch(store, TASK, 'reopen', NODE, 'Invalidate the current final')
        else:
            scheduler.host_record(store, TASK, final_binding.BINDING_KIND, dict(item.binding, digest='b' * 64),
                                  by='scheduler dispatch', module=final_binding.__name__, limitations='test')
        marker = dict(recovery.pause_marker(item.directory, 1, store, TASK), **recovery._identity(item.first))
    for name in ('recovery-worker-result.json', 'wave-result.json'):
        wave.write_json(item.directory / name, marker)
    item.campaign.update(factory_pause=marker, pause_sha256=recovery.digest((item.directory / 'wave-result.json').read_bytes()))
    recovery.atomic_json(item.ledger, item.campaign)
    client, _ = first._client(item)
    assert client.post(ROUTE, json=_preview(item)).status_code == 409
    _assert_still_paused(item)


@pytest.mark.parametrize('failure', ['thread', 'spawn', 'exit', 'history'])
def test_follow_up_startup_can_retry_without_spending_either_receipt(protected, monkeypatch, failure):
    original = protected.receipt.read_bytes()
    first.check_start_failure(protected, monkeypatch, failure, follow_up=True)
    assert protected.receipt.read_bytes() == original
    with Store.open_readonly(protected.home) as store:
        actions = run_pause.records(store, TASK)
    assert [a['action'] for a in actions] == ['pause', 'resume', 'pause', 'resume', 'pause']
    assert actions[1]['obs_id'] == protected.first['release_id']


@pytest.mark.parametrize('change', ['model', 'contract'])
def test_follow_up_rejects_changed_worker_request_or_contract(protected, change):
    confirmation = recovery.preview(protected.root, protected.cid, follow_up=True)
    if change == 'model':
        recovery.atomic_json(protected.ledger, dict(protected.campaign, model_path='/changed/model'))
    else:
        (protected.home / 'planner_handoff/contract.json').unlink()
    client, _ = first._client(protected)
    assert client.post(ROUTE, json=_preview(protected)).status_code == 409
    assert client.post(ROUTE, json=_resume(confirmation)).status_code == 409
    _assert_still_paused(protected)


@pytest.mark.skipif(os.getenv('COCKPIT_TEST_BUILT_SPA') != '1', reason='Requires the built Cockpit and Chromium')
def test_browser_follows_up_an_existing_recovery(protected, monkeypatch):
    old = protected.receipt.read_bytes()
    first.browser_resume(protected, monkeypatch, follow_up=True)
    assert protected.receipt.read_bytes() == old
