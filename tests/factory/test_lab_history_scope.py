"""The Lab history boundary must filter before a caller can fan out into request details."""
import json

import pytest

from deploy.lab_agent.lab_loop_manager import NSparkLabManager
from jiuwenswarm.factory.lab_http import RemoteError, RemoteMailbox
from test_lab_async_gateway import gateway_http
from test_lab_device_dispatch import DGX, PC, cluster, package, rid  # noqa: F401


def wave_package(n, profile, campaign_id, wave_id):
    doc = package(n, profile)
    doc['contract']['document']['extensions']['factory.bluezone-wave'] = dict(
        campaign_id=campaign_id, wave_id=wave_id)
    return doc


def scoped_ids(api, path):
    return [entry['request_id'] for entry in api._call('GET', path)['requests']]


def test_request_scope_uses_custody_after_restart_before_limit_and_detail_reads(cluster, monkeypatch):
    manager, _, workers = cluster
    for n, target, profile, campaign, wave in (
        (1, 'pc-a', PC, 'crun-aaa0', 'wave-1'),
        (2, 'pc-a', PC, 'crun-aaa', 'wave-2'),
        (3, 'pc-a', PC, 'crun-aaa', 'wave-3'),
        (4, 'spark-a', DGX, 'Muxite', 'wave-2'),
    ):
        pkg = wave_package(n, profile, campaign, wave)
        workers[target].open_request(rid(n), pkg)
        manager._bind_request_custody(rid(n), target, pkg)
    # A bare request with no campaign evidence is visible only on compatible queries.
    workers['pc-a'].open_request(rid(5), package(5, PC))
    restored = NSparkLabManager(manager.config_path)
    calls = []
    original = restored._request_index

    def index(tid, role, request_id=None):
        calls.append((tid, request_id))
        return original(tid, role, request_id)

    monkeypatch.setattr(restored, '_request_index', index)
    monkeypatch.setattr(restored, '_mailbox', lambda *a: pytest.fail('unexpected remote detail lookup'))
    try:
        with gateway_http(restored) as url:
            api = RemoteMailbox(url, token='factory', retries=1)

            def requests(query):
                return scoped_ids(api, '/v1/requests?' + query)

            assert requests('campaign_id=crun-aaa&target_profile=bluezone-sm89&limit=1') == [rid(2)]
            assert sorted(calls) == [('pc-a', None), ('pc-b', None)]
            calls.clear()
            assert requests('wave_id=wave-2&target_id=spark-a') == [rid(4)]
            assert calls == [('spark-a', None)]
            assert requests('task_id=task-3') == [rid(3)]
            assert requests('wave_id=wave-2&campaign_id=crun-aaa') == [rid(2)]
            assert requests('campaign_id=crun-aaa&task_id=task-4') == []
            assert requests('campaign_id=crun-a') == []
            assert requests('target_id=unknown') == []
            assert requests('target_id=pc-a&target_profile=spark-gb10') == []
            assert set(api.requests()) == {rid(i) for i in range(1, 6)}
            assert api._call('GET', '/v1/requests?limit=1')['requests'] == [rid(1)]
            assert all(req_id is None for _, req_id in calls)
    finally:
        restored.close()


def test_candidate_origin_and_sealed_wave_must_agree(cluster, monkeypatch):
    manager, api, _ = cluster
    # #607 binds single candidates in origin. Simulate the worker ID index
    # after admission, without submitting an incomplete source bundle.
    candidate = package(1, PC)
    conflicting = wave_package(2, PC, 'crun-other', 'wave-1')
    for n, doc in enumerate((candidate, conflicting), 1):
        doc['origin'].update(campaign_id='crun-aaa', wave_id='wave-1', combo_id=f'combo-{n}')
        manager._bind_request_custody(rid(n), 'pc-a', doc)
    monkeypatch.setattr(manager, '_request_index', lambda tid, role: [rid(1), rid(2)] if tid == 'pc-a' else [])
    assert api._call('GET', '/v1/requests?campaign_id=crun-aaa&wave_id=wave-1') == {
        'requests': [dict(request_id=rid(1), task_id='task-1', target_id='pc-a', target_profile=PC,
                          campaign_id='crun-aaa', wave_id='wave-1')]}
    assert api._call('GET', '/v1/requests?campaign_id=crun-other') == {'requests': []}
    assert scoped_ids(api, '/v1/requests?wave_id=wave-1') == [rid(1)]


def test_queue_keeps_factory_visibility_separate_from_worker_assignment(cluster):
    _, api, _ = cluster
    for n, campaign in ((1, 'crun-aaa'), (2, 'crun-bbb')):
        api.open_request(rid(n), wave_package(n, PC, campaign, 'wave-1'))
    assert scoped_ids(api, '/v1/requests?campaign_id=crun-bbb&target_profile=bluezone-sm89') == [rid(2)]
    assert api._call('GET', '/v1/requests?target_id=pc-a') == {'requests': []}
    rsi = RemoteMailbox(api.url, token='rsi', retries=1)
    assert rsi._call('GET', '/v1/requests?campaign_id=crun-aaa') == {'requests': []}


def test_receipts_follow_campaign_without_changing_scheduler_capacity_or_custody(cluster):
    manager, api, _ = cluster
    for n, campaign in ((1, 'Muxite'), (2, 'crun-aaa'), (3, 'crun-aaa')):
        api.open_request(rid(n), wave_package(n, PC, campaign, 'wave-1'))
        api.post(rid(n), 'factory', 'request', {'package_id': f'p{n}'})
    path = '/v1/queue?campaign_id=crun-aaa&wave_id=wave-1&target_profile=bluezone-sm89'
    staged = api._call('GET', path + '&limit=1')
    assert [row['request_id'] for row in staged['deliveries']] == [rid(2)]
    assert len(staged['pending']) == 3
    manager.dispatcher.tick()
    filtered = api._call('GET', path)
    full = api.delivery_queue_snapshot()
    assert {row['request_id'] for row in filtered['deliveries']} == {rid(2), rid(3)}
    assert len(full['deliveries']) == 3
    assert filtered['pending'] == full['pending']
    assert {d['lease_owner'] for d in filtered['devices'] if d['lease_owner']} == {rid(1), rid(2)}


def test_reconciliation_restores_missing_wave_pins_without_guessing_from_task_id(cluster):
    manager, api, workers = cluster
    pkg = wave_package(1, PC, 'crun-aaa', 'wave-1')
    workers['pc-a'].open_request(rid(1), pkg)
    manager._bind_request_custody(rid(1), 'pc-a', pkg)
    for key in ('campaign_id', 'wave_id', 'target_profile'):
        manager.req_custody[rid(1)].pop(key, None)
    path = '/v1/requests?campaign_id=crun-aaa&wave_id=wave-1'
    assert api._call('GET', path) == {'requests': []}
    manager.reconcile_gateway_state()
    assert scoped_ids(api, path) == [rid(1)]


def test_runs_filter_before_public_projection_and_keep_private_instructions(cluster, monkeypatch):
    manager, api, _ = cluster
    for n, campaign, wave, profile in ((1, 'Muxite', 'wave-1', DGX), (2, 'crun-aaa', 'wave-2', PC),
                                       (3, 'crun-aaa', 'wave-3', PC)):
        manager.submit_experiment(dict(wait=False, team_id='team', idem_key=str(n), task_id=f'task-{n}',
                                       target_profile=profile, campaign_id=campaign, wave_id=wave))
    seen = []
    original = manager._public_run

    def render(record):
        seen.append(record['task_id'])
        return original(record)

    monkeypatch.setattr(manager, '_public_run', render)
    rows = api._call('GET', '/v1/runs?campaign_id=crun-aaa&target_profile=bluezone-sm89&limit=1')['runs']
    assert seen == ['task-2']
    assert len(rows) == 1 and rows[0]['task_id'] == 'task-2'
    assert (rows[0]['campaign_id'], rows[0]['wave_id'], rows[0]['target_profile']) == ('crun-aaa', 'wave-2', PC)
    assert '_instructions' not in json.dumps(rows)
    assert api._call('GET', '/v1/runs?wave_id=wave-3&task_id=task-2') == {'runs': []}
    assert len(api._call('GET', '/v1/runs')['runs']) == 3


def test_reject_ambiguous_scope_and_authenticate_first(cluster):
    _, api, _ = cluster
    for path in ('requests', 'runs', 'measurements', 'queue'):
        for query in ('campaign_id=', 'wave_id=w&wave_id=x', 'target_id=%20', 'limit=bad', 'limit=1&limit=2'):
            with pytest.raises(RemoteError) as exc:
                api._call('GET', f'/v1/{path}?{query}')
            assert exc.value.status == 400
    with pytest.raises(RemoteError) as exc:
        RemoteMailbox(api.url, token='invalid', retries=1)._call('GET', '/v1/requests?limit=bad')
    assert exc.value.status == 401
