"""V-Model L1/L2 unit & concurrency tests for #514 Multi-User Tailnet Parallel Runs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from jiuwenswarm.factory import gui_wave_executor, tla_check
from jiuwenswarm.factory.cockpit_adapters import ContinuousRunController
from jiuwenswarm.gateway.channel_manager.web.factory_cockpit_http import (
    FactoryCockpitService,
    attach_cockpit_routes,
)


# ---------------------------------------------------------------------------
# L1: Concurrency limit configuration & clamping
# ---------------------------------------------------------------------------

def test_max_concurrent_runs_default_and_clamping(monkeypatch):
    monkeypatch.delenv('FACTORY_MAX_CONCURRENT_RUNS', raising=False)
    assert ContinuousRunController.max_concurrent_runs() == 2

    monkeypatch.setenv('FACTORY_MAX_CONCURRENT_RUNS', '4')
    assert ContinuousRunController.max_concurrent_runs() == 4

    monkeypatch.setenv('FACTORY_MAX_CONCURRENT_RUNS', '1')
    assert ContinuousRunController.max_concurrent_runs() == 1

    monkeypatch.setenv('FACTORY_MAX_CONCURRENT_RUNS', '0')
    assert ContinuousRunController.max_concurrent_runs() == 1

    monkeypatch.setenv('FACTORY_MAX_CONCURRENT_RUNS', '-5')
    assert ContinuousRunController.max_concurrent_runs() == 1

    monkeypatch.setenv('FACTORY_MAX_CONCURRENT_RUNS', 'not-a-number')
    assert ContinuousRunController.max_concurrent_runs() == 2


# ---------------------------------------------------------------------------
# L2: Parallel execution (2 concurrent runs without ValueError)
# ---------------------------------------------------------------------------

def test_two_concurrent_campaigns_run_in_parallel_with_isolated_ids(monkeypatch):
    monkeypatch.setenv('FACTORY_MAX_CONCURRENT_RUNS', '2')
    both_entered = threading.Barrier(2, timeout=5.0)
    allow_finish = threading.Event()
    observed: dict[str, dict[str, Any]] = {}
    obs_lock = threading.Lock()

    def parallel_runner(camp: dict[str, Any], idx: int, spec: dict[str, Any]) -> dict[str, Any]:
        both_entered.wait()
        assert allow_finish.wait(timeout=5.0)
        cid = camp['campaign_id']
        wave = f'gui-wave-{cid}-iter{idx}'
        with obs_lock:
            observed[cid] = {'wave_id': wave, 'prompt': spec['prompt'], 'submitted_by': camp.get('submitted_by')}
        return {
            'status': 'completed',
            'wave_id': wave,
            'intent_id': f'intent-{cid}-{idx}',
            'best_candidate_id': f'winner-{cid}-{idx}',
            'best_decode_tok_s': 250.0,
        }

    ctrl = ContinuousRunController(iteration_runner=parallel_runner)
    c1 = ctrl.start_campaign({
        'prompt': 'User A optimization campaign',
        'target_profile': 'custom-target-a',
        'iterations_k': 1,
        'deliveries_per_run': 8,
        'submitted_by': 'alice@tailnet.ts.net',
    })
    c2 = ctrl.start_campaign({
        'prompt': 'User B optimization campaign',
        'target_profile': 'custom-target-b',
        'iterations_k': 1,
        'deliveries_per_run': 8,
        'submitted_by': 'bob@tailnet.ts.net',
    })

    assert c1['campaign_id'] != c2['campaign_id']
    assert c1['status'] == 'running'
    assert c2['status'] == 'running'

    # Both must be active simultaneously
    status_mid = ctrl.list_campaigns()
    assert status_mid['max_concurrent_runs'] == 2
    assert set(status_mid['active_campaign_ids']) == {c1['campaign_id'], c2['campaign_id']}
    assert status_mid['active_campaign_id'] == c2['campaign_id']
    assert status_mid['queued_campaign_ids'] == []

    allow_finish.set()
    done1 = ctrl.wait_for_campaign(c1['campaign_id'], timeout=5.0)
    done2 = ctrl.wait_for_campaign(c2['campaign_id'], timeout=5.0)

    assert done1 is not None and done1['status'] == 'completed'
    assert done2 is not None and done2['status'] == 'completed'
    assert done1['wave_id'] != done2['wave_id']
    assert observed[c1['campaign_id']]['submitted_by'] == 'alice@tailnet.ts.net'
    assert observed[c2['campaign_id']]['submitted_by'] == 'bob@tailnet.ts.net'

    status_after = ctrl.status()
    assert status_after['active_campaign_id'] is None
    assert status_after['active_campaign_ids'] == []
    assert status_after['queued_campaign_ids'] == []


# ---------------------------------------------------------------------------
# L2: FIFO queueing and automatic promotion on completion & failure
# ---------------------------------------------------------------------------

def test_third_and_fourth_campaigns_queue_and_promote_fifo(monkeypatch):
    monkeypatch.setenv('FACTORY_MAX_CONCURRENT_RUNS', '2')
    entered: dict[str, threading.Event] = {}
    release: dict[str, threading.Event] = {}
    start_order: list[str] = []
    lock = threading.Lock()

    def gated_runner(camp: dict[str, Any], idx: int, spec: dict[str, Any]) -> dict[str, Any]:
        cid = camp['campaign_id']
        with lock:
            start_order.append(cid)
            ev_enter = entered.setdefault(cid, threading.Event())
            ev_release = release.setdefault(cid, threading.Event())
        ev_enter.set()
        assert ev_release.wait(timeout=5.0)
        if spec['prompt'] == 'Campaign 2 (fails)':
            raise RuntimeError('simulated failure to verify slot release')
        return {'status': 'completed', 'best_candidate_id': f'win-{cid}-{idx}'}

    ctrl = ContinuousRunController(iteration_runner=gated_runner)
    c1 = ctrl.start_campaign({'prompt': 'Campaign 1', 'iterations_k': 1, 'deliveries_per_run': 4})
    c2 = ctrl.start_campaign({'prompt': 'Campaign 2 (fails)', 'iterations_k': 1, 'deliveries_per_run': 4})

    # Wait until both c1 and c2 are inside the runner
    for cid in (c1['campaign_id'], c2['campaign_id']):
        with lock:
            ev = entered.setdefault(cid, threading.Event())
        assert ev.wait(timeout=3.0)

    c3 = ctrl.start_campaign({'prompt': 'Campaign 3', 'iterations_k': 1, 'deliveries_per_run': 4})
    c4 = ctrl.start_campaign({'prompt': 'Campaign 4', 'iterations_k': 1, 'deliveries_per_run': 4})
    c5 = ctrl.start_campaign({'prompt': 'Campaign 5 (cancel while queued)', 'iterations_k': 2, 'deliveries_per_run': 4})

    assert c3['status'] == 'queued'
    assert c4['status'] == 'queued'
    assert c5['status'] == 'queued'

    mid = ctrl.list_campaigns()
    assert set(mid['active_campaign_ids']) == {c1['campaign_id'], c2['campaign_id']}
    assert mid['queued_campaign_ids'] == [c3['campaign_id'], c4['campaign_id'], c5['campaign_id']]

    # Stopping a queued campaign halts it immediately and removes it from queue
    stopped_c5 = ctrl.stop_after_current(c5['campaign_id'])
    assert stopped_c5['status'] == 'stopped_gracefully'
    assert all(it['status'] == 'skipped' for it in stopped_c5['iterations'])
    assert ctrl.list_campaigns()['queued_campaign_ids'] == [c3['campaign_id'], c4['campaign_id']]

    # Finish c1 -> c3 MUST be promoted FIFO while c4 remains queued
    with lock:
        ev3 = entered.setdefault(c3['campaign_id'], threading.Event())
        release.setdefault(c1['campaign_id'], threading.Event()).set()
    assert ev3.wait(timeout=3.0)
    after_c1 = ctrl.list_campaigns()
    assert c3['campaign_id'] in after_c1['active_campaign_ids']
    assert after_c1['queued_campaign_ids'] == [c4['campaign_id']]

    # Fail c2 -> c4 MUST also be promoted FIFO when a slot fails
    with lock:
        ev4 = entered.setdefault(c4['campaign_id'], threading.Event())
        release.setdefault(c2['campaign_id'], threading.Event()).set()
    assert ev4.wait(timeout=3.0)
    assert ctrl.list_campaigns()['queued_campaign_ids'] == []

    # Release c3 and c4
    with lock:
        release.setdefault(c3['campaign_id'], threading.Event()).set()
        release.setdefault(c4['campaign_id'], threading.Event()).set()

    done1 = ctrl.wait_for_campaign(c1['campaign_id'], timeout=5.0)
    done2 = ctrl.wait_for_campaign(c2['campaign_id'], timeout=5.0)
    done3 = ctrl.wait_for_campaign(c3['campaign_id'], timeout=5.0)
    done4 = ctrl.wait_for_campaign(c4['campaign_id'], timeout=5.0)

    assert done1['status'] == 'completed'
    assert done2['status'] == 'failed'
    assert done3['status'] == 'completed'
    assert done4['status'] == 'completed'
    assert start_order.index(c3['campaign_id']) < start_order.index(c4['campaign_id'])
    assert c5['campaign_id'] not in start_order


# ---------------------------------------------------------------------------
# L2: Frozen model_snapshot isolation across concurrent users & routing edits
# ---------------------------------------------------------------------------

def test_model_snapshot_frozen_at_submit_time_across_routing_changes(tmp_path: Path, monkeypatch):
    pool_root = tmp_path / 'model-pool'
    pool_root.mkdir(parents=True)
    routing_path = pool_root / 'routing.json'
    monkeypatch.setenv('FACTORY_MODEL_POOL_ROOT', str(pool_root))
    monkeypatch.setenv('FACTORY_MAX_CONCURRENT_RUNS', '2')
    monkeypatch.setenv('FACTORY_ACTOR_MODEL', 'env-fallback-model')
    monkeypatch.setenv('FACTORY_CUSTOM_MODEL', 'custom-env-v1')

    # Initial routing for Campaign 1 (arbitrary provider/model strings — zero hardcoding)
    routing_path.write_text(
        json.dumps({
            'default_model': 'provider-alpha/model-v1',
            'role_models': {
                'planner': 'provider-alpha/planner-v1',
                'reviewer': 'provider-alpha/reviewer-v1',
            },
        }),
        encoding='utf-8',
    )

    c1_iter1_entered = threading.Event()
    allow_c1_continue = threading.Event()
    seen_snapshots: dict[tuple[str, int], dict[str, Any]] = {}

    def snapshot_runner(camp: dict[str, Any], idx: int, spec: dict[str, Any]) -> dict[str, Any]:
        cid = camp['campaign_id']
        seen_snapshots[(cid, idx)] = spec['model_snapshot']
        if spec['prompt'] == 'Campaign A' and idx == 1:
            c1_iter1_entered.set()
            assert allow_c1_continue.wait(timeout=5.0)
        return {'status': 'completed'}

    ctrl = ContinuousRunController(iteration_runner=snapshot_runner)
    c1 = ctrl.start_campaign({'prompt': 'Campaign A', 'iterations_k': 2, 'deliveries_per_run': 4})
    assert c1_iter1_entered.wait(timeout=3.0)

    # Another Tailnet user changes Model Settings (routing.json + env) while Campaign A is in-flight
    routing_path.write_text(
        json.dumps({
            'default_model': 'provider-beta/model-v2',
            'role_models': {
                'planner': 'provider-beta/planner-v2',
                'actor': 'provider-beta/actor-v2',
            },
        }),
        encoding='utf-8',
    )
    monkeypatch.setenv('FACTORY_PLANNER_MODEL', 'provider-beta/planner-v2')
    monkeypatch.setenv('FACTORY_CUSTOM_MODEL', 'custom-env-v2')

    c2 = ctrl.start_campaign({'prompt': 'Campaign B', 'iterations_k': 1, 'deliveries_per_run': 4})
    allow_c1_continue.set()

    done1 = ctrl.wait_for_campaign(c1['campaign_id'], timeout=5.0)
    done2 = ctrl.wait_for_campaign(c2['campaign_id'], timeout=5.0)
    assert done1['status'] == 'completed'
    assert done2['status'] == 'completed'

    # Campaign A kept its frozen snapshot on BOTH iter 1 and iter 2
    for iter_idx in (1, 2):
        snap1 = seen_snapshots[(c1['campaign_id'], iter_idx)]
        assert snap1['default_model'] == 'provider-alpha/model-v1'
        assert snap1['env']['FACTORY_PLANNER_MODEL'] == 'provider-alpha/planner-v1'
        assert snap1['env']['FACTORY_REVIEW_MODEL'] == 'provider-alpha/reviewer-v1'
        assert snap1['env']['FACTORY_ACTOR_MODEL'] == 'provider-alpha/model-v1'
        assert snap1['env']['FACTORY_CUSTOM_MODEL'] == 'custom-env-v1'

    # Campaign B picked up the new routing
    snap2 = seen_snapshots[(c2['campaign_id'], 1)]
    assert snap2['default_model'] == 'provider-beta/model-v2'
    assert snap2['env']['FACTORY_PLANNER_MODEL'] == 'provider-beta/planner-v2'
    assert snap2['env']['FACTORY_ACTOR_MODEL'] == 'provider-beta/actor-v2'
    assert snap2['env']['FACTORY_CUSTOM_MODEL'] == 'custom-env-v2'

    # Worker env builder honors Campaign A's frozen snapshot despite live routing.json & os.environ changes
    worker_env_a = gui_wave_executor._worker_environment(model_snapshot=done1['model_snapshot'])
    assert worker_env_a['FACTORY_PLANNER_MODEL'] == 'provider-alpha/planner-v1'
    assert worker_env_a['FACTORY_ACTOR_MODEL'] == 'provider-alpha/model-v1'
    assert worker_env_a['FACTORY_REVIEW_MODEL'] == 'provider-alpha/reviewer-v1'


# ---------------------------------------------------------------------------
# L2: HTTP submitted_by propagation (Tailscale-User-Login / X-Forwarded-User / payload)
# ---------------------------------------------------------------------------

def test_http_submitted_by_headers_and_list_campaigns_fields(tmp_path: Path, monkeypatch):
    monkeypatch.setenv('FACTORY_MAX_CONCURRENT_RUNS', '2')

    ctrl = ContinuousRunController(iteration_runner=lambda _c, _i, _s: {'status': 'completed'})
    svc = FactoryCockpitService()
    svc.continuous_controller = ctrl
    svc.aggregator.continuous = ctrl
    app = FastAPI()
    attach_cockpit_routes(app, service=svc)
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))

    # 1. Tailscale-User-Login header populates submitted_by
    r1 = client.post(
        '/api/factory/cockpit/continuous-runs',
        json={'prompt': 'Tailnet user run', 'iterations_k': 1, 'deliveries_per_run': 4},
        headers={'Tailscale-User-Login': 'alice@example.ts.net'},
    )
    assert r1.status_code == 200, r1.text
    assert r1.json()['submitted_by'] == 'alice@example.ts.net'
    assert 'model_snapshot' in r1.json()
    ctrl.wait_for_campaign(r1.json()['campaign_id'], timeout=5.0)

    # 2. X-Forwarded-User fallback when Tailscale-User-Login is absent
    r2 = client.post(
        '/api/factory/cockpit/continuous-runs',
        json={'prompt': 'Forwarded user run', 'iterations_k': 1, 'deliveries_per_run': 4},
        headers={'X-Forwarded-User': 'bob@corp.internal'},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()['submitted_by'] == 'bob@corp.internal'
    ctrl.wait_for_campaign(r2.json()['campaign_id'], timeout=5.0)

    # 3. Explicit payload submitted_by wins over header
    r3 = client.post(
        '/api/factory/cockpit/continuous-runs',
        json={
            'prompt': 'Explicit user run',
            'iterations_k': 1,
            'deliveries_per_run': 4,
            'submitted_by': 'explicit-operator',
        },
        headers={'Tailscale-User-Login': 'ignored@example.ts.net'},
    )
    assert r3.status_code == 200, r3.text
    assert r3.json()['submitted_by'] == 'explicit-operator'
    ctrl.wait_for_campaign(r3.json()['campaign_id'], timeout=5.0)

    # 4. GET /continuous-runs returns both backwards-compatible and new multi-user fields
    listing = client.get('/api/factory/cockpit/continuous-runs')
    assert listing.status_code == 200
    body = listing.json()
    assert 'active_campaign_id' in body
    assert 'active_campaign_ids' in body
    assert 'queued_campaign_ids' in body
    assert body['max_concurrent_runs'] == 2
    assert len(body['campaigns']) == 3


# ---------------------------------------------------------------------------
# L1/L2: Concurrent tla_check invocations use distinct -Djava.io.tmpdir
# ---------------------------------------------------------------------------

def test_concurrent_tla_check_invocations_use_distinct_java_tmpdir(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(tla_check, 'tools', lambda: ('/fake/java', tmp_path / 'tla2tools.jar'))
    barrier = threading.Barrier(2, timeout=5.0)
    captured_tmpdirs: list[str] = []
    cap_lock = threading.Lock()

    def fake_subprocess_run(cmd, **_kwargs):
        tmpdir_args = [arg for arg in cmd if isinstance(arg, str) and arg.startswith('-Djava.io.tmpdir=')]
        assert len(tmpdir_args) == 1, f'Expected -Djava.io.tmpdir in TLC command: {cmd}'
        tmpdir_path = Path(tmpdir_args[0].split('=', 1)[1])
        assert tmpdir_path.is_dir(), f'Isolated tmpdir must exist during TLC run: {tmpdir_path}'
        assert cmd.index(tmpdir_args[0]) < cmd.index('-cp')
        with cap_lock:
            captured_tmpdirs.append(str(tmpdir_path))
        # Synchronize both threads so both tempdirs exist concurrently
        barrier.wait()
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=tla_check._TLC_SUCCESS + '\n',
            stderr='',
        )

    monkeypatch.setattr(tla_check.subprocess, 'run', fake_subprocess_run)

    dir_a = tmp_path / 'run-a'
    dir_b = tmp_path / 'run-b'
    dir_a.mkdir()
    dir_b.mkdir()
    results: list[tuple[str, bool, float]] = []
    errors: list[BaseException] = []

    def worker(d: Path):
        try:
            results.append(tla_check.run_tlc(d, 'safety', module='Plan.tla', timeout=10))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(dir_a,))
    t2 = threading.Thread(target=worker, args=(dir_b,))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert not errors, f'Unexpected errors in concurrent run_tlc: {errors}'
    assert len(results) == 2
    assert len(captured_tmpdirs) == 2
    assert captured_tmpdirs[0] != captured_tmpdirs[1]
    # TemporaryDirectory cleans up after each run finishes
    assert not Path(captured_tmpdirs[0]).exists()
    assert not Path(captured_tmpdirs[1]).exists()


# ---------------------------------------------------------------------------
# L2: Per-wave lock allows 2 distinct waves concurrently while blocking duplicates
# ---------------------------------------------------------------------------

@pytest.mark.skipif(os.name == 'nt', reason='WaveExecutor.run requires POSIX fcntl')
def test_per_wave_lock_allows_two_distinct_waves_in_parallel(tmp_path: Path, monkeypatch):
    monkeypatch.setenv('FACTORY_CONTINUOUS_WAVE_TIMEOUT_S', '15')
    release = tmp_path / 'release'
    worker_script = tmp_path / 'parallel_wave_worker.py'
    worker_script.write_text(
        """
import json, sys, time
from pathlib import Path

release_path, request_path, output_path = sys.argv[1:]
spec = json.loads(Path(request_path).read_text())
wave = spec['wave_id']
root = Path(output_path).parent
(root / 'ready').touch()
deadline = time.monotonic() + 10.0
while not Path(release_path).exists() and time.monotonic() < deadline:
    time.sleep(0.02)
winner = {'id': wave + '-1', 'decode_tok_s': 300}
pair = [dict(gpu=g, parity=True, decode_tok_s=300) for g in ('a', 'b')]
row = dict(winner, parity=True, stage1_ok=True, gpu_results={'tier1': pair, 'tier2': pair})
(root / (wave + '-leaderboard.json')).write_text(json.dumps({'campaign_id': wave, 'results': [row]}))
handoff = {
    'schema': 'factory.wave-handoff/1',
    'campaign_id': wave,
    'target_profile': spec['target_profile'],
    'deliveries': [{'combo_id': winner['id']}],
}
(root / 'wave-handoff.json').write_text(json.dumps(handoff))
Path(output_path).write_text(json.dumps({'status': 'completed', 'wave_id': wave, 'winner': winner}))
""",
        encoding='utf-8',
    )

    executor = gui_wave_executor.WaveExecutor(tmp_path)
    command = [sys.executable, str(worker_script), str(release)]

    def make_campaign(cid: str) -> dict[str, Any]:
        return {
            'campaign_id': cid,
            'target_profile': 'bluezone-sm89',
            'prompt': f'Parallel wave {cid}',
            'iterations_k': 1,
            'deliveries_per_run': 4,
        }

    def make_spec(cid: str) -> dict[str, Any]:
        return {
            'prompt': f'Parallel wave {cid}',
            'target_profile': 'bluezone-sm89',
            'deliveries_per_run': 4,
            'parent_winner': None,
        }

    cid_a = 'crun-aaaaaaaaaaaa'
    cid_b = 'crun-bbbbbbbbbbbb'
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, BaseException] = {}

    def run_wave(cid: str):
        try:
            results[cid] = executor.run(make_campaign(cid), 1, make_spec(cid), command)
        except BaseException as exc:  # noqa: BLE001
            errors[cid] = exc

    t1 = threading.Thread(target=run_wave, args=(cid_a,))
    t2 = threading.Thread(target=run_wave, args=(cid_b,))
    t1.start()
    t2.start()

    ready_a = tmp_path / gui_wave_executor.wave_id(cid_a, 1) / 'ready'
    ready_b = tmp_path / gui_wave_executor.wave_id(cid_b, 1) / 'ready'
    deadline = time.monotonic() + 8.0
    while (not ready_a.exists() or not ready_b.exists()) and time.monotonic() < deadline:
        time.sleep(0.02)

    try:
        assert ready_a.exists() and ready_b.exists(), f'Both distinct waves must enter concurrently; errors={errors}'
        # Same wave must still be blocked by its per-wave lock
        with pytest.raises(RuntimeError, match='Another Cockpit worker owns the wave lab'):
            executor.run(make_campaign(cid_a), 1, make_spec(cid_a), command)
    finally:
        release.touch()
        t1.join(timeout=10)
        t2.join(timeout=10)

    assert not errors, f'Unexpected errors in parallel distinct waves: {errors}'
    assert results[cid_a]['status'] == 'completed'
    assert results[cid_b]['status'] == 'completed'
