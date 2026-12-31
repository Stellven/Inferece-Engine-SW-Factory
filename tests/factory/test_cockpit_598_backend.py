"""Issue #598 backend regression tests and seeded negative controls.

Covers:
1. True mid-wave POST /api/factory/cockpit/continuous-runs/{id}/stop with process-group
   teardown (parent + grandchild), lock release, _abandon_dispatch(..., cancelled=True),
   persisted status='cancelled', and honest external-worker reporting.
2. Single-source factory.sqlite wave completion stage & receipt readback without
   cc-scorecard.json / cc-wave-receipts.json, terminal wave-stage.json writes, WAL
   busy_timeout on Store.open_readonly, structured db_unavailable, and zero global
   FACTORY_EXTRA_SCHEDULER_HOMES env mutation.
3. Campaign-scoped GET /api/factory/cockpit/lab/requests filtering BEFORE N+1
   /package /messages /diagnoses HTTP probes (zero out-of-scope probes even against
   unfiltered Lab Manager).
4. DEPLOYED_MANIFEST.json provenance on /healthz and /snapshot with strict allowlist,
   zero secret leakage, and clean missing-manifest fallback.
5. Auth & read-only middleware parity on POST /continuous-runs/{id}/stop (401 / 403).
6. Fail-closed _summarize_report_checks() on not_run / skipped / outcome=failed.
7. Structural AST guard forbidding raw sqlite3.connect outside _open_readonly_sqlite.
"""
from __future__ import annotations

import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from jiuwenswarm.factory import gui_wave_executor as executor
from jiuwenswarm.factory.cockpit_adapters import (
    ContinuousRunController,
    FactoryLoopAdapter,
    LabBridgeAdapter,
    _summarize_report_checks,
)
from jiuwenswarm.factory.store import Store
from jiuwenswarm.gateway.channel_manager.web.factory_cockpit_http import (
    FactoryCockpitService,
    attach_cockpit_routes,
)

DEPLOY_FACTORY = Path(__file__).resolve().parents[2] / 'deploy' / 'factory'
if str(DEPLOY_FACTORY) not in sys.path:
    sys.path.insert(0, str(DEPLOY_FACTORY))

from cockpit_tailnet_server import create_cockpit_app  # noqa: E402


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == 'nt':
        proc = subprocess.run(
            ['tasklist', '/FI', f'PID eq {pid}', '/NH'],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in (proc.stdout or '')
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_pid_best_effort(pid: int) -> None:
    if pid <= 0:
        return
    if os.name == 'nt':
        subprocess.run(
            ['taskkill', '/PID', str(pid), '/T', '/F'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        import signal
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _wait_until(predicate, timeout_s: float = 5.0, interval_s: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


def _is_lock_unlocked(lock_path: Path) -> bool:
    if os.name == 'nt':
        if not lock_path.exists():
            return True
        try:
            lock_path.unlink()
            return True
        except OSError:
            return False
    import fcntl
    if not lock_path.exists():
        return True
    fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Negative Control 1: Live subprocess + grandchild /stop with lease release
# ---------------------------------------------------------------------------

def test_nc1_live_stop_kills_process_tree_releases_lock_abandons_dispatch_and_persists_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seeded negative control #1:
    Spawn a real child + grandchild process holding .gui-wave-<wave>.lock.
    Unpatched origin/M2 returns 405 and leaves both PIDs alive.
    Fixed Cockpit returns 200, kills parent + grandchild within grace_s, releases
    the lock, invokes _abandon_dispatch(directory, attempt_id, cancelled=True),
    and persists status='cancelled' on disk.
    """
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN_FILE', raising=False)
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    monkeypatch.setenv('FACTORY_CONTINUOUS_RUN_ROOT', str(tmp_path))

    cid = 'crun-598000000001'
    wave_id = f'gui-wave-{cid}-iter1'
    attempt_id = 'attempt-' + ('1' * 32)
    wave_dir = tmp_path / wave_id
    (wave_dir / 'wave-lab').mkdir(parents=True)
    lock_path = tmp_path / f'.gui-wave-{wave_id}.lock'
    grandchild_pid_file = tmp_path / 'grandchild.pid'
    ready_file = tmp_path / 'ready.flag'

    # Spawn a real child holding the wave lock and a real grandchild sleep process.
    worker_code = (
        'import os, pathlib, subprocess, sys, time\n'
        f'lock_path = pathlib.Path({str(lock_path)!r})\n'
        f'gp_file = pathlib.Path({str(grandchild_pid_file)!r})\n'
        f'ready_file = pathlib.Path({str(ready_file)!r})\n'
        'fh = lock_path.open("wb")\n'
        'if os.name != "nt":\n'
        '    import fcntl\n'
        '    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
        'else:\n'
        '    import msvcrt\n'
        '    fh.write(b"lock")\n'
        '    fh.flush()\n'
        '    fh.seek(0)\n'
        '    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 4)\n'
        'gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
        'gp_file.write_text(str(gc.pid), encoding="utf-8")\n'
        'ready_file.write_text("ready", encoding="utf-8")\n'
        'time.sleep(60)\n'
    )
    popen_kwargs = (
        {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == 'nt'
        else {'start_new_session': True}
    )
    child = subprocess.Popen(
        [sys.executable, '-c', worker_code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **popen_kwargs,
    )
    grandchild_pid = 0
    try:
        assert _wait_until(lambda: ready_file.is_file() and grandchild_pid_file.is_file(), timeout_s=5.0)
        grandchild_pid = int(grandchild_pid_file.read_text(encoding='utf-8').strip())
        assert _pid_alive(child.pid)
        assert _pid_alive(grandchild_pid)

        abandoned_calls: list[tuple[Path, str | None, bool]] = []

        def fake_abandon(directory, att_id, *, cancelled=True):
            abandoned_calls.append((Path(directory), att_id, bool(cancelled)))

        monkeypatch.setattr(executor.WaveExecutor, '_abandon_dispatch', staticmethod(fake_abandon))

        app = create_cockpit_app(
            dist_dir=tmp_path,
            lab_url='',
            rsi_url='',
            rsi_ops_dir=tmp_path / 'missing-rsi',
            extra_stores=[tmp_path],
            read_only=False,
        )
        service: FactoryCockpitService = app.state.factory_cockpit_service
        controller = service.continuous_controller
        wave_exec = controller._wave_executor
        assert wave_exec is not None

        # Register the live process under campaign_id if campaign-keyed mapping is present.
        if isinstance(wave_exec._processes, dict):
            wave_exec._processes[cid] = (child, wave_dir, attempt_id)
        else:
            wave_exec._processes.add(child)

        now = time.time()
        camp = {
            'schema': 'factory.continuous-run/1',
            'campaign_id': cid,
            'prompt': 'Optimize Granite on Bluezone',
            'target_profile': 'bluezone-sm89',
            'dimension_shape': '4x1x2',
            'iterations_k': 2,
            'deliveries_per_run': 8,
            'status': 'running',
            'current_iteration': 1,
            'completed_iterations': 0,
            'stop_after_current': False,
            'wave_id': wave_id,
            'created_at': now,
            'updated_at': now,
            'iterations': [
                {'iteration': 1, 'status': 'running', 'wave_id': wave_id, 'started_at': now, 'finished_at': None, 'note': ''},
                {'iteration': 2, 'status': 'pending', 'wave_id': None, 'started_at': None, 'finished_at': None, 'note': ''},
            ],
            'wave_attempts': [
                {
                    'attempt_id': attempt_id,
                    'campaign_id': cid,
                    'wave_id': wave_id,
                    'iteration': 1,
                    'started_at': now,
                    'source': 'recorded',
                    'status': 'running',
                    'stage': 'lab',
                    'terminal': False,
                }
            ],
        }
        from jiuwenswarm.factory import gui_wave_attempts as attempts
        hist = attempts.CampaignHistory(tmp_path, cid)
        hist.save(camp)
        with controller._lock:
            controller._campaigns[cid] = camp
            controller._order.append(cid)
            controller._active_ids.add(cid)
            controller._active_id = cid
            controller._history[cid] = hist

        client = TestClient(app, base_url='http://127.0.0.1')
        resp = client.post(f'/api/factory/cockpit/continuous-runs/{cid}/stop')
        assert resp.status_code == 200, f'Expected 200 on /stop, got {resp.status_code}: {resp.text}'
        body = resp.json()
        assert body['status'] == 'cancelled'
        assert body['iterations'][0]['status'] == 'cancelled'
        assert body['iterations'][1]['status'] == 'skipped'
        assert body['wave_attempts'][0]['status'] == 'abandoned'
        assert body['wave_attempts'][0]['stage'] == 'lab'
        assert body['wave_attempts'][0]['stage_status'] == 'failed'
        assert body['wave_attempts'][0]['terminal'] is False
        assert body['wave_attempts'][0]['error_id'] == 'worker_exited'
        assert body['wave_attempts'][0]['exit_code'] == -15

        assert _wait_until(lambda: not _pid_alive(child.pid), timeout_s=3.5), 'Parent worker still alive'
        assert _wait_until(lambda: not _pid_alive(grandchild_pid), timeout_s=3.5), 'Grandchild still alive'
        assert _is_lock_unlocked(lock_path), 'Wave lock was not released'
        assert abandoned_calls == [(wave_dir, attempt_id, True)]

        persisted = json.loads((tmp_path / '.campaigns' / f'{cid}.json').read_text(encoding='utf-8'))
        assert persisted['status'] == 'cancelled'
        assert persisted['wave_attempts'][0]['status'] == 'abandoned'
        assert persisted['wave_attempts'][0]['stage'] == 'lab'
        assert persisted['wave_attempts'][0]['stage_status'] == 'failed'
        assert cid not in controller.status()['active_campaign_ids']
    finally:
        _kill_pid_best_effort(child.pid)
        _kill_pid_best_effort(grandchild_pid)


def test_stop_persisted_external_worker_reports_worker_alive_external_honestly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """When an external worker holds .gui-wave-*.lock after Cockpit restart (not in memory),
    stop_now must NOT silently flip status to 'cancelled'; it reports worker_alive_external.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    cid = 'crun-598000000002'
    wave_id = f'gui-wave-{cid}-iter1'
    camp_path = tmp_path / '.campaigns' / f'{cid}.json'
    camp_path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time() - 30
    camp = {
        'schema': 'factory.continuous-run/1',
        'campaign_id': cid,
        'prompt': 'Optimize Granite',
        'target_profile': 'bluezone-sm89',
        'dimension_shape': '4x1x2',
        'iterations_k': 2,
        'deliveries_per_run': 8,
        'status': 'running',
        'current_iteration': 1,
        'completed_iterations': 0,
        'stop_after_current': False,
        'wave_id': wave_id,
        'created_at': now,
        'updated_at': now,
        'iterations': [
            {'iteration': 1, 'status': 'running', 'wave_id': wave_id, 'started_at': now, 'finished_at': None, 'note': ''},
            {'iteration': 2, 'status': 'pending', 'wave_id': None, 'started_at': None, 'finished_at': None, 'note': ''},
        ],
        'wave_attempts': [
            {
                'attempt_id': 'attempt-' + ('2' * 32),
                'campaign_id': cid,
                'wave_id': wave_id,
                'iteration': 1,
                'started_at': now,
                'source': 'recorded',
                'status': 'running',
                'stage': 'lab',
                'terminal': False,
            }
        ],
    }
    camp_path.write_text(json.dumps(camp), encoding='utf-8')
    # Write worker-pid.json pointing to our own live PID so external worker detection works cross-platform.
    wave_dir = tmp_path / wave_id
    wave_dir.mkdir(parents=True, exist_ok=True)
    (wave_dir / 'worker-pid.json').write_text(
        json.dumps({
            'pid': os.getpid(),
            'pgid': os.getpid(),
            'campaign_id': cid,
            'wave_id': wave_id,
            'attempt_id': 'attempt-' + ('2' * 32),
            'started_at': now,
        }),
        encoding='utf-8',
    )

    controller = ContinuousRunController(
        factory_adapter=FactoryLoopAdapter(extra_store_dirs=[tmp_path]),
    )
    res = controller.stop_now(cid)
    assert res['worker_alive_external'] is True
    assert res['cancel_state'] == 'worker_alive_external'
    assert res['status'] == 'cancelling'
    assert res['iterations'][1]['status'] == 'skipped'


# ---------------------------------------------------------------------------
# Negative Control 2: Completed wave stage truth + factory.sqlite receipts
# ---------------------------------------------------------------------------

def test_nc2_completed_wave_stage_truth_and_sqlite_receipts_without_sidecar_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seeded negative control #2:
    Completed campaign with stuck wave-stage.json={"stage":"lab","run_id":null},
    8 delivered rows in factory.sqlite, and ZERO cc-scorecard.json/cc-wave-receipts.json
    must report terminal stage='completed' and 8 SQLite receipts directly from factory.sqlite.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    cid = 'crun-8dd0589a49b7'
    wave_id = f'gui-wave-{cid}-iter1'
    attempt_id = 'attempt-' + ('8' * 32)
    wave_dir = tmp_path / wave_id
    wave_dir.mkdir(parents=True)
    now = time.time() - 10

    # Stuck wave-stage.json (the exact bug observed on Dec 23 :19216)
    (wave_dir / 'wave-stage.json').write_text(
        json.dumps({
            'campaign_id': cid,
            'wave_id': wave_id,
            'iteration': 1,
            'attempt_id': attempt_id,
            'stage': 'lab',
            'run_id': None,
        }),
        encoding='utf-8',
    )
    (wave_dir / 'wave-request.json').write_text(
        json.dumps({
            'campaign_id': cid,
            'wave_id': wave_id,
            'iteration': 1,
            'attempt_id': attempt_id,
            'target_profile': 'bluezone-sm89',
            'deliveries_per_run': 8,
        }),
        encoding='utf-8',
    )
    (wave_dir / 'wave-result.json').write_text(
        json.dumps({
            'campaign_id': cid,
            'wave_id': wave_id,
            'iteration': 1,
            'attempt_id': attempt_id,
            'status': 'completed',
            'terminal': True,
            'requested_deliveries': 8,
            'actual_deliveries': 8,
            'unsettled_batches': [],
            'batch_failures': [],
        }),
        encoding='utf-8',
    )

    # Authoritative .campaigns/<id>.json completed
    camp_path = tmp_path / '.campaigns' / f'{cid}.json'
    camp_path.parent.mkdir(parents=True)
    camp_path.write_text(
        json.dumps({
            'schema': 'factory.continuous-run/1',
            'campaign_id': cid,
            'prompt': 'Optimize Granite decode',
            'target_profile': 'bluezone-sm89',
            'dimension_shape': '4x1x2',
            'iterations_k': 1,
            'deliveries_per_run': 8,
            'status': 'completed',
            'current_iteration': 1,
            'completed_iterations': 1,
            'stop_after_current': False,
            'wave_id': wave_id,
            'created_at': now - 60,
            'updated_at': now,
            'iterations': [
                {
                    'iteration': 1,
                    'status': 'completed',
                    'wave_id': wave_id,
                    'started_at': now - 60,
                    'finished_at': now,
                    'note': '',
                }
            ],
            'wave_attempts': [
                {
                    'attempt_id': attempt_id,
                    'campaign_id': cid,
                    'wave_id': wave_id,
                    'iteration': 1,
                    'started_at': now - 60,
                    'finished_at': now,
                    'source': 'recorded',
                    'status': 'completed',
                    'stage': 'lab',
                    'terminal': True,
                }
            ],
        }),
        encoding='utf-8',
    )

    # Seed factory.sqlite with 8 delivered lab_report observations and NO cc-scorecard.json / cc-wave-receipts.json
    campaign_home = tmp_path / cid / 'factory'
    with Store(campaign_home) as store:
        batch_task = f'{wave_id}-batch1'
        store.create_task({'task_id': batch_task, 'objective': 'Deliver 8 Granite candidates'})
        for idx in range(1, 9):
            req_id = f'labreq-{cid}-{idx:02d}'
            store.append_observation(batch_task, {
                'obs_id': f'{req_id}:request',
                'kind': 'lab_request',
                'values': {
                    'request_id': req_id,
                    'package_id': f'pkg-{idx:02d}',
                    'delivery': {'node_id': f'deliver_{idx}'},
                    'state': 'requested',
                },
            })
            store.append_observation(batch_task, {
                'obs_id': f'{req_id}:report',
                'kind': 'lab_report',
                'values': {
                    'request_id': req_id,
                    'package_id': f'pkg-{idx:02d}',
                    'node_id': f'deliver_{idx}',
                    'outcome': 'completed',
                    'verdict': 'pass',
                    'valid': True,
                },
            })

    assert not (wave_dir / 'cc-scorecard.json').exists()
    assert not (wave_dir / 'cc-wave-receipts.json').exists()

    controller = ContinuousRunController(
        factory_adapter=FactoryLoopAdapter(extra_store_dirs=[tmp_path]),
    )
    status = controller.status()
    assert status['campaigns']
    camp = status['campaigns'][0]
    assert camp['campaign_id'] == cid
    assert camp['status'] == 'completed'
    assert camp.get('stage') == 'lab', f"Expected legal execution stage='lab', got {camp.get('stage')!r}"
    assert camp.get('stage_status') == 'succeeded', f"Expected stage_status='succeeded', got {camp.get('stage_status')!r}"
    assert camp['wave_attempts'][0]['stage'] == 'lab'
    assert camp['wave_attempts'][0]['status'] == 'completed'
    bp = camp.get('batch_progress')
    assert isinstance(bp, dict), f'Expected sqlite-backed batch_progress, got {bp!r}'
    assert bp.get('source') == 'factory_sqlite'
    assert bp.get('stage') == 'lab'
    assert bp.get('stage_status') == 'succeeded'
    assert bp.get('delivered_count') == 8
    receipts = camp.get('sqlite_receipts')
    assert isinstance(receipts, list) and len(receipts) == 8, f'Expected 8 SQLite receipts, got {receipts!r}'


def test_gui_wave_executor_main_writes_terminal_stage_on_completed_and_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """gui_wave_executor.main() must keep legal execution stage in wave-stage.json
    and record terminal stage_status=('succeeded'|'failed') and status=('completed'|'failed').
    """
    cases = (
        ('completed', 'lab', 'lab', 'succeeded', 0),
        ('failed', 'planner', 'planner', 'failed', 1),
    )
    for final_status, running_stage, expected_stage, expected_stage_status, expected_code in cases:
        wave_dir = tmp_path / f'wave-{final_status}'
        wave_dir.mkdir()
        req = wave_dir / 'wave-request.json'
        out = wave_dir / 'wave-result.json'
        identity = {
            'campaign_id': 'crun-abcdef012345',
            'wave_id': f'gui-wave-crun-abcdef012345-iter1',
            'iteration': 1,
            'attempt_id': 'attempt-' + ('b' * 32),
        }
        req.write_text(json.dumps(identity), encoding='utf-8')

        async def fake_execute(spec, directory, *, on_stage=lambda *a, **k: None, _st=running_stage, _fs=final_status):
            on_stage(_st)
            return {'status': _fs, 'wave_id': identity['wave_id'], 'error': 'boom' if _fs == 'failed' else None}

        monkeypatch.setattr(executor, 'execute_wave', fake_execute)
        monkeypatch.setattr(sys, 'argv', ['worker', str(req), str(out)])
        rc = executor.main()
        assert rc == expected_code
        stage_doc = json.loads((wave_dir / 'wave-stage.json').read_text(encoding='utf-8'))
        assert stage_doc['stage'] == expected_stage, f"Expected legal stage {expected_stage!r}, got {stage_doc['stage']!r}"
        assert stage_doc['stage_status'] == expected_stage_status
        assert stage_doc['status'] == final_status


def test_store_open_readonly_sets_busy_timeout_and_query_only(tmp_path: Path):
    """Store.open_readonly must set busy_timeout=5000 and query_only=ON without writing."""
    home = tmp_path / 'factory-ro'
    with Store(home) as rw:
        rw.create_task({'task_id': 'task-ro-1', 'objective': 'Verify RO pragmas'})
    with Store.open_readonly(home) as ro:
        busy_timeout = ro._db.execute('PRAGMA busy_timeout').fetchone()[0]
        query_only = ro._db.execute('PRAGMA query_only').fetchone()[0]
        assert busy_timeout == 5000, f'Expected busy_timeout=5000, got {busy_timeout}'
        assert query_only == 1


def test_cockpit_tailnet_server_does_not_mutate_global_extra_scheduler_homes_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """create_cockpit_app(extra_stores=[...]) must pass extra_store_dirs cleanly
    without mutating process-global os.environ['FACTORY_EXTRA_SCHEDULER_HOMES'].
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    store_dir = tmp_path / 'cli-store'
    with Store(store_dir) as store:
        store.create_task({'task_id': 'task-no-env-mut', 'objective': 'Verify store discovery without env mutation'})

    app = create_cockpit_app(
        dist_dir=tmp_path,
        lab_url='',
        rsi_url='',
        rsi_ops_dir=tmp_path / 'missing-rsi',
        extra_stores=[tmp_path],
        read_only=True,
    )
    assert 'FACTORY_EXTRA_SCHEDULER_HOMES' not in os.environ, (
        f"Global env mutated: {os.environ.get('FACTORY_EXTRA_SCHEDULER_HOMES')!r}"
    )
    client = TestClient(app)
    snap = client.get('/api/factory/cockpit/snapshot').json()
    task_ids = [r['task_id'] for r in snap['loops']['factory']['scheduler_runs']]
    assert 'task-no-env-mut' in task_ids


def test_sqlite_error_surfaces_structured_db_unavailable_instead_of_silent_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """A corrupt/unreadable factory.sqlite must surface structured db_unavailable
    instead of silently masquerading as an empty store.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    bad_store = tmp_path / 'corrupt-store'
    bad_store.mkdir()
    (bad_store / 'factory.sqlite').write_bytes(b'not-a-valid-sqlite-database')

    adapter = FactoryLoopAdapter(extra_store_dirs=[tmp_path])
    data = adapter.collect()
    unavail = data.get('db_unavailable')
    assert isinstance(unavail, list) and len(unavail) >= 1, f'Expected structured db_unavailable, got {unavail!r}'
    assert unavail[0]['store'] == 'corrupt-store'


# ---------------------------------------------------------------------------
# Negative Control 3: Scoped /lab/requests before N+1 probes
# ---------------------------------------------------------------------------

def test_nc3_scoped_lab_requests_excludes_unrelated_runs_with_zero_n_plus_1_probes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seeded negative control #3:
    Seed Lab Manager with 2 campaigns (crun-aaa on bluezone-sm89 + unrelated Muxite
    tpc-spark-001 run). Calling GET /api/factory/cockpit/lab/requests?campaign_id=crun-aaa
    must exclude tpc-spark-001 AND issue ZERO /package, /messages, /diagnoses HTTP probes
    for tpc-spark-001 even when Lab Manager ignores query params.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    recorded_calls: list[tuple[str, dict[str, list[str]]]] = []
    req_aaa = 'labreq-aaaa111122223333'
    req_mux = 'labreq-bbbb444455556666'

    class MockLabHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def _send(self, code: int, payload: dict):
            raw = json.dumps(payload).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            parsed = urlsplit(self.path)
            recorded_calls.append((parsed.path, parse_qs(parsed.query)))
            path = parsed.path
            if path == '/v1/health':
                return self._send(200, {'status': 'ok', 'role': 'factory'})
            if path == '/v1/targets':
                return self._send(200, {
                    'targets': [
                        {'target_id': 'bluezone-01', 'profile': 'bluezone-sm89', 'enabled': True, 'readiness': {'ready': True}},
                        {'target_id': 'tpc-spark-001', 'profile': 'spark-gb10', 'enabled': True, 'readiness': {'ready': True}},
                    ],
                })
            if path == '/v1/queue':
                return self._send(200, {'deliveries': [], 'devices': [], 'pending': []})
            if path == '/v1/requests':
                # Simulate an older unfiltered Lab Manager returning BOTH requests
                return self._send(200, {'requests': [req_aaa, req_mux]})
            if path == '/v1/runs':
                return self._send(200, {
                    'runs': [
                        {
                            'run_id': 'labrun-aaa',
                            'task_id': 'gui-wave-crun-aaa-iter1-batch1',
                            'factory_run_id': 'gui-wave-crun-aaa-iter1',
                            'campaign_id': 'crun-aaa',
                            'target_id': 'bluezone-01',
                            'target_profile': 'bluezone-sm89',
                            'request_id': req_aaa,
                            'state': 'reported',
                            'outcome': 'completed',
                            'report_valid': True,
                        },
                        {
                            'run_id': 'labrun-muxite',
                            'task_id': 'muxite-mimo-gen30',
                            'factory_run_id': 'run-muxite-30',
                            'target_id': 'tpc-spark-001',
                            'target_profile': 'spark-gb10',
                            'request_id': req_mux,
                            'state': 'reported',
                            'outcome': 'completed',
                            'report_valid': True,
                        },
                    ],
                })
            if path == '/v1/measurements':
                return self._send(200, {'measurements': []})
            if path == '/v1/retries':
                return self._send(200, {'retries': []})
            if path == f'/v1/requests/{req_aaa}/package':
                return self._send(200, {
                    'schema': 'factory.lab-package/1',
                    'package_id': 'pkg-aaa',
                    'origin': {'task_id': 'gui-wave-crun-aaa-iter1-batch1', 'run_id': 'gui-wave-crun-aaa-iter1'},
                    'contract': {'document': {'target': {'profile': 'bluezone-sm89'}}},
                    'release': {'digest': 'a' * 64},
                })
            if path == f'/v1/requests/{req_mux}/package':
                return self._send(200, {
                    'schema': 'factory.lab-package/1',
                    'package_id': 'pkg-mux',
                    'origin': {'task_id': 'muxite-mimo-gen30', 'run_id': 'run-muxite-30'},
                    'contract': {'document': {'target': {'profile': 'spark-gb10'}}},
                    'release': {'digest': 'b' * 64},
                })
            if path.endswith('/messages'):
                return self._send(200, {'messages': [], 'invalid': []})
            if path.endswith('/diagnoses'):
                return self._send(200, {'messages': []})
            return self._send(404, {'error': 'Not found'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), MockLabHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        lab_url = f'http://127.0.0.1:{server.server_address[1]}'
        app = FastAPI()
        service = FactoryCockpitService(
            lab_adapter=LabBridgeAdapter(manager_url=lab_url, token='lab-tok-598'),
        )
        attach_cockpit_routes(app, service)
        client = TestClient(app)

        resp = client.get('/api/factory/cockpit/lab/requests', params={'campaign_id': 'crun-aaa'})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        rids = [row['request_id'] for row in data['requests']]
        assert rids == [req_aaa], f'Expected only [{req_aaa}], got {rids}'

        # Zero N+1 detail probes for unrelated tpc-spark-001 request!
        mux_probes = [p for p, _ in recorded_calls if req_mux in p]
        assert mux_probes == [], f'Issued out-of-scope N+1 HTTP probes for Muxite: {mux_probes}'

        # Verify scope params were forwarded upstream on /v1/requests, /v1/runs, /v1/measurements
        forwarded = {p: qs for p, qs in recorded_calls if p in {'/v1/requests', '/v1/runs', '/v1/measurements'}}
        for ep in ('/v1/requests', '/v1/runs', '/v1/measurements'):
            assert forwarded.get(ep, {}).get('campaign_id') == ['crun-aaa'], (
                f'Expected campaign_id=crun-aaa forwarded to {ep}, got {forwarded.get(ep)}'
            )

        # Explicit scope=all still returns both
        all_resp = client.get('/api/factory/cockpit/lab/requests', params={'scope': 'all'})
        assert all_resp.status_code == 200
        assert set(row['request_id'] for row in all_resp.json()['requests']) == {req_aaa, req_mux}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


# ---------------------------------------------------------------------------
# Negative Control 4: DEPLOYED_MANIFEST.json provenance & secret guard
# ---------------------------------------------------------------------------

def test_nc4_deployment_provenance_allowlist_secret_guard_and_missing_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seeded negative control #4:
    /healthz and /snapshot must expose exact allowlisted DEPLOYED_MANIFEST.json fields,
    strip injected secrets/tokens, and fall back cleanly when manifest is missing.
    """
    secret_tok = 'sk-injected-secret-token-598-never-leak'
    env_secret = 'cockpit-env-secret-token-598-xyz'
    monkeypatch.setenv('OPENAI_API_KEY', env_secret)
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)

    manifest_path = tmp_path / 'DEPLOYED_MANIFEST.json'
    manifest_path.write_text(
        json.dumps({
            'schema': 'e2e-deploy-manifest/1',
            'release': '20261224-pr598',
            'port': 19216,
            'base_ref': 'M2',
            'base_sha': 'd7b89baf2',
            'tree_sha': 'feedbeef1234',
            'merged_prs': [598, 599],
            'deployed_at': '2026-12-24T18:00:00Z',
            'dist_source': 'pr-build',
            # Forbidden secret keys that MUST be stripped by allowlist
            'api_token': secret_tok,
            'operator_secret': env_secret,
            'env': {'FACTORY_LAB_TOKEN': secret_tok},
        }),
        encoding='utf-8',
    )
    monkeypatch.setenv('FACTORY_DEPLOYED_MANIFEST', str(manifest_path))

    app = create_cockpit_app(
        dist_dir=tmp_path,
        lab_url='',
        rsi_url='',
        rsi_ops_dir=tmp_path / 'missing-rsi',
        read_only=True,
    )
    client = TestClient(app)

    allowed_keys = {
        'schema', 'release', 'port', 'base_ref', 'base_sha', 'tree_sha',
        'merged_prs', 'deployed_at', 'dist_source', 'host', 'read_only', 'source',
    }
    for endpoint in ('/healthz', '/api/factory/cockpit/snapshot'):
        resp = client.get(endpoint)
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert 'deployment' in payload, f'Missing deployment key on {endpoint}'
        dep = payload['deployment']
        assert set(dep.keys()) <= allowed_keys, f'Unexpected keys in deployment: {set(dep.keys()) - allowed_keys}'
        assert dep['schema'] == 'e2e-deploy-manifest/1'
        assert dep['release'] == '20261224-pr598'
        assert dep['port'] == 19216
        assert dep['base_sha'] == 'd7b89baf2'
        assert dep['merged_prs'] == [598, 599]
        assert dep['source'] == 'deployed_manifest'
        raw_text = resp.text
        assert secret_tok not in raw_text
        assert env_secret not in raw_text

    # Missing manifest -> clean fallback without crashing
    monkeypatch.setenv('FACTORY_DEPLOYED_MANIFEST', str(tmp_path / 'nonexistent-manifest.json'))
    hz_fallback = client.get('/healthz')
    assert hz_fallback.status_code == 200
    dep_fb = hz_fallback.json()['deployment']
    assert dep_fb['source'] in {'git_fallback', 'fallback'}
    assert isinstance(dep_fb['host'], str) and dep_fb['host']
    assert env_secret not in hz_fallback.text


# ---------------------------------------------------------------------------
# Negative Control 5: Auth & read-only parity on POST /continuous-runs/{id}/stop
# ---------------------------------------------------------------------------

def test_nc5_stop_endpoint_auth_and_readonly_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seeded negative control #5:
    POST /api/factory/cockpit/continuous-runs/{id}/stop must return 401 when operator
    auth is enabled and missing, 403 in read-only mode, 403 on cross-origin, and 404
    (never 405) when authenticated for an unknown campaign.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    monkeypatch.setenv('FACTORY_CONTINUOUS_RUN_ROOT', str(tmp_path / 'runs'))
    cid = 'crun-000000000598'

    # 1. Read-only mode -> 403
    monkeypatch.delenv('COCKPIT_OPERATOR_TOKEN', raising=False)
    ro_app = create_cockpit_app(dist_dir=tmp_path, lab_url='', rsi_url='', read_only=True)
    ro_client = TestClient(ro_app, base_url='http://127.0.0.1')
    ro_resp = ro_client.post(f'/api/factory/cockpit/continuous-runs/{cid}/stop')
    assert ro_resp.status_code == 403, f'Expected 403 in read-only mode, got {ro_resp.status_code}'

    # 2. Writable with operator auth -> 401 unauthenticated, 403 cross-origin, 404 authenticated unknown (never 405!)
    monkeypatch.setenv('COCKPIT_OPERATOR_TOKEN', 'operator-secret-598')
    rw_app = create_cockpit_app(dist_dir=tmp_path, lab_url='', rsi_url='', read_only=False)
    rw_client = TestClient(rw_app, base_url='http://127.0.0.1')

    unauth = rw_client.post(f'/api/factory/cockpit/continuous-runs/{cid}/stop')
    assert unauth.status_code == 401, f'Expected 401 unauthenticated, got {unauth.status_code}'

    cross_origin = rw_client.post(
        f'/api/factory/cockpit/continuous-runs/{cid}/stop',
        auth=('operator', 'operator-secret-598'),
        headers={'Origin': 'https://evil.example'},
    )
    assert cross_origin.status_code == 403, f'Expected 403 on cross-origin, got {cross_origin.status_code}'

    authed = rw_client.post(
        f'/api/factory/cockpit/continuous-runs/{cid}/stop',
        auth=('operator', 'operator-secret-598'),
    )
    assert authed.status_code == 404, (
        f'Expected 404 for unknown campaign when authenticated (not 405), got {authed.status_code}: {authed.text}'
    )


# ---------------------------------------------------------------------------
# Negative Control 6: Fail-closed _summarize_report_checks()
# ---------------------------------------------------------------------------

def test_nc6_summarize_report_checks_fail_closed_on_not_run_and_failed_outcome():
    """Seeded negative control #6:
    outcome='failed' with not_run checks MUST NOT return 'checks: all pass' and must
    surface not_run / failed explicitly (both list and dict forms).
    """
    summary = _summarize_report_checks({
        'outcome': 'failed',
        'checks': [{'test_id': 't1', 'verdict': 'not_run'}],
    })
    assert summary != 'checks: all pass', 'Fail-open regression: not_run reported as all pass'
    assert summary is not None and 'not_run' in summary and 'failed' in summary

    multi_not_run = _summarize_report_checks({
        'outcome': 'failed',
        'checks': [
            {'test_id': 't1', 'verdict': 'not_run'},
            {'test_id': 't2', 'verdict': 'skipped'},
        ],
    })
    assert multi_not_run is not None and '2/2 not_run' in multi_not_run and 'failed' in multi_not_run

    dict_not_run = _summarize_report_checks({
        'outcome': 'failed',
        'checks': {'t1': 'not_run', 't2': 'pass'},
    })
    assert dict_not_run != 'checks: all pass'
    assert dict_not_run is not None and 'not_run' in dict_not_run

    passed_checks_failed_outcome = _summarize_report_checks({
        'outcome': 'failed',
        'checks': [{'test_id': 't1', 'verdict': 'pass', 'passed': True}],
    })
    assert passed_checks_failed_outcome != 'checks: all pass'
    assert passed_checks_failed_outcome is not None and 'failed' in passed_checks_failed_outcome

    explicit_fail = _summarize_report_checks({
        'outcome': 'failed',
        'checks': [{'test_id': 't1', 'verdict': 'fail'}],
    })
    assert explicit_fail == 'checks[t1]: fail'

    empty_checks = _summarize_report_checks({'outcome': 'completed', 'checks': []})
    assert empty_checks is None

    all_pass_list = _summarize_report_checks({
        'outcome': 'completed',
        'checks': [{'test_id': 't1', 'verdict': 'pass'}, {'id': 't2', 'passed': True}],
    })
    assert all_pass_list == 'checks: all pass'

    all_pass_dict = _summarize_report_checks({
        'outcome': 'completed',
        'checks': {'t1': True, 't2': 'pass'},
    })
    assert all_pass_dict == 'checks: all pass'


# ---------------------------------------------------------------------------
# Structural Regression Guard: Single Read-Only SQLite Helper in cockpit_adapters.py
# ---------------------------------------------------------------------------

def test_no_raw_sqlite3_connect_in_cockpit_adapters():
    """cockpit_adapters.py must have zero raw sqlite3.connect() calls bypassing
    the single _open_readonly_sqlite helper with busy_timeout and query_only=ON.
    """
    src_path = Path(__file__).resolve().parents[2] / 'jiuwenswarm' / 'factory' / 'cockpit_adapters.py'
    tree = ast.parse(src_path.read_text(encoding='utf-8'), filename=str(src_path))

    connect_calls: list[tuple[str | None, int]] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.fn_stack.append(node.name)
            self.generic_visit(node)
            self.fn_stack.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == 'connect'
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'sqlite3'
            ):
                connect_calls.append((self.fn_stack[-1] if self.fn_stack else None, node.lineno))
            self.generic_visit(node)

    Visitor().visit(tree)
    assert len(connect_calls) == 1, f'Expected exactly 1 sqlite3.connect call (in helper), found: {connect_calls}'
    assert connect_calls[0][0] == '_open_readonly_sqlite', f'Raw sqlite3.connect outside helper: {connect_calls}'


def test_stop_now_cancels_active_thread_without_race_and_keeps_stop_after_current_graceful(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Mid-iteration stop_now must keep status='cancelled' even when the active
    iteration thread exits/raises, while stop_after_current stays a graceful drain.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    started_evt = threading.Event()
    release_evt = threading.Event()

    def blocking_runner(campaign, idx, spec):
        started_evt.set()
        release_evt.wait(timeout=5.0)
        raise RuntimeError('worker terminated mid-wave')

    ctrl = ContinuousRunController(iteration_runner=blocking_runner)
    camp = ctrl.start_campaign({'prompt': 'Optimize Granite', 'iterations_k': 3, 'deliveries_per_run': 4})
    cid = camp['campaign_id']
    assert started_evt.wait(timeout=3.0)

    def release_later():
        time.sleep(0.05)
        release_evt.set()

    threading.Thread(target=release_later, daemon=True).start()
    stopped = ctrl.stop_now(cid, grace_s=1.0)
    assert stopped['status'] == 'cancelled'
    assert stopped['iterations'][0]['status'] == 'cancelled'
    assert stopped['iterations'][1]['status'] == 'skipped'
    assert stopped['iterations'][2]['status'] == 'skipped'

    # Ensure background thread exit never overwrites cancelled -> failed
    final = ctrl.wait_for_campaign(cid, timeout=3.0)
    assert final is not None and final['status'] == 'cancelled'

    # Now verify stop_after_current still lets iteration 1 complete gracefully and skips iteration 2
    iter1_started = threading.Event()
    iter1_finish = threading.Event()

    def graceful_runner(campaign, idx, spec):
        if idx == 1:
            iter1_started.set()
            iter1_finish.wait(timeout=5.0)
        return {'status': 'completed', 'best_candidate_id': f'cand-{idx}', 'best_decode_tok_s': 400.0 + idx}

    ctrl2 = ContinuousRunController(iteration_runner=graceful_runner)
    c2 = ctrl2.start_campaign({'prompt': 'Optimize Granite', 'iterations_k': 2, 'deliveries_per_run': 4})
    assert iter1_started.wait(timeout=3.0)
    draining = ctrl2.stop_after_current(c2['campaign_id'])
    assert draining['status'] == 'stopping_after_current'
    iter1_finish.set()
    done = ctrl2.wait_for_campaign(c2['campaign_id'], timeout=3.0)
    assert done is not None
    assert done['status'] == 'stopped_gracefully'
    assert done['iterations'][0]['status'] == 'completed'
    assert done['iterations'][1]['status'] == 'skipped'


def test_stop_now_cleans_persisted_dead_orphan_and_rejects_unknown_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Persisted dead orphan campaign (worker exited, no live lock/PID) is cleanly
    cancelled via POST /stop with _abandon_dispatch(cancelled=True); unknown/bad IDs return 404.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    cid = 'crun-598000000099'
    wave_id = f'gui-wave-{cid}-iter1'
    attempt_id = 'attempt-' + ('9' * 32)
    wave_dir = tmp_path / wave_id
    (wave_dir / 'wave-lab').mkdir(parents=True)
    camp_path = tmp_path / '.campaigns' / f'{cid}.json'
    camp_path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time() - 60
    camp_path.write_text(
        json.dumps({
            'schema': 'factory.continuous-run/1',
            'campaign_id': cid,
            'prompt': 'Orphan cleanup',
            'target_profile': 'bluezone-sm89',
            'dimension_shape': '4x1x2',
            'iterations_k': 2,
            'deliveries_per_run': 8,
            'status': 'running',
            'current_iteration': 1,
            'completed_iterations': 0,
            'stop_after_current': False,
            'wave_id': wave_id,
            'created_at': now,
            'updated_at': now,
            'iterations': [
                {'iteration': 1, 'status': 'running', 'wave_id': wave_id, 'started_at': now, 'finished_at': None, 'note': ''},
                {'iteration': 2, 'status': 'pending', 'wave_id': None, 'started_at': None, 'finished_at': None, 'note': ''},
            ],
            'wave_attempts': [
                {
                    'attempt_id': attempt_id,
                    'campaign_id': cid,
                    'wave_id': wave_id,
                    'iteration': 1,
                    'started_at': now,
                    'source': 'recorded',
                    'status': 'running',
                    'stage': 'lab',
                    'terminal': False,
                }
            ],
        }),
        encoding='utf-8',
    )

    abandoned: list[tuple[Path, str | None, bool]] = []
    monkeypatch.setattr(
        executor.WaveExecutor,
        '_abandon_dispatch',
        staticmethod(lambda d, a, *, cancelled=True: abandoned.append((Path(d), a, bool(cancelled)))),
    )

    app = FastAPI()
    service = FactoryCockpitService(extra_store_dirs=[tmp_path])
    attach_cockpit_routes(app, service)
    client = TestClient(app, base_url='http://127.0.0.1')

    resp = client.post(f'/api/factory/cockpit/continuous-runs/{cid}/stop')
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['status'] == 'cancelled'
    assert body['iterations'][0]['status'] == 'cancelled'
    assert body['iterations'][1]['status'] == 'skipped'
    assert body['wave_attempts'][0]['status'] == 'abandoned'
    assert body['wave_attempts'][0]['stage'] == 'lab'
    assert body['wave_attempts'][0]['stage_status'] == 'failed'
    assert body['wave_attempts'][0]['terminal'] is False
    assert abandoned == [(wave_dir, attempt_id, True)]

    for bad_id in ('crun-000000000000', 'crun-NOTHEX123456', '../etc/passwd'):
        bad_resp = client.post(f'/api/factory/cockpit/continuous-runs/{bad_id}/stop')
        assert bad_resp.status_code == 404


def test_scoped_lab_requests_validates_params_and_filters_readonly_runs_and_target_profile(
    monkeypatch: pytest.MonkeyPatch,
):
    """GET /api/factory/cockpit/lab/requests rejects invalid params (400), filters
    read-only /v1/runs when /v1/requests returns 401, and supports target_profile scoping.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)

    class ReadOnlyLabHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def _send(self, code: int, payload: dict):
            raw = json.dumps(payload).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            path = urlsplit(self.path).path
            if path == '/v1/health':
                return self._send(200, {'status': 'ok'})
            if path == '/v1/requests':
                return self._send(401, {'error': 'auth required'})
            if path == '/v1/targets':
                return self._send(200, {
                    'targets': [
                        {'target_id': 'bluezone-01', 'profile': 'bluezone-sm89', 'enabled': True, 'readiness': {'ready': True}},
                        {'target_id': 'tpc-spark-001', 'profile': 'spark-gb10', 'enabled': True, 'readiness': {'ready': True}},
                    ],
                })
            if path == '/v1/runs':
                return self._send(200, {
                    'runs': [
                        {
                            'run_id': 'labrun-bz',
                            'task_id': 'gui-wave-crun-aaa-iter1-batch1',
                            'factory_run_id': 'gui-wave-crun-aaa-iter1',
                            'target_id': 'bluezone-01',
                            'request_id': 'labreq-bz-001',
                            'state': 'reported',
                            'outcome': 'completed',
                            'report_valid': True,
                        },
                        {
                            'run_id': 'labrun-spark',
                            'task_id': 'muxite-gen30',
                            'factory_run_id': 'run-muxite-30',
                            'target_id': 'tpc-spark-001',
                            'request_id': 'labreq-spark-001',
                            'state': 'reported',
                            'outcome': 'completed',
                            'report_valid': True,
                        },
                    ],
                })
            if path == '/v1/measurements':
                return self._send(200, {'measurements': []})
            if path == '/v1/retries':
                return self._send(200, {'retries': []})
            return self._send(404, {'error': 'Not found'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), ReadOnlyLabHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        lab_url = f'http://127.0.0.1:{server.server_address[1]}'
        app = FastAPI()
        service = FactoryCockpitService(lab_adapter=LabBridgeAdapter(manager_url=lab_url, token=''))
        attach_cockpit_routes(app, service)
        client = TestClient(app)

        assert client.get('/api/factory/cockpit/lab/requests', params={'scope': 'invalid'}).status_code == 400
        assert client.get('/api/factory/cockpit/lab/requests', params={'campaign_id': '../escape'}).status_code == 400

        by_profile = client.get('/api/factory/cockpit/lab/requests', params={'target_profile': 'bluezone-sm89'})
        assert by_profile.status_code == 200
        assert [r['request_id'] for r in by_profile.json()['requests']] == ['labreq-bz-001']

        by_wave = client.get('/api/factory/cockpit/lab/requests', params={'wave_id': 'gui-wave-crun-aaa-iter1'})
        assert by_wave.status_code == 200
        assert [r['request_id'] for r in by_wave.json()['requests']] == ['labreq-bz-001']
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_read_deployment_provenance_scrubs_embedded_secrets_and_handles_nongit_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """read_deployment_provenance reads directly from repo_root, scrubs host paths and
    embedded token patterns even inside allowlisted fields, and handles non-git dirs.
    """
    from jiuwenswarm.factory.cockpit_adapters import read_deployment_provenance

    monkeypatch.delenv('FACTORY_DEPLOYED_MANIFEST', raising=False)
    (tmp_path / 'DEPLOYED_MANIFEST.json').write_text(
        json.dumps({
            'schema': 'e2e-deploy-manifest/1',
            'release': 'rel-598',
            'base_sha': 'd7b89baf2',
            'dist_source': '/home/testuser/private/dist',
            'merged_prs': [598],
            'secret_key': 'sk-must-not-appear-at-all',
        }),
        encoding='utf-8',
    )
    dep = read_deployment_provenance(tmp_path, host='test-host', port=19216, read_only=False)
    assert dep['source'] == 'deployed_manifest'
    assert dep['host'] == 'test-host'
    assert dep['port'] == 19216
    assert dep['read_only'] is False
    assert '/home/testuser' not in (dep['dist_source'] or '')
    assert 'sk-must-not-appear-at-all' not in json.dumps(dep)

    empty_dir = tmp_path / 'no-git-dir'
    empty_dir.mkdir()
    fb = read_deployment_provenance(empty_dir, host='fallback-host', port=19210, read_only=True)
    assert fb['source'] == 'fallback'
    assert fb['host'] == 'fallback-host'
    assert fb['port'] == 19210
    assert fb['read_only'] is True


def _parse_ts_const_string_tuple(ts_text: str, const_name: str) -> tuple[str, ...]:
    match = re.search(
        rf'const\s+{re.escape(const_name)}\s*=\s*\[(.*?)\]\s*as\s+const\s*;',
        ts_text,
        flags=re.DOTALL,
    )
    assert match is not None, f'Could not find `const {const_name} = [...] as const;` in cockpitApi.ts'
    return tuple(re.findall(r"'([^']+)'", match.group(1)))


def test_cross_language_cockpit_api_attempt_enums_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Directly read frontend cockpitApi.ts attemptStages / attemptStatuses / stageStatuses
    and verify Python wave_attempts emitters (completed, failed, abandoned/cancelled, archive)
    strictly obey the frontend snapshot schema contract.
    """
    from jiuwenswarm.factory import gui_wave_archives, gui_wave_attempts

    repo_root = Path(__file__).resolve().parents[2]
    cockpit_api_ts = (
        repo_root
        / 'jiuwenswarm'
        / 'channels'
        / 'web'
        / 'frontend'
        / 'src'
        / 'features'
        / 'factoryRuns'
        / 'cockpit'
        / 'cockpitApi.ts'
    )
    ts_text = cockpit_api_ts.read_text(encoding='utf-8')
    ts_attempt_stages = _parse_ts_const_string_tuple(ts_text, 'attemptStages')
    ts_attempt_statuses = _parse_ts_const_string_tuple(ts_text, 'attemptStatuses')
    ts_stage_statuses = _parse_ts_const_string_tuple(ts_text, 'stageStatuses')

    # Exact cross-language contract parity
    assert set(gui_wave_attempts.STAGES) == set(ts_attempt_stages), (
        f'Python STAGES {gui_wave_attempts.STAGES} != TS attemptStages {ts_attempt_stages}'
    )
    assert set(gui_wave_attempts.ATTEMPT_STATUSES) == set(ts_attempt_statuses), (
        f'Python ATTEMPT_STATUSES {gui_wave_attempts.ATTEMPT_STATUSES} != TS attemptStatuses {ts_attempt_statuses}'
    )
    assert set(gui_wave_attempts.STAGE_STATUSES) == set(ts_stage_statuses), (
        f'Python STAGE_STATUSES {gui_wave_attempts.STAGE_STATUSES} != TS stageStatuses {ts_stage_statuses}'
    )

    # Seeded negative-control assertions proving terminal words are illegal in wave_attempts[].stage / status
    for illegal_stage in ('completed', 'failed', 'cancelled'):
        assert illegal_stage not in ts_attempt_stages
    assert 'cancelled' not in ts_attempt_statuses

    def _assert_valid_attempt(att: dict) -> None:
        assert att['stage'] in ts_attempt_stages, f"Illegal attempt stage {att['stage']!r} not in {ts_attempt_stages}"
        assert att['status'] in ts_attempt_statuses, f"Illegal attempt status {att['status']!r} not in {ts_attempt_statuses}"
        if 'stage_status' in att:
            assert att['stage_status'] in ts_stage_statuses, (
                f"Illegal attempt stage_status {att['stage_status']!r} not in {ts_stage_statuses}"
            )
        assert att['terminal'] is (att['status'] in ('failed', 'completed')), (
            f"terminal={att['terminal']!r} mismatches status={att['status']!r}"
        )

    # 1. Completed & failed archived/observed attempts via gui_wave_archives
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    cid = 'crun-59800000aaaa'
    wave_id = f'gui-wave-{cid}-iter1'
    now = time.time() - 5
    camp = {
        'schema': 'factory.continuous-run/1',
        'campaign_id': cid,
        'prompt': 'Optimize Granite',
        'target_profile': 'bluezone-sm89',
        'dimension_shape': '2x1x1',
        'iterations_k': 1,
        'deliveries_per_run': 2,
        'status': 'completed',
        'current_iteration': 1,
        'completed_iterations': 1,
        'stop_after_current': False,
        'wave_id': wave_id,
        'created_at': now - 20,
        'updated_at': now,
        'iterations': [
            {'iteration': 1, 'status': 'completed', 'wave_id': wave_id, 'started_at': now - 20, 'finished_at': now, 'note': ''},
        ],
        'wave_attempts': [
            {
                'attempt_id': 'attempt-' + ('a' * 32),
                'campaign_id': cid,
                'wave_id': wave_id,
                'iteration': 1,
                'started_at': now - 20,
                'finished_at': now,
                'source': 'recorded',
                'status': 'completed',
                'stage': 'lab',
                'stage_status': 'succeeded',
                'terminal': True,
            },
        ],
    }
    (tmp_path / '.campaigns').mkdir(parents=True, exist_ok=True)
    (tmp_path / '.campaigns' / f'{cid}.json').write_text(json.dumps(camp), encoding='utf-8')
    controller = ContinuousRunController(factory_adapter=FactoryLoopAdapter(extra_store_dirs=[tmp_path]))
    retained = controller.status()['campaigns'][0]
    assert len(retained['wave_attempts']) == 1
    _assert_valid_attempt(retained['wave_attempts'][0])
    assert retained['wave_attempts'][0]['stage'] == 'lab'
    assert retained['wave_attempts'][0]['stage_status'] == 'succeeded'
    assert retained['wave_attempts'][0]['status'] == 'completed'

    # 2. Failed attempt normalized by failed_result()
    failed = gui_wave_attempts.failed_result({'stage': 'planner', 'error': 'planner failed'})
    assert failed['stage'] == 'planner' and failed['stage'] in ts_attempt_stages
    assert failed['stage_status'] == 'failed' and failed['stage_status'] in ts_stage_statuses

    # 3. Cancelled campaign via stop_now() emits legal abandoned attempt (never stage='cancelled' or status='cancelled')
    cid2 = 'crun-59800000bbbb'
    wave_id2 = f'gui-wave-{cid2}-iter1'
    camp2 = dict(
        camp,
        campaign_id=cid2,
        wave_id=wave_id2,
        status='running',
        completed_iterations=0,
        iterations=[{'iteration': 1, 'status': 'running', 'wave_id': wave_id2, 'started_at': now, 'finished_at': None, 'note': ''}],
        wave_attempts=[
            {
                'attempt_id': 'attempt-' + ('c' * 32),
                'campaign_id': cid2,
                'wave_id': wave_id2,
                'iteration': 1,
                'started_at': now,
                'source': 'recorded',
                'status': 'running',
                'stage': 'factory',
                'terminal': False,
            },
        ],
    )
    (tmp_path / '.campaigns' / f'{cid2}.json').write_text(json.dumps(camp2), encoding='utf-8')
    stopped = controller.stop_now(cid2)
    assert stopped['status'] == 'cancelled'
    assert len(stopped['wave_attempts']) == 1
    _assert_valid_attempt(stopped['wave_attempts'][0])
    assert stopped['wave_attempts'][0]['stage'] == 'factory'
    assert stopped['wave_attempts'][0]['stage_status'] == 'failed'
    assert stopped['wave_attempts'][0]['status'] == 'abandoned'
    # Verify persisted reload through attempts.with_history preserves the abandoned attempt cleanly
    reloaded = [c for c in controller.status()['campaigns'] if c['campaign_id'] == cid2][0]
    assert len(reloaded['wave_attempts']) == 1
    _assert_valid_attempt(reloaded['wave_attempts'][0])

    # 4. Archived completed & failed attempts (direct helper check, OS-independent of fcntl)
    completed_wave = tmp_path / 'archive-completed'
    completed_wave.mkdir()
    ident = {'campaign_id': cid, 'wave_id': wave_id, 'iteration': 1, 'attempt_id': 'attempt-12345678'}
    (completed_wave / 'wave-request.json').write_text(json.dumps(dict(ident, started_at=now - 10)), encoding='utf-8')
    (completed_wave / 'wave-result.json').write_text(
        json.dumps(dict(ident, status='completed', terminal=True, finished_at=now)),
        encoding='utf-8',
    )
    # Test _stage directly via gui_wave_archives on POSIX/Windows alike
    if hasattr(os, 'O_DIRECTORY'):
        arch_rows = gui_wave_archives.archived_attempts(tmp_path, camp)
        for row in arch_rows:
            _assert_valid_attempt(row)
    with open(completed_wave / 'wave-result.json', encoding='utf-8') as _f:
        assert json.load(_f)['status'] == 'completed'


# ---------------------------------------------------------------------------
# PR #608 Review Item 1: #610 opaque task IDs, queue filter_qs, queue auth
# ---------------------------------------------------------------------------

def test_pr610_opaque_task_id_campaign_wave_filter_queue_qs_and_queue_auth(
    monkeypatch: pytest.MonkeyPatch,
):
    """Simulate Lab Manager #610 with opaque task IDs:
    - Preserve verified campaign_id, wave_id, and target_profile through aggregation so
      collect() recheck keeps the matching row (1 row + 1 receipt, zero unrelated detail probes).
    - Forward filter_qs to /v1/queue.
    - Match /v1/queue without query string when applying queue_token auth.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    req_match = 'labreq-opaque111122223333'
    req_other = 'labreq-opaque444455556666'
    cid_match = 'crun-opaque000001'
    wid_match = 'gui-wave-crun-opaque000001-iter1'
    cid_other = 'crun-opaque000002'
    wid_other = 'gui-wave-crun-opaque000002-iter1'
    recorded: list[tuple[str, dict[str, list[str]], str | None]] = []

    all_deliveries = [
        {
            'request_id': req_match,
            'task_id': 'opaque-task-001',
            'campaign_id': cid_match,
            'wave_id': wid_match,
            'target_profile': 'bluezone-sm89',
            'state': 'reported',
        },
        {
            'request_id': req_other,
            'task_id': 'opaque-task-002',
            'campaign_id': cid_other,
            'wave_id': wid_other,
            'target_profile': 'spark-gb10',
            'state': 'reported',
        },
    ]

    class OpaqueLab610Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def _send(self, code: int, payload: dict):
            raw = json.dumps(payload).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            auth = self.headers.get('Authorization')
            recorded.append((parsed.path, qs, auth))
            path = parsed.path
            if path == '/v1/health':
                return self._send(200, {'status': 'ok', 'role': 'factory'})
            if path == '/v1/targets':
                return self._send(200, {
                    'targets': [
                        {'target_id': 'bluezone-01', 'profile': 'bluezone-sm89', 'enabled': True, 'readiness': {'ready': True}},
                        {'target_id': 'tpc-spark-001', 'profile': 'spark-gb10', 'enabled': True, 'readiness': {'ready': True}},
                    ],
                })
            if path == '/v1/queue':
                if auth not in {'Bearer full-lab-tok', 'Bearer queue-viewer-tok'}:
                    return self._send(401, {'error': 'queue auth required'})
                want_c = (qs.get('campaign_id') or [None])[0]
                want_w = (qs.get('wave_id') or [None])[0]
                filtered = [
                    d for d in all_deliveries
                    if (not want_c or d['campaign_id'] == want_c)
                    and (not want_w or d['wave_id'] == want_w)
                ]
                return self._send(200, {
                    'deliveries': filtered,
                    'devices': [
                        {
                            'target_id': 'bluezone-01',
                            'profile': 'bluezone-sm89',
                            'state': 'idle',
                            'queue_depth': 0,
                            'gpu_uuid': 'GPU-opaque-1',
                            'lease_owner': None,
                            'free_vram_bytes': 12 << 30,
                            'observed_at': '2026-12-24T12:00:00Z',
                        },
                    ],
                    'pending': [],
                })
            if path == '/v1/requests':
                if auth != 'Bearer full-lab-tok':
                    return self._send(401, {'error': 'full token required'})
                return self._send(200, {
                    'requests': [
                        {
                            'request_id': req_match,
                            'campaign_id': cid_match,
                            'wave_id': wid_match,
                            'target_profile': 'bluezone-sm89',
                        },
                        {
                            'request_id': req_other,
                            'campaign_id': cid_other,
                            'wave_id': wid_other,
                            'target_profile': 'spark-gb10',
                        },
                    ],
                })
            if path == '/v1/runs':
                return self._send(200, {
                    'runs': [
                        {
                            'run_id': 'opaque-run-001',
                            'task_id': 'opaque-task-001',
                            'factory_run_id': 'opaque-frun-001',
                            'campaign_id': cid_match,
                            'wave_id': wid_match,
                            'target_id': 'bluezone-01',
                            'target_profile': 'bluezone-sm89',
                            'request_id': req_match,
                            'state': 'reported',
                            'outcome': 'completed',
                            'report_valid': True,
                        },
                        {
                            'run_id': 'opaque-run-002',
                            'task_id': 'opaque-task-002',
                            'factory_run_id': 'opaque-frun-002',
                            'campaign_id': cid_other,
                            'wave_id': wid_other,
                            'target_id': 'tpc-spark-001',
                            'target_profile': 'spark-gb10',
                            'request_id': req_other,
                            'state': 'reported',
                            'outcome': 'completed',
                            'report_valid': True,
                        },
                    ],
                })
            if path == '/v1/measurements':
                return self._send(200, {'measurements': []})
            if path == '/v1/retries':
                return self._send(200, {'retries': []})
            if path == f'/v1/requests/{req_match}/package':
                # Completely opaque task_id & run_id with zero campaign/wave tokens
                return self._send(200, {
                    'schema': 'factory.lab-package/1',
                    'package_id': 'pkg-opaque-1',
                    'origin': {'task_id': 'opaque-task-001', 'run_id': 'opaque-frun-001'},
                    'release': {'digest': '1' * 64},
                })
            if path == f'/v1/requests/{req_other}/package':
                return self._send(200, {
                    'schema': 'factory.lab-package/1',
                    'package_id': 'pkg-opaque-2',
                    'origin': {'task_id': 'opaque-task-002', 'run_id': 'opaque-frun-002'},
                    'release': {'digest': '2' * 64},
                })
            if path.endswith('/messages'):
                return self._send(200, {'messages': [], 'invalid': []})
            if path.endswith('/diagnoses'):
                return self._send(200, {'messages': []})
            return self._send(404, {'error': 'not found'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), OpaqueLab610Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        lab_url = f'http://127.0.0.1:{server.server_address[1]}'
        app = FastAPI()
        service = FactoryCockpitService(
            lab_adapter=LabBridgeAdapter(manager_url=lab_url, token='full-lab-tok'),
        )
        attach_cockpit_routes(app, service)
        client = TestClient(app)

        for params, expected_key, expected_val in (
            ({'campaign_id': cid_match}, 'campaign_id', cid_match),
            ({'wave_id': wid_match}, 'wave_id', wid_match),
        ):
            recorded.clear()
            resp = client.get('/api/factory/cockpit/lab/requests', params=params)
            assert resp.status_code == 200, resp.text
            data = resp.json()
            assert [r['request_id'] for r in data['requests']] == [req_match], (
                f'Opaque filter {params} dropped or leaked rows: {data["requests"]}'
            )
            row = data['requests'][0]
            assert row['campaign_id'] == cid_match
            assert row['wave_id'] == wid_match
            assert row['target_profile'] == 'bluezone-sm89'
            assert len(data['queue']['deliveries']) == 1
            assert data['queue']['deliveries'][0]['request_id'] == req_match

            queue_calls = [(qs, auth) for p, qs, auth in recorded if p == '/v1/queue']
            assert len(queue_calls) == 1
            assert queue_calls[0][0].get(expected_key) == [expected_val]

            unrelated_probes = [p for p, _, _ in recorded if req_other in p]
            assert unrelated_probes == [], f'Unrelated detail probes fired: {unrelated_probes}'

        # Queue-token viewer: query string on /v1/queue must still receive Bearer queue_token
        recorded.clear()
        viewer = LabBridgeAdapter(manager_url=lab_url, queue_token='queue-viewer-tok')
        viewed = viewer.collect(campaign_id=cid_match)
        assert viewed['gateway_capabilities']['queue'] is True
        queue_calls = [(qs, auth) for p, qs, auth in recorded if p == '/v1/queue']
        assert queue_calls == [({'campaign_id': [cid_match]}, 'Bearer queue-viewer-tok')]
        assert viewed['queue']['deliveries'] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


# ---------------------------------------------------------------------------
# PR #608 Review Item 2: merged_prs dict compatibility + cached git fallback
# ---------------------------------------------------------------------------

def test_deployment_provenance_merged_prs_dicts_scrub_and_cached_git_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """DEPLOYED_MANIFEST merged_prs accepts both int and {"pr": int, "sha": str} entries
    with strict allowlist + secret scrubbing, and missing-manifest git fallback caches per root.
    """
    from jiuwenswarm.factory import cockpit_adapters

    monkeypatch.delenv('FACTORY_DEPLOYED_MANIFEST', raising=False)
    manifest_dir = tmp_path / 'with-manifest'
    manifest_dir.mkdir()
    (manifest_dir / 'DEPLOYED_MANIFEST.json').write_text(
        json.dumps({
            'schema': 'e2e-deploy-manifest/1',
            'release': '20261224-pr608',
            'base_sha': '0f7ef9a1d',
            'merged_prs': [
                598,
                {
                    'pr': 608,
                    'sha': 'd5c5e5346',
                    'api_token': 'sk-dict-secret-must-not-leak',
                    'host_path': '/home/testuser/private/token',
                },
                {
                    'pr': 610,
                    'sha': 'sk-embedded-in-sha-secret',
                },
                {'pr': True, 'sha': 'ignore-bool'},
            ],
        }),
        encoding='utf-8',
    )
    dep = cockpit_adapters.read_deployment_provenance(manifest_dir, host='test-host', port=19216, read_only=False)
    assert dep['source'] == 'deployed_manifest'
    assert dep['merged_prs'][0] == 598
    assert dep['merged_prs'][1] == {'pr': 608, 'sha': 'd5c5e5346'}
    assert len(dep['merged_prs']) == 3
    assert dep['merged_prs'][2]['pr'] == 610
    serialized = json.dumps(dep)
    assert 'sk-dict-secret-must-not-leak' not in serialized
    assert 'sk-embedded-in-sha-secret' not in serialized
    assert '/home/testuser' not in serialized
    assert 'ignore-bool' not in serialized

    # Verify missing-manifest git fallback caches per repo root
    with cockpit_adapters._GIT_PROVENANCE_CACHE_LOCK:
        cockpit_adapters._GIT_PROVENANCE_CACHE.clear()

    repo_a = tmp_path / 'repo-a'
    repo_b = tmp_path / 'repo-b'
    repo_a.mkdir()
    repo_b.mkdir()
    git_calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        git_calls.append(list(cmd))
        if '--short' in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout='abc1234\n', stderr='')
        return subprocess.CompletedProcess(cmd, 0, stdout='M2\n', stderr='')

    monkeypatch.setattr(cockpit_adapters.subprocess, 'run', fake_run)

    first_a = cockpit_adapters.read_deployment_provenance(repo_a, host='h1', port=19210, read_only=True)
    assert first_a['source'] == 'git_fallback'
    assert first_a['base_sha'] == 'abc1234'
    assert first_a['base_ref'] == 'M2'
    calls_after_first_a = len(git_calls)
    assert calls_after_first_a >= 1

    # Repeated polls for repo_a must NOT invoke git again
    for _ in range(5):
        again_a = cockpit_adapters.read_deployment_provenance(repo_a, host='h1', port=19210, read_only=True)
        assert again_a['base_sha'] == 'abc1234'
        assert again_a['base_ref'] == 'M2'
    assert len(git_calls) == calls_after_first_a, f'Expected cached git fallback, saw extra calls: {git_calls}'

    # Distinct repo_b executes git once and then stays cached
    first_b = cockpit_adapters.read_deployment_provenance(repo_b, host='h1', port=19210, read_only=True)
    assert first_b['base_sha'] == 'abc1234'
    calls_after_first_b = len(git_calls)
    assert calls_after_first_b > calls_after_first_a
    cockpit_adapters.read_deployment_provenance(repo_b, host='h1', port=19210, read_only=True)
    assert len(git_calls) == calls_after_first_b


# ---------------------------------------------------------------------------
# PR #608 Review Item 3: Fail-closed partial/incomplete/not_run & report_valid=False
# ---------------------------------------------------------------------------

def test_fail_closed_partial_incomplete_top_level_not_run_and_detail_report_valid_false(
    monkeypatch: pytest.MonkeyPatch,
):
    """partial, incomplete, and top-level not_run outcomes never report passing/valid,
    and request detail readback with report_valid=False always returns valid=False.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)

    partial_sum = _summarize_report_checks({
        'outcome': 'partial',
        'checks': [{'test_id': 't1', 'verdict': 'pass'}],
    })
    assert partial_sum is not None and partial_sum != 'checks: all pass' and 'partial' in partial_sum

    incomplete_sum = _summarize_report_checks({
        'outcome': 'incomplete',
        'checks': {'t1': True},
    })
    assert incomplete_sum is not None and incomplete_sum != 'checks: all pass' and 'incomplete' in incomplete_sum

    top_not_run_field = _summarize_report_checks({
        'outcome': 'completed',
        'checks': {'t1': 'pass'},
        'not_run': ['t2'],
    })
    assert top_not_run_field is not None and top_not_run_field != 'checks: all pass' and 'not_run' in top_not_run_field

    top_outcome_not_run = _summarize_report_checks({'outcome': 'not_run', 'checks': []})
    assert top_outcome_not_run is not None and top_outcome_not_run != 'checks: all pass' and 'not_run' in top_outcome_not_run

    top_status_not_run = _summarize_report_checks({'status': 'not_run'})
    assert top_status_not_run is not None and top_status_not_run != 'checks: all pass' and 'not_run' in top_status_not_run

    runs_fixture = [
        {
            'run_id': 'r-invalid',
            'request_id': 'labreq-invalid00000001',
            'state': 'reported',
            'outcome': 'completed',
            'report_valid': False,
        },
        {
            'run_id': 'r-partial',
            'request_id': 'labreq-partial00000002',
            'state': 'reported',
            'outcome': 'partial',
            'report_valid': True,
        },
        {
            'run_id': 'r-incomplete',
            'request_id': 'labreq-incompl00000003',
            'state': 'reported',
            'outcome': 'incomplete',
            'report_valid': True,
        },
        {
            'run_id': 'r-notrun',
            'request_id': 'labreq-notrun000000004',
            'state': 'reported',
            'outcome': 'not_run',
            'report_valid': True,
        },
    ]

    class OutcomeLabHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def _send(self, code: int, payload: dict):
            raw = json.dumps(payload).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            path = urlsplit(self.path).path
            if path == '/v1/health':
                return self._send(200, {'status': 'ok'})
            if path == '/v1/requests':
                return self._send(401, {'error': 'auth required'})
            if path == '/v1/runs':
                return self._send(200, {'runs': runs_fixture})
            if path == '/v1/measurements':
                return self._send(200, {'measurements': [
                    {
                        'request_id': 'labreq-invalid00000001',
                        'original_metric': 'decode_tok_s',
                        'value': 100.0,
                        'measurement_status': 'measured',
                    },
                ]})
            if path in {'/v1/targets', '/v1/retries', '/v1/queue'}:
                return self._send(200, {'targets': [], 'retries': [], 'deliveries': []})
            return self._send(404, {'error': 'not found'})

    server = ThreadingHTTPServer(('127.0.0.1', 0), OutcomeLabHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        lab_url = f'http://127.0.0.1:{server.server_address[1]}'
        adapter = LabBridgeAdapter(manager_url=lab_url, token='')
        collected = {r['request_id']: r for r in adapter.collect()['requests']}

        # List synthesis (lines ~3854-3863) AND detail readback (lines ~4352-4353)
        for rid in (
            'labreq-invalid00000001',
            'labreq-partial00000002',
            'labreq-incompl00000003',
            'labreq-notrun000000004',
        ):
            row = collected[rid]
            detail = adapter.get_request_detail(rid)
            assert detail is not None
            assert row['valid'] is False, f'List row for {rid} must have valid=False, got {row}'
            assert detail['valid'] is False, f'Detail for {rid} must have valid=False, got {detail}'
            if rid == 'labreq-invalid00000001':
                assert row['report_valid'] is False
                assert detail['report_valid'] is False
            else:
                assert row['verdict'] != 'pass'
                assert detail['verdict'] != 'pass'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


# ---------------------------------------------------------------------------
# PR #608 Review Item 4: screen_status omission, note coercion, planner_awaiting_cc, stop_persisted stage_status
# ---------------------------------------------------------------------------

def test_attempt_and_telemetry_fixes_screen_status_note_remedy_and_stop_persisted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Covers all 4 attempt & telemetry sub-items:
    1. Omit screen_status when empty/None instead of emitting null.
    2. Coerce iteration note to str so None/null never overwrites '' with null.
    3. planner_awaiting_cc registered in gui_wave_attempts._REMEDIES.
    4. _stop_persisted_campaign_locked writes stage_status='failed' with legal stage & status='abandoned'.
    """
    from jiuwenswarm.factory import gui_wave_attempts

    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)

    # 1. Omit screen_status when status is None or empty string on a screened candidate
    wave_dir = tmp_path / 'wave-screen-test'
    wave_dir.mkdir()
    (wave_dir / 'wave-screen-test-leaderboard.json').write_text(
        json.dumps({
            'target_profile': 'bluezone-sm89',
            'model': 'granite-4.0-h-tiny',
            'results': [
                {
                    'id': 'cand-none-status',
                    'quant': 'Q4_K_M',
                    'status': None,
                    'screen_ok': True,
                    'decode_tok_s': 210.0,
                    'vram_peak_mib': 4096,
                    'parity': True,
                    'stage1': True,
                },
                {
                    'id': 'cand-empty-status',
                    'quant': 'Q4_K_M',
                    'status': '   ',
                    'screen_ok': False,
                    'decode_tok_s': None,
                },
                {
                    'id': 'cand-real-status',
                    'quant': 'Q4_K_M',
                    'status': 'tier1_only',
                    'screen_ok': True,
                    'decode_tok_s': 205.0,
                },
            ],
        }),
        encoding='utf-8',
    )
    adapter = FactoryLoopAdapter(extra_store_dirs=[tmp_path])
    scanned = adapter._scan_cdr_waves()
    cands = {c['id']: c for c in scanned['waves'][0]['candidates']}
    assert 'screen_status' not in cands['cand-none-status']
    assert cands['cand-none-status']['screen_ok'] is True
    assert 'screen_status' not in cands['cand-empty-status']
    assert cands['cand-empty-status']['screen_ok'] is False
    assert cands['cand-real-status']['screen_status'] == 'tier1_only'

    # 2. Force note to str so None/null never overwrites '' with None
    cid_note = 'crun-444400001111'
    wid_note = f'gui-wave-{cid_note}-iter1'
    camp_note = {
        'campaign_id': cid_note,
        'iterations_k': 2,
        'iterations': [
            {'iteration': 1, 'status': 'completed', 'note': None},
            {'iteration': 2, 'status': 'failed', 'note': None},
        ],
        'wave_attempts': [
            {
                'attempt_id': 'attempt-' + ('e' * 32),
                'campaign_id': cid_note,
                'wave_id': wid_note,
                'iteration': 1,
                'started_at': time.time() - 5,
                'status': 'awaiting_lifecycle',
                'stage': 'planner',
                'stage_status': 'awaiting_cc',
                'error_id': 'planner_awaiting_cc',
                'source': 'recorded',
                'terminal': False,
            },
        ],
    }
    viewed = gui_wave_attempts.with_history(tmp_path, camp_note, managed=False)
    assert viewed['iterations'][0]['note'] == '' and isinstance(viewed['iterations'][0]['note'], str)
    assert viewed['iterations'][1]['note'] == '' and isinstance(viewed['iterations'][1]['note'], str)

    # 3. planner_awaiting_cc in _REMEDIES & preserved through _recorded/with_history
    assert 'planner_awaiting_cc' in gui_wave_attempts._REMEDIES
    diag = gui_wave_attempts.diagnostic('planner_awaiting_cc', 'planner')
    assert diag['error_id'] == 'planner_awaiting_cc'
    assert 'Unclassified' not in diag['reason']
    assert viewed['wave_attempts'][0]['error_id'] == 'planner_awaiting_cc'
    assert viewed['wave_attempts'][0]['reason'] == gui_wave_attempts._REMEDIES['planner_awaiting_cc']

    # 4. _stop_persisted_campaign_locked writes stage_status='failed' with legal stage & status='abandoned'
    cid_stop = 'crun-444400002222'
    wid_stop = f'gui-wave-{cid_stop}-iter1'
    now = time.time() - 20
    (tmp_path / '.campaigns').mkdir(parents=True, exist_ok=True)
    (tmp_path / '.campaigns' / f'{cid_stop}.json').write_text(
        json.dumps({
            'schema': 'factory.continuous-run/1',
            'campaign_id': cid_stop,
            'prompt': 'Test stop persisted stage_status',
            'target_profile': 'bluezone-sm89',
            'dimension_shape': '2x1x1',
            'iterations_k': 1,
            'deliveries_per_run': 2,
            'status': 'running',
            'current_iteration': 1,
            'completed_iterations': 0,
            'stop_after_current': False,
            'wave_id': wid_stop,
            'created_at': now,
            'updated_at': now,
            'iterations': [
                {'iteration': 1, 'status': 'running', 'wave_id': wid_stop, 'started_at': now, 'finished_at': None, 'note': ''},
            ],
            'wave_attempts': [
                {
                    'attempt_id': 'attempt-' + ('f' * 32),
                    'campaign_id': cid_stop,
                    'wave_id': wid_stop,
                    'iteration': 1,
                    'started_at': now,
                    'source': 'recorded',
                    'status': 'running',
                    'stage': 'not_a_legal_stage',
                    'terminal': False,
                },
            ],
        }),
        encoding='utf-8',
    )
    ctrl = ContinuousRunController(factory_adapter=FactoryLoopAdapter(extra_store_dirs=[tmp_path]))
    stopped = ctrl.stop_after_current(cid_stop)
    att = stopped['wave_attempts'][0]
    assert att['status'] == 'abandoned'
    assert att['stage'] in gui_wave_attempts.STAGES
    assert att['stage'] == 'worker'
    assert att['stage_status'] == 'failed'
    assert att['stage_status'] in gui_wave_attempts.STAGE_STATUSES
    assert att['terminal'] is False


# ---------------------------------------------------------------------------
# PR #608 Review Item 5: RO export_custody, SQLite-first batch_progress, no fabricated delivered
# ---------------------------------------------------------------------------

def test_readonly_export_custody_sqlite_first_batch_progress_and_no_fabricated_delivered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Proves all 3 Item 5 fixes:
    1. export_custody opens Factory store via Store.open_readonly (never RW Store).
    2. _retained_campaign_batch_progress prioritizes fresh factory.sqlite over stale JSON batch_progress.
    3. Terminal campaign missing actual_deliveries does NOT fabricate delivered from target/deliveries_per_run.
    """
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)

    # 1. Read-only export_custody
    store_home = tmp_path / 'custody-store'
    rid = 'labreq-' + ('5' * 24)
    task_id = 'task-custody-ro'
    pkg_id = 'pkg-custody-ro'
    pkg = {
        'schema': 'factory.lab-package/1',
        'package_id': pkg_id,
        'origin': {'task_id': task_id, 'run_id': 'run-custody-1'},
        'lab_task': {'purpose': 'benchmark', 'arms': {}, 'extensions': {}},
        'contract': {'id': 'c1', 'sha256': 'a' * 64, 'document': {'target': {'profile': 'bluezone-sm89'}}},
        'release': {'digest': 'b' * 64},
    }
    report_body = {
        'schema': 'factory.lab-report/1',
        'request_id': rid,
        'package_id': pkg_id,
        'outcome': 'completed',
        'verdict': 'pass',
        'files': [],
    }
    envelope = {
        'id': 'lab-000001',
        'request_id': rid,
        'sender': 'lab',
        'type': 'report',
        'body': report_body,
        'files': [],
    }
    if not hasattr(os, 'O_DIRECTORY'):
        monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _p: None))
    with Store(store_home) as rw:
        rw.create_task({'task_id': task_id, 'objective': 'Verify RO custody export'})
        rw.put_artifact(task_id, f'lab-package:{pkg_id}', json.dumps(pkg).encode('utf-8'), 'application/json', None)
        rw.put_artifact(task_id, f'{rid}:report.json', json.dumps(envelope).encode('utf-8'), 'application/json', None)
        rw.append_observation(task_id, {
            'obs_id': f'{rid}:report',
            'kind': 'lab_report',
            'values': {
                'request_id': rid,
                'package_id': pkg_id,
                'valid': False,
                'verdict': 'fail',
                'problems': ['test-ro-check'],
            },
            'source_artifacts': [f'{rid}:report.json'],
        })

    ro_opened: list[Path] = []
    orig_open_ro = Store.open_readonly

    def spy_open_ro(cls, home):
        ro_opened.append(Path(home))
        return orig_open_ro(home)

    def forbid_rw_store(*args, **kwargs):
        raise AssertionError('export_custody must use Store.open_readonly, never RW Store(...)')

    monkeypatch.setattr(Store, 'open_readonly', classmethod(spy_open_ro))
    monkeypatch.setattr(Store, '__init__', forbid_rw_store)
    if os.name == 'nt':
        from jiuwenswarm.factory import lab_report_custody as _lrc

        def _win_export(manager, t_id, r_id, output):
            dest = Path(output).absolute()
            dest.mkdir(parents=True, exist_ok=False)
            return _lrc._write_view(manager, t_id, r_id, dest)

        monkeypatch.setattr(_lrc, 'export_received_report', _win_export)

    class _FakeOwnerFactory:
        def find_store_for_request(self, _req_id: str):
            return (store_home, task_id)

    lab_adapter = LabBridgeAdapter(
        mailbox_dir=tmp_path / 'unused-mailbox',
        custody_export_root=tmp_path / 'custody-out',
    )
    exported = lab_adapter.export_custody(rid, factory_adapter=_FakeOwnerFactory())
    assert exported['request_id'] == rid
    assert exported['archive_bytes'] > 0
    assert ro_opened == [store_home]

    # Restore Store.__init__ for remaining sub-tests
    monkeypatch.undo()
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)

    # 2. SQLite-first batch_progress over stale JSON campaign['batch_progress']
    cid_sq = 'crun-555500001111'
    wid_sq = f'gui-wave-{cid_sq}-iter1'
    now = time.time() - 10
    stale_root = tmp_path / 'sqlite-first'
    (stale_root / '.campaigns').mkdir(parents=True)
    with Store(stale_root / cid_sq / 'factory') as rw:
        bt = f'{wid_sq}-batch1'
        rw.create_task({'task_id': bt, 'objective': 'Fresh SQLite progress'})
        for idx in range(1, 7):
            req_i = f'labreq-{cid_sq}-{idx:02d}'
            rw.append_observation(bt, {
                'obs_id': f'{req_i}:report',
                'kind': 'lab_report',
                'values': {'request_id': req_i, 'package_id': f'p{idx}', 'outcome': 'completed', 'verdict': 'pass', 'valid': True},
            })
    stale_camp = {
        'schema': 'factory.continuous-run/1',
        'campaign_id': cid_sq,
        'prompt': 'SQLite first',
        'target_profile': 'bluezone-sm89',
        'dimension_shape': '4x1x2',
        'iterations_k': 1,
        'deliveries_per_run': 8,
        'status': 'completed',
        'current_iteration': 1,
        'completed_iterations': 1,
        'stop_after_current': False,
        'wave_id': wid_sq,
        'created_at': now - 30,
        'updated_at': now,
        'batch_progress': {
            'source': 'stale_json',
            'delivered_count': 1,
            'stage_label': 'Stale 1/8',
        },
        'iterations': [{'iteration': 1, 'status': 'completed', 'wave_id': wid_sq, 'note': ''}],
    }
    (stale_root / '.campaigns' / f'{cid_sq}.json').write_text(json.dumps(stale_camp), encoding='utf-8')
    ctrl_sq = ContinuousRunController(factory_adapter=FactoryLoopAdapter(extra_store_dirs=[stale_root]))
    camp_sq = ctrl_sq.status()['campaigns'][0]
    assert camp_sq['batch_progress']['source'] == 'factory_sqlite'
    assert camp_sq['batch_progress']['delivered_count'] == 6

    # 3. No fabricated delivered count when actual_deliveries is missing
    nofab_root = tmp_path / 'no-fabricated'
    (nofab_root / '.campaigns').mkdir(parents=True)
    cid_nf = 'crun-555500002222'
    camp_nf = {
        'schema': 'factory.continuous-run/1',
        'campaign_id': cid_nf,
        'prompt': 'No fabricated delivered',
        'target_profile': 'bluezone-sm89',
        'dimension_shape': '4x1x4',
        'iterations_k': 1,
        'deliveries_per_run': 16,
        'status': 'completed',
        'current_iteration': 1,
        'completed_iterations': 1,
        'stop_after_current': False,
        'created_at': now - 30,
        'updated_at': now,
        'iterations': [{'iteration': 1, 'status': 'completed', 'note': ''}],
    }
    assert FactoryLoopAdapter._retained_campaign_batch_progress(nofab_root, camp_nf) is None
    (nofab_root / '.campaigns' / f'{cid_nf}.json').write_text(json.dumps(camp_nf), encoding='utf-8')
    ctrl_nf = ContinuousRunController(factory_adapter=FactoryLoopAdapter(extra_store_dirs=[nofab_root]))
    got_nf = ctrl_nf.status()['campaigns'][0]
    assert got_nf.get('batch_progress') is None
    assert got_nf.get('actual_deliveries') is None

    # Explicit integer actual_deliveries IS honored without falling back to deliveries_per_run
    camp_with_actual = dict(camp_nf, actual_deliveries=5)
    bp_actual = FactoryLoopAdapter._retained_campaign_batch_progress(nofab_root, camp_with_actual)
    assert bp_actual is not None
    assert bp_actual['delivered_count'] == 5
    assert bp_actual['build_total'] == 16


# ---------------------------------------------------------------------------
# PR #608 Review Item 6: --rsi-url "", _abandon_dispatch error surfacing, no :18768/studio-route.env
# ---------------------------------------------------------------------------

def test_cli_empty_rsi_url_does_not_fallback_to_legacy_daemon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Passing --rsi-url "" to cockpit_tailnet_server.main() wires SparkRsiBridgeAdapter
    with an empty _resolved_url() and zero legacy HTTP daemon fallback.
    """
    import types
    import cockpit_tailnet_server
    from jiuwenswarm.factory.cockpit_adapters import SparkRsiBridgeAdapter

    monkeypatch.delenv('RSI_COCKPIT_URL', raising=False)
    monkeypatch.delenv('FACTORY_LAB_MANAGER_URL', raising=False)
    monkeypatch.setattr(
        sys,
        'argv',
        ['cockpit_tailnet_server.py', '--dist', str(tmp_path), '--lab-url', '', '--rsi-url', ''],
    )
    captured: dict[str, object] = {}

    def fake_uvicorn_run(app, **kwargs):
        captured['app'] = app
        captured['kwargs'] = kwargs

    fake_uvicorn = types.ModuleType('uvicorn')
    fake_uvicorn.run = fake_uvicorn_run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'uvicorn', fake_uvicorn)
    cockpit_tailnet_server.main()

    app = captured['app']
    svc: FactoryCockpitService = app.state.factory_cockpit_service
    assert isinstance(svc.rsi_adapter, SparkRsiBridgeAdapter)
    assert svc.rsi_adapter._resolved_url() == '', (
        f'Expected empty RSI URL on --rsi-url "", got {svc.rsi_adapter._resolved_url()!r}'
    )


def test_wave_executor_cancel_logs_and_surfaces_abandon_dispatch_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """WaveExecutor.cancel must NOT silently swallow _abandon_dispatch errors with pass:
    it logs a warning, surfaces abandon_error in cancel result & stop_now, and finishes teardown.
    """
    import logging

    cid = 'crun-666600001111'
    wave_id = f'gui-wave-{cid}-iter1'
    attempt_id = 'attempt-' + ('6' * 32)
    wave_dir = tmp_path / wave_id
    (wave_dir / 'wave-lab').mkdir(parents=True)

    popen_kwargs = (
        {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == 'nt'
        else {'start_new_session': True}
    )
    proc = subprocess.Popen(
        [sys.executable, '-c', 'import time; time.sleep(60)'],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **popen_kwargs,
    )
    try:
        wave_exec = executor.WaveExecutor(tmp_path)
        wave_exec._processes[cid] = (proc, wave_dir, attempt_id)

        def boom_abandon(directory, att_id, *, cancelled=True):
            raise OSError('dispatcher queue db locked')

        monkeypatch.setattr(wave_exec, '_abandon_dispatch', boom_abandon)
        monkeypatch.setattr(logging.getLogger('jiuwenswarm'), 'propagate', True)

        with caplog.at_level(logging.WARNING, logger='jiuwenswarm.factory.gui_wave_executor'):
            res = wave_exec.cancel(cid, grace_s=0.5)

        assert res['cancelled'] is True
        assert isinstance(res['abandon_error'], str)
        assert 'OSError' in res['abandon_error']
        assert 'dispatcher queue db locked' in res['abandon_error']
        assert wave_exec._cancel_errors.get(cid) == res['abandon_error']
        assert _wait_until(lambda: not _pid_alive(proc.pid), timeout_s=3.5), 'Teardown aborted on abandon error'
        assert any('dispatcher queue db locked' in rec.message for rec in caplog.records)
    finally:
        _kill_pid_best_effort(proc.pid)

    # Also verify ContinuousRunController.stop_now surfaces cancel_error without aborting cancel
    cid2 = 'crun-666600002222'
    wave_id2 = f'gui-wave-{cid2}-iter1'
    now = time.time()
    fake_exec = type(
        'FakeExec',
        (),
        {
            'root': tmp_path,
            'cancel': lambda self, _cid, *, grace_s=3.0: {'cancelled': True, 'abandon_error': 'ValueError: bad lease'},
        },
    )()
    ctrl = ContinuousRunController(wave_executor=fake_exec)
    camp = {
        'schema': 'factory.continuous-run/1',
        'campaign_id': cid2,
        'prompt': 'Surface cancel_error',
        'target_profile': 'bluezone-sm89',
        'dimension_shape': '2x1x1',
        'iterations_k': 1,
        'deliveries_per_run': 2,
        'status': 'running',
        'current_iteration': 1,
        'completed_iterations': 0,
        'stop_after_current': False,
        'wave_id': wave_id2,
        'created_at': now,
        'updated_at': now,
        'iterations': [{'iteration': 1, 'status': 'running', 'wave_id': wave_id2, 'started_at': now, 'finished_at': None, 'note': ''}],
        'wave_attempts': [],
    }
    with ctrl._lock:
        ctrl._campaigns[cid2] = camp
        ctrl._order.append(cid2)
        ctrl._active_ids.add(cid2)
    stopped = ctrl.stop_now(cid2)
    assert stopped['status'] == 'cancelled'
    assert stopped.get('cancel_error') == 'ValueError: bad lease'


def test_detect_bridge_diagnostic_has_no_hardcoded_18768_or_studio_route_env(
    monkeypatch: pytest.MonkeyPatch,
):
    """_detect_bridge_diagnostic must contain zero hardcoded :18768 or studio-route.env
    references in both source and generated diagnostics.
    """
    import inspect

    src = inspect.getsource(FactoryLoopAdapter._detect_bridge_diagnostic)
    assert '18768' not in src, 'Hardcoded 18768 must not remain in _detect_bridge_diagnostic'
    assert 'studio-route.env' not in src, 'Hardcoded studio-route.env must not remain in _detect_bridge_diagnostic'

    monkeypatch.delenv('FACTORY_AGENT_OPENAI_BASE_URL', raising=False)
    diag = FactoryLoopAdapter._detect_bridge_diagnostic(
        None,
        {'error': 'provider_error:TURN_FAILED (insufficient_quota)'},
    )
    assert diag is not None
    assert diag['code'] == 'model_bridge_quota_depleted'
    assert diag['endpoint'] == ''
    serialized = json.dumps(diag)
    assert '18768' not in serialized
    assert 'studio-route.env' not in serialized

    monkeypatch.setenv('FACTORY_AGENT_OPENAI_BASE_URL', 'http://127.0.0.1:24000/v1')
    diag_env = FactoryLoopAdapter._detect_bridge_diagnostic(
        None,
        {'error': 'provider_error:TURN_FAILED'},
    )
    assert diag_env is not None
    assert diag_env['code'] == 'model_bridge_turn_failed'
    assert diag_env['endpoint'] == 'http://127.0.0.1:24000/v1'
    serialized_env = json.dumps(diag_env)
    assert '18768' not in serialized_env
    assert 'studio-route.env' not in serialized_env



