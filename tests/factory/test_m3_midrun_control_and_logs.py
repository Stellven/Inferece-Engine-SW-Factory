"""Tests for Task 2: scheduler.replan plan_patch, live worker.log streaming, and persisted external worker teardown."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from jiuwenswarm.factory import api, gui_wave_executor as executor, scheduler_actions
from jiuwenswarm.factory.cockpit_adapters import ContinuousRunController, FactoryLoopAdapter


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_until(pred, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return bool(pred())


def test_api_dispatch_scheduler_replan_accepts_and_forwards_plan_patch(monkeypatch):
    captured = {}

    def fake_request_replan(store, task_id, node_id, reason, evidence_ids, *, turn=None, plan_patch=None):
        captured.update(
            task_id=task_id,
            node_id=node_id,
            reason=reason,
            evidence_ids=evidence_ids,
            turn=turn,
            plan_patch=plan_patch,
        )
        return {'admitted': True, 'outcome': 'replan_requested', 'request_id': 'obs-1'}

    monkeypatch.setattr(scheduler_actions, 'request_replan', fake_request_replan)
    monkeypatch.setenv('FACTORY_AGENT_ROLE', 'scheduler')
    monkeypatch.setenv('FACTORY_SCHEDULER_TURN', 'turn-1.token')

    class _FakeStore:
        def get_task(self, tid):
            return {'task_id': tid, 'allowed_effects': []}

    patch = {'update': [{'node_id': 'n2', 'patch': {'objective': 'Updated objective'}}]}
    out = api.dispatch(
        _FakeStore(),
        'task-1',
        'scheduler.replan',
        {
            'inputs': {
                'node_id': 'n1',
                'reason': 'Adjust node objective',
                'evidence_ids': ['obs-ev-1'],
                'plan_patch': patch,
            }
        },
    )
    assert out['result']['admitted'] is True
    assert captured['plan_patch'] == patch
    assert captured['turn'] == 'turn-1.token'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX wave executor test')
def test_wave_executor_streams_worker_log_live_and_without_64k_truncation(tmp_path: Path):
    gate = tmp_path / 'release.gate'
    worker = executor.WaveExecutor(tmp_path)
    campaign = {'campaign_id': 'crun-1234567890ab'}
    spec = {'target_profile': 'bluezone-sm89', 'bluezone_resident': True}
    wave_dir = tmp_path / 'gui-wave-crun-1234567890ab-iter1'
    log_path = wave_dir / 'worker.log'

    # Print a live marker before waiting on gate, then emit >80 KiB so we prove zero 64 KiB truncation.
    script = f"""
import json, pathlib, sys, time
wave = json.loads(pathlib.Path(sys.argv[1]).read_text())['wave_id']
print('LIVE_MARKER_BEFORE_EXIT', flush=True)
gate = pathlib.Path({str(gate)!r})
deadline = time.monotonic() + 10.0
while not gate.exists() and time.monotonic() < deadline:
    time.sleep(0.02)
print('BULK_START', flush=True)
for i in range(1200):
    print(f'line-{{i:04d}} ' + ('x' * 70), flush=True)
print('BULK_END', flush=True)
pathlib.Path(sys.argv[2]).write_text(json.dumps({{'status': 'awaiting_lifecycle', 'wave_id': wave}}))
"""
    errors: list[Exception] = []

    def runner():
        try:
            worker.run(campaign, 1, spec, [sys.executable, '-c', script])
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=runner, daemon=True)
    t.start()
    try:
        # Must be readable on disk BEFORE the worker exits!
        assert _wait_until(lambda: log_path.is_file() and 'LIVE_MARKER_BEFORE_EXIT' in log_path.read_text(encoding='utf-8'), timeout_s=5.0)
        assert t.is_alive(), 'Worker should still be running when LIVE_MARKER_BEFORE_EXIT is observed on disk'
    finally:
        gate.write_text('go', encoding='utf-8')
        t.join(timeout=10.0)

    assert not errors, errors
    full_text = log_path.read_text(encoding='utf-8')
    assert len(full_text.encode('utf-8')) > 80_000
    assert 'LIVE_MARKER_BEFORE_EXIT' in full_text
    assert 'BULK_START' in full_text
    assert 'BULK_END' in full_text


@pytest.mark.skipif(os.name == 'nt', reason='POSIX process group teardown test')
@pytest.mark.parametrize('ignore_sigterm', [False, True])
def test_stop_now_terminates_persisted_external_worker_reclaims_pid_and_abandons_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ignore_sigterm: bool,
):
    monkeypatch.delenv('FACTORY_EXTRA_SCHEDULER_HOMES', raising=False)
    cid = 'crun-598000000099' if not ignore_sigterm else 'crun-598000000098'
    wave_id = f'gui-wave-{cid}-iter1'
    attempt_id = 'attempt-' + ('9' * 32)
    wave_dir = tmp_path / wave_id
    (wave_dir / 'wave-lab').mkdir(parents=True, exist_ok=True)
    lock_path = tmp_path / f'.gui-wave-{wave_id}.lock'
    ready_file = tmp_path / 'ready.flag'
    grandchild_file = tmp_path / 'gc.pid'

    worker_code = (
        'import fcntl, os, pathlib, signal, subprocess, sys, time\n'
        + ('signal.signal(signal.SIGTERM, signal.SIG_IGN)\n' if ignore_sigterm else '')
        + f'fh = pathlib.Path({str(lock_path)!r}).open("wb")\n'
        'fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
        'gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
        f'pathlib.Path({str(grandchild_file)!r}).write_text(str(gc.pid), encoding="utf-8")\n'
        f'pathlib.Path({str(ready_file)!r}).write_text("ok", encoding="utf-8")\n'
        'time.sleep(60)\n'
    )
    child = subprocess.Popen(
        [sys.executable, '-c', worker_code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    gc_pid = 0
    try:
        assert _wait_until(lambda: ready_file.is_file() and grandchild_file.is_file(), timeout_s=5.0)
        gc_pid = int(grandchild_file.read_text(encoding='utf-8').strip())
        assert _pid_alive(child.pid) and _pid_alive(gc_pid)

        now = time.time() - 10
        camp_path = tmp_path / '.campaigns' / f'{cid}.json'
        camp_path.parent.mkdir(parents=True, exist_ok=True)
        camp_path.write_text(json.dumps({
            'schema': 'factory.continuous-run/1',
            'campaign_id': cid,
            'prompt': 'Spark persisted stop test',
            'target_profile': 'spark-gb10',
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
        }), encoding='utf-8')
        pid_file = wave_dir / 'worker-pid.json'
        pid_file.write_text(json.dumps({
            'pid': child.pid,
            'pgid': child.pid,
            'campaign_id': cid,
            'wave_id': wave_id,
            'attempt_id': attempt_id,
            'started_at': now,
        }), encoding='utf-8')

        abandoned: list[tuple[Path, str | None, bool]] = []
        monkeypatch.setattr(
            executor.WaveExecutor,
            '_abandon_dispatch',
            staticmethod(lambda d, aid, *, cancelled=True: abandoned.append((Path(d), aid, bool(cancelled)))),
        )

        # Fresh controller with empty in-memory _campaigns (simulating Cockpit restart)
        controller = ContinuousRunController(factory_adapter=FactoryLoopAdapter(extra_store_dirs=[tmp_path]))
        res = controller.stop_now(cid, grace_s=0.3)

        assert res['status'] == 'cancelled'
        assert res.get('worker_alive_external') is None
        assert res.get('cancel_state') is None
        assert res['iterations'][0]['status'] == 'cancelled'
        assert res['iterations'][1]['status'] == 'skipped'
        assert res['wave_attempts'][0]['status'] == 'abandoned'
        assert not pid_file.exists()
        assert abandoned == [(wave_dir, attempt_id, True)]
        # Reap child in parent test process if still unreaped
        try:
            child.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass
        assert not _pid_alive(child.pid)
        assert _wait_until(lambda: not _pid_alive(gc_pid), timeout_s=3.0)
    finally:
        for p in (child.pid, gc_pid):
            if p > 0:
                try:
                    os.kill(p, 9)
                except OSError:
                    pass
