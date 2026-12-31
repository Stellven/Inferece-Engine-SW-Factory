"""DGX Spark hardware time-sharing isolation gate & crash-safe PGID lease manager (adapters/hw_gate.py).

Implements:
  - Phase A <-> Phase B dual-model stop/unload & restore with health polling (F07, F10).
  - Hard clear-out verification: 0 active GPU compute processes AND MemAvailable >= 108 GiB.
  - Phase A pre-build OOM headroom probe: MemAvailable >= 18 GiB (F11).
  - Exclusive GpuLeaseRecord & persisted PGID in existing ``lab-dispatch.sqlite`` (zero DDL edits).
  - Crash-safe ``HARD_STOP`` / startup orphan recovery via ``os.killpg`` (SIGTERM -> 3s -> SIGKILL, F14).
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
import datetime as dt
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence

from ..contracts import (
    ACTIVE_GPU_PROCS_REQUIRED,
    GpuLeaseRecord,
    MEM_AVAILABLE_MIN_GIB,
    PHASE_A_MIN_BUILD_MEM_GIB,
    RsiPhase,
    TARGET_PROFILE_SPARK,
)

# Exact M2 lab_dispatcher.py compatible fallback schema when lab-dispatch.sqlite is fresh
_COMPAT_DISPATCH_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT NOT NULL UNIQUE,
    campaign_id TEXT NOT NULL,
    wave_id TEXT NOT NULL,
    target_profile TEXT NOT NULL,
    model_id TEXT NOT NULL,
    priority INTEGER NOT NULL,
    payload TEXT NOT NULL,
    required_gpus INTEGER NOT NULL CHECK (required_gpus > 0),
    state TEXT NOT NULL CHECK (state IN ('queued', 'leased', 'running', 'completed', 'failed', 'cancelled')),
    assigned_target TEXT,
    assigned_gpus TEXT NOT NULL DEFAULT '[]',
    receipt TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    leased_at TEXT,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS jobs_dispatch_order ON jobs(state, priority DESC);
CREATE TABLE IF NOT EXISTS gpu_leases (
    target_id TEXT NOT NULL,
    gpu_id TEXT NOT NULL,
    job_id TEXT NOT NULL REFERENCES jobs(job_id),
    PRIMARY KEY(target_id, gpu_id)
);
CREATE INDEX IF NOT EXISTS gpu_leases_job ON gpu_leases(job_id);
"""


def _iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def read_mem_available_gib(meminfo_path: str | Path = '/proc/meminfo') -> float | None:
    """Read Linux ``MemAvailable`` from ``/proc/meminfo`` in GiB."""
    path = Path(meminfo_path)
    if not path.is_file():
        return None
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.startswith('MemAvailable:'):
                parts = line.split()
                kib = float(parts[1])
                return round(kib / (1024.0 * 1024.0), 3)
    except (IndexError, OSError, ValueError):
        return None
    return None


def read_active_gpu_compute_procs(timeout_s: float = 8.0) -> list[dict[str, Any]] | None:
    """Query ``nvidia-smi`` for active compute processes on the GPU."""
    try:
        proc = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    if proc.returncode != 0:
        return None
    items: list[dict[str, Any]] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        pid_part, _, name_part = line.partition(',')
        try:
            pid = int(pid_part.strip())
        except ValueError:
            continue
        items.append({'pid': pid, 'process_name': name_part.strip()})
    return items


def check_phase_a_build_headroom(
    *,
    min_gib: float = PHASE_A_MIN_BUILD_MEM_GIB,
    mem_probe_fn: Callable[[], float | None] = read_mem_available_gib,
) -> tuple[bool, float | None, str]:
    """Verify ``MemAvailable >= 18 GiB`` before starting SM121 compilation in Phase A (F11)."""
    mem_gib = mem_probe_fn()
    if mem_gib is None:
        return True, None, 'meminfo_unavailable_non_linux'
    if mem_gib < min_gib:
        return (
            False,
            mem_gib,
            f'Phase A build OOM guard triggered: MemAvailable={mem_gib:.2f} GiB < {min_gib:.2f} GiB',
        )
    return True, mem_gib, 'ok'


def _pgid_alive(pgid: int) -> bool:
    if pgid <= 1:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # On macOS/BSD, killpg on an exited zombie session leader raises EPERM.
        proc = subprocess.run(
            ['ps', '-o', 'stat=', '-g', str(pgid)],
            capture_output=True,
            text=True,
            check=False,
        )
        states = [s.strip() for s in proc.stdout.splitlines() if s.strip()]
        return any(not s.startswith('Z') for s in states)
    proc = subprocess.run(
        ['ps', '-o', 'stat=', '-g', str(pgid)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        states = [s.strip() for s in proc.stdout.splitlines() if s.strip()]
        if states and all(s.startswith('Z') for s in states):
            return False
    return True


def terminate_process_group(
    pgid: int,
    *,
    grace_s: float = 3.0,
    killpg_fn: Callable[[int, int], None] = os.killpg,
    alive_fn: Callable[[int], bool] = _pgid_alive,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Send SIGTERM -> wait ``grace_s`` -> SIGKILL to ``pgid`` safely."""
    if pgid <= 1:
        return {'pgid': pgid, 'signaled': False, 'reason': 'invalid_pgid'}
    try:
        own_pgid = os.getpgrp()
    except OSError:
        own_pgid = -1
    if pgid == own_pgid:
        return {'pgid': pgid, 'signaled': False, 'reason': 'refused_self_pgid'}

    sent_signals: list[str] = []
    try:
        killpg_fn(pgid, signal.SIGTERM)
        sent_signals.append('SIGTERM')
    except ProcessLookupError:
        return {'pgid': pgid, 'signaled': False, 'signals': sent_signals, 'reclaimed': True}
    except PermissionError as exc:
        if not alive_fn(pgid):
            return {'pgid': pgid, 'signaled': False, 'signals': sent_signals, 'reclaimed': True}
        return {'pgid': pgid, 'signaled': False, 'signals': sent_signals, 'reclaimed': False, 'error': str(exc)}

    deadline = time.monotonic() + max(0.0, float(grace_s))
    while time.monotonic() < deadline:
        if not alive_fn(pgid):
            return {'pgid': pgid, 'signaled': True, 'signals': sent_signals, 'reclaimed': True}
        sleep_fn(min(0.1, max(0.01, deadline - time.monotonic())))

    if alive_fn(pgid):
        try:
            killpg_fn(pgid, signal.SIGKILL)
            sent_signals.append('SIGKILL')
        except (ProcessLookupError, PermissionError):
            pass
    return {'pgid': pgid, 'signaled': True, 'signals': sent_signals, 'reclaimed': not alive_fn(pgid)}


@dataclass(frozen=True)
class ClearOutStatus:
    passed: bool
    mem_available_gib: float | None
    active_gpu_procs: int | None
    alert: str | None
    lease: GpuLeaseRecord | None


@contextmanager
def _open_dispatch_db(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA synchronous=FULL')
        conn.execute('PRAGMA busy_timeout=30000')
        conn.execute('PRAGMA foreign_keys=ON')
        conn.executescript(_COMPAT_DISPATCH_SCHEMA)
        conn.execute('BEGIN IMMEDIATE')
        try:
            yield conn
            conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
    finally:
        conn.close()


def hard_stop_and_reclaim(
    dispatch_db_path: str | Path,
    *,
    worktree_dirs: Sequence[str | Path] = (),
    grace_s: float = 3.0,
    killpg_fn: Callable[[int, int], None] = os.killpg,
    alive_fn: Callable[[int], bool] = _pgid_alive,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Reclaim persisted PGIDs, release ``rsi-phase-b-%`` GPU leases, and clean dirty worktrees (F14)."""
    db_path = Path(dispatch_db_path).expanduser().resolve()
    killed_pgids: list[dict[str, Any]] = []
    released_jobs: list[str] = []

    if db_path.is_file():
        with _open_dispatch_db(db_path) as conn:
            rows = conn.execute(
                "SELECT job_id, payload, receipt FROM jobs "
                "WHERE target_profile=? AND job_id LIKE 'rsi-phase-b-%' "
                "AND state IN ('queued', 'leased', 'running')",
                (TARGET_PROFILE_SPARK,),
            ).fetchall()
            seen_pgids: set[int] = set()
            stamp = _iso_now()
            for r in rows:
                jid = str(r['job_id'])
                for col in ('payload', 'receipt'):
                    if not r[col]:
                        continue
                    try:
                        meta = json.loads(r[col])
                    except ValueError:
                        continue
                    if isinstance(meta, dict) and isinstance(meta.get('pgid'), int) and not isinstance(
                        meta.get('pgid'), bool
                    ):
                        pgid = int(meta['pgid'])
                        if pgid > 1 and pgid not in seen_pgids:
                            seen_pgids.add(pgid)
                            killed_pgids.append(
                                terminate_process_group(
                                    pgid,
                                    grace_s=grace_s,
                                    killpg_fn=killpg_fn,
                                    alive_fn=alive_fn,
                                    sleep_fn=sleep_fn,
                                )
                            )
                conn.execute('DELETE FROM gpu_leases WHERE job_id=?', (jid,))
                conn.execute(
                    "UPDATE jobs SET state='cancelled', error='HARD_STOP reclaimed', "
                    'updated_at=?, finished_at=? WHERE job_id=?',
                    (stamp, stamp, jid),
                )
                released_jobs.append(jid)

    cleaned_worktrees: list[str] = []
    for wt in worktree_dirs:
        wt_path = Path(wt)
        if (wt_path / '.git').exists():
            subprocess.run(['git', '-C', str(wt_path), 'reset', '--hard'], check=False, capture_output=True)
            subprocess.run(['git', '-C', str(wt_path), 'clean', '-fdx'], check=False, capture_output=True)
            cleaned_worktrees.append(str(wt_path))

    return {
        'killed_pgids': killed_pgids,
        'released_jobs': released_jobs,
        'cleaned_worktrees': cleaned_worktrees,
    }


def _default_health_probe(health_url: str, timeout_s: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(health_url, timeout=timeout_s) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


class HardwareIsolationGate:
    """Manages Phase A <-> Phase B clear-out barrier and ``lab-dispatch.sqlite`` exclusive GPU lease."""

    def __init__(
        self,
        dispatch_db_path: str | Path,
        *,
        gpu_id: str = '0',
        stop_models_fn: Callable[[], None] | None = None,
        start_models_fn: Callable[[], None] | None = None,
        managed_model_pgids_fn: Callable[[], Sequence[int]] | None = None,
        mem_probe_fn: Callable[[], float | None] = read_mem_available_gib,
        gpu_procs_probe_fn: Callable[[], list[dict[str, Any]] | None] = read_active_gpu_compute_procs,
        health_urls: Sequence[str] = ('http://127.0.0.1:18081/health', 'http://127.0.0.1:18082/health'),
        health_probe_fn: Callable[[str], bool] | None = None,
        poll_retries: int = 3,
        poll_interval_s: float = 5.0,
        restore_timeout_s: float = 120.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        killpg_fn: Callable[[int, int], None] = os.killpg,
    ):
        self.dispatch_db = Path(dispatch_db_path).expanduser().resolve()
        self.gpu_id = gpu_id
        self._stop_models_fn = stop_models_fn
        self._start_models_fn = start_models_fn
        self._managed_model_pgids_fn = managed_model_pgids_fn
        self._mem_probe = mem_probe_fn
        self._gpu_probe = gpu_procs_probe_fn
        self._health_urls = tuple(health_urls)
        self._health_probe = health_probe_fn or _default_health_probe
        self.poll_retries = max(1, int(poll_retries))
        self.poll_interval_s = float(poll_interval_s)
        self.restore_timeout_s = float(restore_timeout_s)
        self._sleep = sleep_fn
        self._killpg = killpg_fn

    def _run_configured_cmd(self, env_key: str) -> None:
        cmd = (os.environ.get(env_key) or '').strip()
        if cmd:
            subprocess.run(cmd, shell=True, check=True, timeout=120)

    def enter_phase_b(
        self,
        *,
        campaign_id: str,
        wave_id: str,
        eval_pgid: int | None = None,
        min_mem_gib: float = MEM_AVAILABLE_MIN_GIB,
    ) -> ClearOutStatus:
        """Stop resident models, verify ``0`` GPU procs & ``MemAvailable >= 108 GiB``, and lock GPU lease (F07)."""
        if self._stop_models_fn is not None:
            self._stop_models_fn()
        else:
            self._run_configured_cmd('SPARK_RSI_STOP_MODELS_CMD')

        last_mem: float | None = None
        last_procs: int | None = None

        for attempt in range(self.poll_retries):
            procs = self._gpu_probe()
            mem = self._mem_probe()
            last_procs = len(procs) if procs is not None else None
            last_mem = mem
            if last_procs == ACTIVE_GPU_PROCS_REQUIRED and last_mem is not None and last_mem >= min_mem_gib:
                lease = self._acquire_lease(
                    campaign_id=campaign_id,
                    wave_id=wave_id,
                    pgid=eval_pgid,
                    mem_gib=last_mem,
                    gpu_procs=last_procs,
                )
                return ClearOutStatus(
                    passed=True,
                    mem_available_gib=last_mem,
                    active_gpu_procs=last_procs,
                    alert=None,
                    lease=lease,
                )
            if attempt < self.poll_retries - 1 and self.poll_interval_s > 0:
                self._sleep(self.poll_interval_s)

        # Escalation: SIGKILL any lingering managed model service PGIDs, then re-probe once (F07)
        if self._managed_model_pgids_fn is not None:
            for mpgid in self._managed_model_pgids_fn():
                if mpgid > 1:
                    try:
                        self._killpg(mpgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            procs = self._gpu_probe()
            mem = self._mem_probe()
            last_procs = len(procs) if procs is not None else None
            last_mem = mem
            if last_procs == ACTIVE_GPU_PROCS_REQUIRED and last_mem is not None and last_mem >= min_mem_gib:
                lease = self._acquire_lease(
                    campaign_id=campaign_id,
                    wave_id=wave_id,
                    pgid=eval_pgid,
                    mem_gib=last_mem,
                    gpu_procs=last_procs,
                )
                return ClearOutStatus(
                    passed=True,
                    mem_available_gib=last_mem,
                    active_gpu_procs=last_procs,
                    alert=None,
                    lease=lease,
                )

        alert = (
            f'HW_GATE_BLOCKED: active_gpu_procs={last_procs} (required 0), '
            f'MemAvailable={last_mem} GiB (required >={min_mem_gib:.1f} GiB)'
        )
        return ClearOutStatus(
            passed=False,
            mem_available_gib=last_mem,
            active_gpu_procs=last_procs,
            alert=alert,
            lease=None,
        )

    def _acquire_lease(
        self,
        *,
        campaign_id: str,
        wave_id: str,
        pgid: int | None,
        mem_gib: float,
        gpu_procs: int,
    ) -> GpuLeaseRecord:
        job_id = f'rsi-phase-b-{campaign_id}-{wave_id}'
        stamp = _iso_now()
        payload = {
            'phase': RsiPhase.PHASE_B.value,
            'pgid': pgid,
            'mem_available_gib': mem_gib,
            'active_gpu_procs': gpu_procs,
            'clear_out_passed': True,
        }
        with _open_dispatch_db(self.dispatch_db) as conn:
            # Clear stale lease on target gpu if owned by completed/cancelled/failed job
            existing = conn.execute(
                'SELECT l.job_id, j.state FROM gpu_leases l '
                'LEFT JOIN jobs j ON j.job_id = l.job_id '
                'WHERE l.target_id=? AND l.gpu_id=?',
                (TARGET_PROFILE_SPARK, self.gpu_id),
            ).fetchone()
            if existing is not None and existing['job_id'] != job_id:
                if existing['state'] in {'leased', 'running'}:
                    raise RuntimeError(
                        f'GPU {self.gpu_id} on {TARGET_PROFILE_SPARK} is already leased by {existing["job_id"]}'
                    )
                conn.execute(
                    'DELETE FROM gpu_leases WHERE target_id=? AND gpu_id=? AND job_id=?',
                    (TARGET_PROFILE_SPARK, self.gpu_id, existing['job_id']),
                )
            payload_json = json.dumps(payload, sort_keys=True)
            gpus_json = json.dumps([self.gpu_id])
            conn.execute(
                'INSERT INTO jobs '
                '(job_id, campaign_id, wave_id, target_profile, model_id, priority, payload, '
                'required_gpus, state, assigned_target, assigned_gpus, receipt, error, '
                'created_at, updated_at, leased_at, started_at, finished_at) '
                "VALUES (?, ?, ?, ?, 'phase-b-oracle', 100, ?, 1, 'running', ?, ?, ?, NULL, ?, ?, ?, ?, NULL) "
                'ON CONFLICT(job_id) DO UPDATE SET '
                'campaign_id=excluded.campaign_id, '
                'wave_id=excluded.wave_id, '
                'target_profile=excluded.target_profile, '
                'model_id=excluded.model_id, '
                'priority=excluded.priority, '
                'payload=excluded.payload, '
                'required_gpus=excluded.required_gpus, '
                "state='running', "
                'assigned_target=excluded.assigned_target, '
                'assigned_gpus=excluded.assigned_gpus, '
                'receipt=excluded.receipt, '
                'error=NULL, '
                'updated_at=excluded.updated_at, '
                'leased_at=excluded.leased_at, '
                'started_at=excluded.started_at, '
                'finished_at=NULL',
                (
                    job_id,
                    campaign_id,
                    wave_id,
                    TARGET_PROFILE_SPARK,
                    payload_json,
                    TARGET_PROFILE_SPARK,
                    gpus_json,
                    payload_json,
                    stamp,
                    stamp,
                    stamp,
                    stamp,
                ),
            )
            conn.execute(
                'INSERT INTO gpu_leases (target_id, gpu_id, job_id) VALUES (?, ?, ?) '
                'ON CONFLICT(target_id, gpu_id) DO UPDATE SET job_id=excluded.job_id',
                (TARGET_PROFILE_SPARK, self.gpu_id, job_id),
            )
        return GpuLeaseRecord(
            target_id=TARGET_PROFILE_SPARK,
            gpu_id=self.gpu_id,
            job_id=job_id,
            holder=campaign_id,
            phase=RsiPhase.PHASE_B.value,
            pgid=pgid,
            mem_available_gib=mem_gib,
            active_gpu_procs=gpu_procs,
            clear_out_passed=True,
            hw_gate_alert=None,
            updated_at=time.time(),
        )

    def update_persisted_pgid(self, job_id: str, pgid: int | None) -> None:
        """Persist active Phase B subprocess group ``PGID`` in ``lab-dispatch.sqlite``."""
        stamp = _iso_now()
        with _open_dispatch_db(self.dispatch_db) as conn:
            row = conn.execute('SELECT payload, receipt FROM jobs WHERE job_id=?', (job_id,)).fetchone()
            if row is None:
                return
            payload = json.loads(row['payload']) if row['payload'] else {}
            receipt = json.loads(row['receipt']) if row['receipt'] else {}
            payload['pgid'] = pgid
            receipt['pgid'] = pgid
            conn.execute(
                'UPDATE jobs SET payload=?, receipt=?, updated_at=? WHERE job_id=?',
                (json.dumps(payload, sort_keys=True), json.dumps(receipt, sort_keys=True), stamp, job_id),
            )

    def restore_phase_a(self, *, job_id: str | None = None, max_attempts: int = 3) -> tuple[bool, str]:
        """Release GPU lease and restart resident GGUF services with backoff health probes (F10)."""
        stamp = _iso_now()
        if self.dispatch_db.is_file():
            with _open_dispatch_db(self.dispatch_db) as conn:
                if job_id:
                    target_rows = conn.execute(
                        "SELECT job_id, payload FROM jobs WHERE job_id=? AND job_id LIKE 'rsi-phase-b-%'",
                        (job_id,),
                    ).fetchall()
                else:
                    target_rows = conn.execute(
                        "SELECT job_id, payload FROM jobs "
                        "WHERE target_profile=? AND job_id LIKE 'rsi-phase-b-%' "
                        "AND state IN ('leased', 'running')",
                        (TARGET_PROFILE_SPARK,),
                    ).fetchall()
                for r in target_rows:
                    jid = str(r['job_id'])
                    prev_payload = json.loads(r['payload']) if r['payload'] else {}
                    final_receipt = {
                        **(prev_payload if isinstance(prev_payload, dict) else {}),
                        'phase': RsiPhase.PHASE_A.value,
                        'pgid': None,
                        'clear_out_passed': True,
                    }
                    conn.execute('DELETE FROM gpu_leases WHERE job_id=?', (jid,))
                    conn.execute(
                        "UPDATE jobs SET state='completed', receipt=?, updated_at=?, finished_at=? WHERE job_id=?",
                        (json.dumps(final_receipt, sort_keys=True), stamp, stamp, jid),
                    )
                if not job_id:
                    conn.execute(
                        "DELETE FROM gpu_leases WHERE target_id=? AND job_id LIKE 'rsi-phase-b-%'",
                        (TARGET_PROFILE_SPARK,),
                    )

        has_starter = self._start_models_fn is not None or bool(
            (os.environ.get('SPARK_RSI_START_MODELS_CMD') or '').strip()
        )
        for attempt in range(1, max(1, int(max_attempts)) + 1):
            try:
                if self._start_models_fn is not None:
                    self._start_models_fn()
                elif has_starter:
                    self._run_configured_cmd('SPARK_RSI_START_MODELS_CMD')
                else:
                    return True, 'phase_a_lease_released_no_managed_starter'

                if not self._health_urls:
                    return True, 'phase_a_models_started'

                deadline = time.monotonic() + max(0.2, self.restore_timeout_s / max_attempts)
                while True:
                    if all(self._health_probe(u) for u in self._health_urls):
                        return True, f'phase_a_models_healthy(attempt={attempt})'
                    if time.monotonic() >= deadline:
                        break
                    self._sleep(min(0.5, max(0.02, deadline - time.monotonic())))
            except Exception as exc:
                last_err = str(exc)
            else:
                last_err = 'health_probe_timeout'

            if attempt < max_attempts:
                self._sleep(min(4.0, 0.2 * (2 ** (attempt - 1))))

        return False, f'Failed to restore Phase A resident models after {max_attempts} attempts: {last_err}'
