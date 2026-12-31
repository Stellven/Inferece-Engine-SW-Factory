"""Read-only CQRS Blackboard & WaveAttributionCard projector (PY_BLACKBOARD_PROJECTOR).

Strictly read-only:
  - Opens SQLite databases via URI ``?mode=ro`` + ``PRAGMA query_only=ON``.
  - Never creates SQLite files on cold start (F15); missing files yield structured
    empty lists and ``None`` values with zero mock fields.
  - Projects the 5-block ``BlackboardSnapshot`` for ``GET /api/factory/cockpit/rsi/blackboard``
    and the ``<= 8KB`` ``WaveAttributionCard`` for ``AGT_WAVE_REFLECTOR``.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Mapping, Sequence

from .attribution import compute_gain_breakdown
from .contracts import (
    ALL_SPARK_RSI_OBS_KINDS,
    ActorExecutionTrace,
    BASELINE_COMMIT,
    BASELINE_NODE_ID,
    BlackboardSnapshot,
    CapsuleScorecard,
    DEFAULT_DEMO_CAPSULES,
    DEFAULT_SPARK_DISPATCH_DB_NAME,
    DIAGNOSTIC_OBS_KIND,
    GpuLeaseRecord,
    LEGACY_DISPATCH_DB_NAME,
    LINEAGE_OBS_KIND,
    LiveWorkerStream,
    NodeVerdict,
    OUTBOX_OBS_ACK_KIND,
    OUTBOX_OBS_CMD_KIND,
    RECEIPT_OBS_KIND,
    RsiPhase,
    SCORECARD_STATE_OBS_KIND,
    TARGET_PROFILE_SPARK,
    VerificationReceipt,
    WAVE_ATTRIBUTION_MAX_BYTES,
    WAVE_SLOT_OBS_KIND,
    WORKER_LOG_TAIL_MAX_BYTES,
    WORKER_LOG_TAIL_MAX_LINES,
    FailureDiagnosticRecord,
    LineageNodeRecord,
    OutboxAck,
    OutboxAckStatus,
    OutboxCommand,
    OutboxCommandType,
    WaveAttributionCard,
    WaveSlotStatus,
    truncate_utf8_bytes,
)
from .selector import build_eligible_pool, node_fitness, score_eligible_pool


@contextmanager
def _open_ro_sqlite(db_path: Path):
    if not db_path.is_file():
        yield None
        return
    try:
        conn = sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True, timeout=5.0)
    except sqlite3.DatabaseError:
        yield None
        return
    with closing(conn):
        try:
            conn.row_factory = sqlite3.Row
            conn.execute('PRAGMA busy_timeout=5000')
            conn.execute('PRAGMA query_only=ON')
            conn.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchall()
        except sqlite3.DatabaseError:
            yield None
            return
        yield conn


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def read_worker_log_tail(
    log_path: str | Path | None,
    *,
    max_lines: int = WORKER_LOG_TAIL_MAX_LINES,
    max_bytes: int = WORKER_LOG_TAIL_MAX_BYTES,
) -> LiveWorkerStream:
    """Read bounded UTF-8 tail of ``worker.log`` (<=200 lines, <=16KB)."""
    if log_path is None:
        return LiveWorkerStream(log_path=None, exists=False)
    target = Path(log_path)
    if not target.is_file():
        return LiveWorkerStream(log_path=target.name, exists=False)
    try:
        st = target.stat()
        total_size = int(st.st_size)
        mtime = float(st.st_mtime)
        truncated = total_size > max_bytes
        with target.open('rb') as handle:
            if truncated:
                handle.seek(max(0, total_size - max_bytes))
            chunk = handle.read(max_bytes)
        text = chunk.decode('utf-8', errors='replace')
        raw_lines = text.splitlines()
        if truncated and raw_lines:
            # Drop partial leading line after byte seek if more than 1 line exists
            if len(raw_lines) > 1:
                raw_lines = raw_lines[1:]
        if len(raw_lines) > max_lines:
            raw_lines = raw_lines[-max_lines:]
            truncated = True
        return LiveWorkerStream(
            log_path=target.name,
            exists=True,
            lines=tuple(raw_lines),
            byte_length=total_size,
            truncated=truncated,
            updated_at=mtime,
        )
    except OSError:
        return LiveWorkerStream(log_path=str(target), exists=False)


def read_actor_trace_summaries(
    sessions_dir: str | Path | None,
    *,
    limit: int = 8,
) -> tuple[ActorExecutionTrace, ...]:
    """Read compact metadata from ``<home>/sessions/*.trace.jsonl`` without loading full files."""
    if sessions_dir is None:
        return ()
    root = Path(sessions_dir)
    if not root.is_dir():
        return ()
    files = sorted(root.glob('*.trace.jsonl'), key=lambda p: p.stat().st_mtime if p.is_file() else 0.0, reverse=True)
    summaries: list[ActorExecutionTrace] = []
    for path in files[:limit]:
        try:
            st = path.stat()
            size = int(st.st_size)
            mtime = float(st.st_mtime)
            turn_count = 0
            last_role: str | None = None
            last_event: str | None = None
            with path.open('rb') as handle:
                for raw_line in handle:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    turn_count += 1
                    if len(stripped) <= 32768:
                        try:
                            obj = json.loads(stripped.decode('utf-8', errors='replace'))
                            if isinstance(obj, dict):
                                last_role = str(obj.get('role') or obj.get('actor_role') or last_role or '') or last_role
                                last_event = (
                                    str(
                                        obj.get('event')
                                        or obj.get('rail_event')
                                        or obj.get('tool_name')
                                        or obj.get('status')
                                        or ''
                                    )
                                    or last_event
                                )
                        except ValueError:
                            pass
            summaries.append(
                ActorExecutionTrace(
                    trace_path=str(path),
                    exists=True,
                    turn_count=turn_count,
                    last_role=last_role,
                    last_tool_or_rail=last_event,
                    byte_size=size,
                    updated_at=mtime,
                )
            )
        except OSError:
            continue
    return tuple(summaries)


def _compute_consecutive_zero_l3_waves(
    nodes: Sequence[LineageNodeRecord],
    slot_rows: Sequence[dict[str, Any]],
    diagnostics: Sequence[FailureDiagnosticRecord],
) -> int:
    wave_order: list[str] = []
    wave_l3_passes: dict[str, int] = defaultdict(int)

    def _touch_wave(wid: str) -> None:
        if wid and wid != 'wave_0' and wid not in wave_order:
            wave_order.append(wid)

    for node in sorted(nodes, key=lambda n: n.created_at):
        if node.verdict == NodeVerdict.BASELINE.value:
            continue
        _touch_wave(node.wave_id)
        if node.verdict == NodeVerdict.L3_PASS.value:
            wave_l3_passes[node.wave_id] += 1

    for diag in sorted(diagnostics, key=lambda d: d.created_at):
        _touch_wave(diag.wave_id)
        wave_l3_passes.setdefault(diag.wave_id, 0)

    for srow in slot_rows:
        wid = str(srow.get('wave_id') or '')
        l3_st = str(srow.get('l3_status') or 'PENDING')
        l0_st = str(srow.get('l0_status') or 'PENDING')
        l1_st = str(srow.get('l1_status') or 'PENDING')
        l2_st = str(srow.get('l2_status') or 'PENDING')
        if l3_st == 'L3_PASS':
            _touch_wave(wid)
            wave_l3_passes[wid] += 1
        elif any(st in {'FAIL', 'PRUNED', 'L3_FAIL', 'SKIPPED'} for st in (l0_st, l1_st, l2_st, l3_st)):
            _touch_wave(wid)
            wave_l3_passes.setdefault(wid, 0)

    streak = 0
    for wid in reversed(wave_order):
        if wave_l3_passes.get(wid, 0) == 0:
            streak += 1
        else:
            break
    return streak


class BlackboardProjector:
    """Read-only CQRS projector over ``factory.sqlite``, ``spark-rsi-dispatch.sqlite``, and log/trace streams."""

    def __init__(
        self,
        factory_home: str | Path,
        *,
        dispatch_db_path: str | Path | None = None,
        worker_log_path: str | Path | None = None,
        sessions_dir: str | Path | None = None,
        capsule_specs: Mapping[str, Mapping[str, Any]] | None = None,
    ):
        self.home = Path(factory_home).expanduser().resolve()
        self.factory_db = self.home / 'factory.sqlite'
        self._explicit_dispatch_db = dispatch_db_path is not None
        self.dispatch_db = (
            Path(dispatch_db_path).expanduser().resolve()
            if dispatch_db_path is not None
            else (self.home / DEFAULT_SPARK_DISPATCH_DB_NAME)
        )
        self.worker_log = (
            Path(worker_log_path).expanduser().resolve()
            if worker_log_path is not None
            else (self.home / 'worker.log')
        )
        self.sessions_dir = (
            Path(sessions_dir).expanduser().resolve()
            if sessions_dir is not None
            else (self.home / 'sessions')
        )
        self.capsule_specs = dict(capsule_specs or {})

    @staticmethod
    def _is_trusted_host_observation(kind: str, raw_host_run: Any) -> bool:
        try:
            hr = json.loads(raw_host_run) if isinstance(raw_host_run, str) else raw_host_run
        except ValueError:
            return False
        if not isinstance(hr, dict) or not hr:
            return False
        if kind in ALL_SPARK_RSI_OBS_KINDS:
            return hr.get('module') in {
                'jiuwenswarm.factory.spark_rsi.outbox',
                'jiuwenswarm.factory.spark_rsi.adapters.m2_store',
            } and bool(str(hr.get('by') or '').strip())
        return True

    def _read_factory_observations(self) -> list[dict[str, Any]]:
        with _open_ro_sqlite(self.factory_db) as conn:
            if conn is None or not _table_exists(conn, 'observations'):
                return []
            rows = conn.execute(
                'SELECT obs_id, task_id, kind, "values", host_run, created FROM observations '
                'ORDER BY created ASC, rowid ASC'
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                kind = str(r['kind'] or '')
                if not self._is_trusted_host_observation(kind, r['host_run']):
                    continue
                try:
                    vals = json.loads(r['values']) if r['values'] else {}
                except ValueError:
                    vals = {}
                out.append(
                    {
                        'obs_id': r['obs_id'],
                        'task_id': r['task_id'],
                        'kind': kind,
                        'values': vals if isinstance(vals, dict) else {},
                        'created': float(r['created'] or 0.0),
                    }
                )
            return out

    def _read_dispatch_lease(self) -> GpuLeaseRecord:
        candidate_db = self.dispatch_db
        using_legacy_fallback = False
        if not candidate_db.is_file() and not self._explicit_dispatch_db:
            legacy_db = self.home / LEGACY_DISPATCH_DB_NAME
            if legacy_db.is_file():
                candidate_db = legacy_db
                using_legacy_fallback = True

        with _open_ro_sqlite(candidate_db) as conn:
            if conn is None or not _table_exists(conn, 'jobs'):
                return GpuLeaseRecord(target_id=TARGET_PROFILE_SPARK, gpu_id='0')
            lease_row = None
            if _table_exists(conn, 'gpu_leases'):
                lease_row = conn.execute(
                    'SELECT l.target_id, l.gpu_id, l.job_id, j.campaign_id, j.wave_id, '
                    'j.state, j.payload, j.receipt, j.updated_at '
                    'FROM gpu_leases l JOIN jobs j ON j.job_id = l.job_id '
                    "WHERE l.target_id = ? AND j.job_id LIKE 'rsi-phase-b-%' "
                    'ORDER BY j.rowid DESC LIMIT 1',
                    (TARGET_PROFILE_SPARK,),
                ).fetchone()
                if lease_row is None and not using_legacy_fallback:
                    lease_row = conn.execute(
                        'SELECT l.target_id, l.gpu_id, l.job_id, j.campaign_id, j.wave_id, '
                        'j.state, j.payload, j.receipt, j.updated_at '
                        'FROM gpu_leases l JOIN jobs j ON j.job_id = l.job_id '
                        'WHERE l.target_id = ? ORDER BY j.rowid DESC LIMIT 1',
                        (TARGET_PROFILE_SPARK,),
                    ).fetchone()
            if lease_row is None:
                lease_row = conn.execute(
                    "SELECT target_profile AS target_id, '0' AS gpu_id, job_id, campaign_id, "
                    'wave_id, state, payload, receipt, updated_at FROM jobs '
                    "WHERE target_profile = ? AND job_id LIKE 'rsi-phase-b-%' "
                    'ORDER BY rowid DESC LIMIT 1',
                    (TARGET_PROFILE_SPARK,),
                ).fetchone()
                if lease_row is None and not using_legacy_fallback:
                    lease_row = conn.execute(
                        "SELECT target_profile AS target_id, '0' AS gpu_id, job_id, campaign_id, "
                        'wave_id, state, payload, receipt, updated_at FROM jobs '
                        'WHERE target_profile = ? ORDER BY rowid DESC LIMIT 1',
                        (TARGET_PROFILE_SPARK,),
                    ).fetchone()
            if lease_row is None:
                return GpuLeaseRecord(target_id=TARGET_PROFILE_SPARK, gpu_id='0')

            try:
                payload = json.loads(lease_row['payload']) if lease_row['payload'] else {}
            except ValueError:
                payload = {}
            try:
                receipt = json.loads(lease_row['receipt']) if lease_row['receipt'] else {}
            except ValueError:
                receipt = {}
            meta = {**(payload if isinstance(payload, dict) else {}), **(receipt if isinstance(receipt, dict) else {})}
            active_state = lease_row['state'] in {'leased', 'running'}
            pgid_raw = meta.get('pgid')
            pgid = int(pgid_raw) if isinstance(pgid_raw, int) and not isinstance(pgid_raw, bool) and pgid_raw > 0 else None
            mem_raw = meta.get('mem_available_gib')
            mem_gib = float(mem_raw) if isinstance(mem_raw, (int, float)) and not isinstance(mem_raw, bool) else None
            procs_raw = meta.get('active_gpu_procs')
            gpu_procs = int(procs_raw) if isinstance(procs_raw, int) and not isinstance(procs_raw, bool) else None
            phase = str(meta.get('phase') or (RsiPhase.PHASE_B.value if active_state else RsiPhase.IDLE.value))
            return GpuLeaseRecord(
                target_id=str(lease_row['target_id'] or TARGET_PROFILE_SPARK),
                gpu_id=str(lease_row['gpu_id'] or '0'),
                job_id=str(lease_row['job_id']) if active_state else None,
                holder=str(lease_row['campaign_id']) if active_state else None,
                phase=phase,
                pgid=pgid if active_state else None,
                mem_available_gib=mem_gib,
                active_gpu_procs=gpu_procs,
                clear_out_passed=bool(meta.get('clear_out_passed', False)),
                hw_gate_alert=str(meta['hw_gate_alert']) if meta.get('hw_gate_alert') else None,
                updated_at=None,
            )

    def project(self, *, wave_id: str | None = None) -> BlackboardSnapshot:
        """Compute a read-only ``BlackboardSnapshot`` across all 5 canonical UI/control blocks."""
        obs_rows = self._read_factory_observations()

        commands: list[OutboxCommand] = []
        acks: list[OutboxAck] = []
        nodes_by_id: dict[str, LineageNodeRecord] = {}
        diagnostics: list[FailureDiagnosticRecord] = []
        receipts: list[VerificationReceipt] = []
        tactics_raw: list[dict[str, Any]] = []
        cc_dispatches: list[dict[str, Any]] = []
        capsule_states: dict[str, dict[str, Any]] = {}
        slots_by_wave: dict[str, dict[int, WaveSlotStatus]] = defaultdict(dict)
        latest_wave_id: str | None = None

        for row in obs_rows:
            kind = row['kind']
            vals = row['values']
            if kind == OUTBOX_OBS_CMD_KIND:
                try:
                    vals_with_task = {'task_id': row['task_id'], **vals}
                    commands.append(OutboxCommand.from_dict(vals_with_task))
                except (KeyError, TypeError, ValueError):
                    continue
            elif kind == OUTBOX_OBS_ACK_KIND:
                try:
                    vals_with_task = {'task_id': row['task_id'], **vals}
                    acks.append(OutboxAck.from_dict(vals_with_task))
                except (KeyError, TypeError, ValueError):
                    continue
            elif kind == LINEAGE_OBS_KIND:
                try:
                    node = LineageNodeRecord.from_dict(vals)
                    nodes_by_id[node.node_id] = node
                except (KeyError, TypeError, ValueError):
                    continue
            elif kind == DIAGNOSTIC_OBS_KIND:
                try:
                    diagnostics.append(FailureDiagnosticRecord.from_dict(vals))
                except (KeyError, TypeError, ValueError):
                    continue
            elif kind == RECEIPT_OBS_KIND:
                try:
                    rec = VerificationReceipt.from_dict(vals)
                    receipts.append(rec)
                except (KeyError, TypeError, ValueError):
                    continue
            elif kind == 'tactic_record':
                tactics_raw.append({**vals, 'created': row['created']})
            elif kind == 'cc_wave_dispatch':
                cc_dispatches.append(vals)
            elif kind == SCORECARD_STATE_OBS_KIND:
                cid = str(vals.get('capsule_id') or '')
                if cid:
                    capsule_states[cid] = vals
            elif kind == WAVE_SLOT_OBS_KIND:
                wid = str(vals.get('wave_id') or '')
                if wid:
                    try:
                        slot_obj = WaveSlotStatus.from_dict(vals)
                        slots_by_wave[wid][slot_obj.slot_index] = slot_obj
                        latest_wave_id = wid
                    except (KeyError, TypeError, ValueError):
                        continue

        commands.sort(key=lambda c: c.cmd_seq)
        acks.sort(key=lambda a: (a.cmd_seq, a.acked_at))
        acked_by_seq: dict[int, list[OutboxAck]] = defaultdict(list)
        for a in acks:
            acked_by_seq[a.cmd_seq].append(a)

        # Reconcile child trial counts on lineage nodes deterministically (deduplicated by child/candidate ID)
        seen_parent_children: dict[str, set[str]] = defaultdict(set)
        for n in nodes_by_id.values():
            if n.parent_id and n.node_id:
                seen_parent_children[n.parent_id].add(n.node_id)
        for d in diagnostics:
            if d.parent_id and d.candidate_id:
                seen_parent_children[d.parent_id].add(d.candidate_id)

        lineage_nodes: list[LineageNodeRecord] = []
        for nid, node in sorted(nodes_by_id.items()):
            effective_trials = max(node.trial_count, len(seen_parent_children.get(nid, set())))
            lineage_nodes.append(replace(node, trial_count=effective_trials))

        # Block 1: Hardware lease & Phase A/B state
        lease = self._read_dispatch_lease()
        phase = lease.phase
        hw_gate_blocked = False
        alert = lease.hw_gate_alert
        mem_gib = lease.mem_available_gib
        gpu_procs = lease.active_gpu_procs
        pgid = lease.pgid

        for cmd in commands:
            cmd_acks = acked_by_seq.get(cmd.cmd_seq, [])
            if cmd.cmd_type == OutboxCommandType.PHASE_SWITCH.value and cmd_acks:
                last_ack = cmd_acks[-1]
                target_phase = str(cmd.payload.get('to') or cmd.payload.get('phase') or '')
                if last_ack.status == OutboxAckStatus.APPLIED.value and target_phase:
                    phase = target_phase
                    hw_gate_blocked = False
                elif last_ack.status == OutboxAckStatus.REJECTED.value and target_phase == RsiPhase.PHASE_B.value:
                    phase = RsiPhase.HW_GATE_BLOCKED.value
                    hw_gate_blocked = True
                    alert = last_ack.detail or 'HW_GATE_BLOCKED'
                if isinstance(cmd.payload.get('mem_available_gib'), (int, float)) and not isinstance(
                    cmd.payload.get('mem_available_gib'), bool
                ):
                    mem_gib = float(cmd.payload['mem_available_gib'])
                if isinstance(cmd.payload.get('active_gpu_procs'), int) and not isinstance(
                    cmd.payload.get('active_gpu_procs'), bool
                ):
                    gpu_procs = int(cmd.payload['active_gpu_procs'])
                if isinstance(cmd.payload.get('pgid'), int) and not isinstance(cmd.payload.get('pgid'), bool):
                    pgid = int(cmd.payload['pgid'])
            elif cmd.cmd_type == OutboxCommandType.HARD_STOP.value and cmd_acks:
                if cmd_acks[-1].status == OutboxAckStatus.APPLIED.value:
                    phase = RsiPhase.STOPPED.value
                    pgid = None

        block1_hw_phase = {
            'target_id': lease.target_id,
            'gpu_id': lease.gpu_id,
            'lease_holder': lease.holder,
            'lease_job_id': lease.job_id,
            'phase': phase,
            'mem_available_gib': mem_gib,
            'active_gpu_procs': gpu_procs,
            'persisted_pgid': pgid,
            'clear_out_passed': lease.clear_out_passed,
            'hw_gate_blocked': hw_gate_blocked,
            'alert': alert,
        }

        # Block 2: Lineage tree, baseline 9048bad8d, tok/s series & deterministic (s_i, h_i, w_i, N)
        baseline_node = next(
            (
                n
                for n in lineage_nodes
                if n.node_id == BASELINE_NODE_ID or n.verdict == NodeVerdict.BASELINE.value
            ),
            None,
        )
        baseline_tok_s = (
            float(baseline_node.scores['tok_s'])
            if baseline_node and 'tok_s' in baseline_node.scores
            else None
        )
        score_details: list[dict[str, Any]] = []
        if lineage_nodes:
            eligible_pool = build_eligible_pool(lineage_nodes)
            score_details = [
                d.to_dict()
                for d in score_eligible_pool(eligible_pool, baseline_tok_s=baseline_tok_s)
            ]

        l3_survivors = [
            n
            for n in lineage_nodes
            if n.verdict in {NodeVerdict.BASELINE.value, NodeVerdict.L3_PASS.value}
        ]
        champion: LineageNodeRecord | None = None
        if l3_survivors:
            champion = max(
                l3_survivors,
                key=lambda n: (node_fitness(n, baseline_tok_s=baseline_tok_s), -n.created_at),
            )
        receipt_by_cand: dict[str, VerificationReceipt] = {}
        for r_item in receipts:
            receipt_by_cand[r_item.candidate_id] = r_item

        tok_s_series = [
            {
                'node_id': n.node_id,
                'parent_id': n.parent_id,
                'wave_id': n.wave_id,
                'capsule_id': n.capsule_id,
                'verdict': n.verdict,
                'tok_s': n.scores.get('tok_s'),
                'prefill_tok_s': n.scores.get(
                    'prefill_tok_s',
                    receipt_by_cand[n.node_id].prefill_tok_s if n.node_id in receipt_by_cand else None,
                ),
                'speedup_ratio': n.scores.get('speedup_ratio'),
                'ttft_ms': n.scores.get(
                    'ttft_ms',
                    receipt_by_cand[n.node_id].ttft_ms if n.node_id in receipt_by_cand else None,
                ),
                'tpot_ms': n.scores.get(
                    'tpot_ms',
                    receipt_by_cand[n.node_id].tpot_ms if n.node_id in receipt_by_cand else None,
                ),
                'peak_mem_mib': n.scores.get(
                    'peak_mem_mib',
                    receipt_by_cand[n.node_id].peak_mem_mib if n.node_id in receipt_by_cand else None,
                ),
                'gsm8k_accuracy': n.scores.get(
                    'gsm8k_accuracy',
                    receipt_by_cand[n.node_id].gsm8k_accuracy if n.node_id in receipt_by_cand else None,
                ),
                'gsm8k_drop_pp': n.scores.get(
                    'gsm8k_drop_pp',
                    receipt_by_cand[n.node_id].gsm8k_drop_pp if n.node_id in receipt_by_cand else None,
                ),
                'ppl': n.scores.get(
                    'ppl',
                    receipt_by_cand[n.node_id].ppl if n.node_id in receipt_by_cand else None,
                ),
                'ppl_ratio': n.scores.get(
                    'ppl_ratio',
                    receipt_by_cand[n.node_id].ppl_ratio if n.node_id in receipt_by_cand else None,
                ),
                'diff_sha256': n.diff_sha256,
                'binary_sha256': n.binary_sha256,
                'receipt_sha256': (
                    receipt_by_cand[n.node_id].receipt_sha256 if n.node_id in receipt_by_cand else ''
                ),
                'created_at': n.created_at,
            }
            for n in sorted(lineage_nodes, key=lambda item: item.created_at)
        ]

        all_slot_rows = [
            {'wave_id': wid, **s.to_dict()}
            for wid, smap in slots_by_wave.items()
            for _, s in sorted(smap.items())
        ]
        zero_l3_streak = _compute_consecutive_zero_l3_waves(lineage_nodes, all_slot_rows, diagnostics)

        block2_lineage = {
            'baseline_commit': BASELINE_COMMIT,
            'baseline_node_id': baseline_node.node_id if baseline_node else None,
            'baseline_tok_s': baseline_tok_s,
            'champion_node_id': champion.node_id if champion else None,
            'champion_tok_s': champion.scores.get('tok_s') if champion else None,
            'nodes': [n.to_dict() for n in sorted(lineage_nodes, key=lambda x: x.created_at)],
            'score_details': score_details,
            'tok_s_series': tok_s_series,
            'consecutive_zero_l3_waves': zero_l3_streak,
        }

        # Block 3: Current wave 2-4 slots L0->L1->L2->L3 cascade & worker.log live tail
        active_wave_id = wave_id or latest_wave_id
        current_slots = (
            [s.to_dict() for _, s in sorted(slots_by_wave[active_wave_id].items())]
            if active_wave_id and active_wave_id in slots_by_wave
            else []
        )
        worker_stream = read_worker_log_tail(self.worker_log)
        block3_wave = {
            'wave_id': active_wave_id,
            'slots': current_slots,
            'worker_stream': worker_stream.to_dict(),
        }

        # Block 4: tactics_ledger hardware lessons & CapsuleScorecard (with .cu consecutive fail counts)
        tactics_formatted: list[dict[str, Any]] = []
        for idx, t in enumerate(sorted(tactics_raw, key=lambda r: float(r.get('created') or 0.0), reverse=True)):
            ev_ids = list(t.get('evidence_node_ids') or t.get('evidence_ids') or [])
            polarity = str(
                t.get('polarity')
                or (
                    'AVOID'
                    if t.get('outcome') in {'regressed', 'gate_failed', 'build_failed'}
                    else ('DO' if t.get('outcome') in {'promoted', 'win', 'improved'} else 'CONSTRAINT')
                )
            )
            tactics_formatted.append(
                {
                    'tactic_id': str(t.get('tactic_id') or f'tactic_{idx}'),
                    'polarity': polarity,
                    'capsule_id': str(t.get('capsule_id') or t.get('cc') or ''),
                    'hypothesis': str(t.get('hypothesis') or ''),
                    'lesson': str(t.get('lesson') or ''),
                    'outcome': str(t.get('outcome') or 'neutral'),
                    'evidence_node_ids': ev_ids,
                    'measured_tok_s': t.get('measured_tok_s', t.get('measured_decode_tok_s')),
                    'created_at': t.get('created'),
                }
            )

        known_capsules = list(
            dict.fromkeys([*DEFAULT_DEMO_CAPSULES, *self.capsule_specs.keys(), *capsule_states.keys()])
        )
        scorecards_out: list[dict[str, Any]] = []
        for cid in known_capsules:
            spec = self.capsule_specs.get(cid) or {}
            st_row = capsule_states.get(cid) or {}
            c_nodes = [n for n in lineage_nodes if n.capsule_id == cid]
            c_diags = [d for d in diagnostics if d.capsule_id == cid]
            c_disp = [r for r in cc_dispatches if r.get('cc_id') == cid]
            unique_candidates = {n.node_id for n in c_nodes} | {d.candidate_id for d in c_diags if d.candidate_id}
            total_dispatches = max(len(c_disp), len(unique_candidates))
            l1_fails = sum(1 for d in c_diags if d.stage == 'L1_BUILD_FAIL')
            build_pass_rate = (
                round((total_dispatches - l1_fails) / total_dispatches, 4)
                if total_dispatches > 0
                else None
            )
            l3_passes = [n for n in c_nodes if n.verdict == NodeVerdict.L3_PASS.value]
            best_speedup = max(
                (node_fitness(n, baseline_tok_s=baseline_tok_s) for n in l3_passes),
                default=None,
            )
            cu_fails = int(st_row.get('consecutive_cu_failures', 0))
            fallback_active = bool(st_row.get('fallback_cpp_active', False))
            card = CapsuleScorecard(
                capsule_id=cid,
                release=str(spec.get('release') or ''),
                state='fallback_cpp' if fallback_active else str(spec.get('state') or 'experimental'),
                dispatches=total_dispatches,
                build_pass_rate=build_pass_rate,
                l3_pass_count=len(l3_passes),
                best_speedup=best_speedup,
                consecutive_cu_failures=cu_fails,
                fallback_cpp_active=fallback_active,
                allowed_touches=tuple(spec.get('touches') or ()),
                fallback_cpp_touches=tuple(spec.get('fallback_cpp_touches') or ()),
            )
            scorecards_out.append(card.to_dict())

        block4_knowledge = {
            'tactics': tactics_formatted,
            'scorecards': scorecards_out,
        }

        # Block 5: Outbox commands & ACK real-time audit stream
        unacked_count = sum(1 for c in commands if c.cmd_seq not in acked_by_seq)
        block5_outbox = {
            'commands': [c.to_dict() for c in commands],
            'acks': [a.to_dict() for a in acks],
            'unacked_count': unacked_count,
        }

        traces = read_actor_trace_summaries(self.sessions_dir)
        deduped_receipts = tuple(r.to_dict() for r in sorted(receipt_by_cand.values(), key=lambda x: x.created_at))
        gain_breakdown = compute_gain_breakdown(
            lineage_nodes,
            receipts=list(receipt_by_cand.values()),
            diagnostics=diagnostics,
            tactics=tactics_formatted,
            slots=all_slot_rows,
        )
        return BlackboardSnapshot(
            block1_hw_phase=block1_hw_phase,
            block2_lineage=block2_lineage,
            block3_wave=block3_wave,
            block4_knowledge=block4_knowledge,
            block5_outbox=block5_outbox,
            actor_traces=tuple(t.to_dict() for t in traces),
            receipts=deduped_receipts,
            gain_breakdown=gain_breakdown,
            generated_at=time.time(),
        )

    def project_wave_attribution_card(self, wave_id: str) -> WaveAttributionCard:
        """Build a structured ``<= 8KB`` ``WaveAttributionCard`` for ``wave_id`` (blocks raw 64KB logs)."""
        obs_rows = self._read_factory_observations()

        nodes: list[LineageNodeRecord] = []
        diags: list[FailureDiagnosticRecord] = []
        slots: dict[int, WaveSlotStatus] = {}
        all_slot_rows: list[dict[str, Any]] = []
        capsule_cu_failures: dict[str, int] = {}

        for row in obs_rows:
            kind = row['kind']
            vals = row['values']
            if kind == LINEAGE_OBS_KIND:
                try:
                    nodes.append(LineageNodeRecord.from_dict(vals))
                except (KeyError, TypeError, ValueError):
                    pass
            elif kind == DIAGNOSTIC_OBS_KIND:
                try:
                    diags.append(FailureDiagnosticRecord.from_dict(vals))
                except (KeyError, TypeError, ValueError):
                    pass
            elif kind == WAVE_SLOT_OBS_KIND:
                wid = str(vals.get('wave_id') or '')
                try:
                    st_obj = WaveSlotStatus.from_dict(vals)
                    all_slot_rows.append({'wave_id': wid, **st_obj.to_dict()})
                    if wid == wave_id:
                        slots[st_obj.slot_index] = st_obj
                except (KeyError, TypeError, ValueError):
                    pass
            elif kind == SCORECARD_STATE_OBS_KIND:
                cid = str(vals.get('capsule_id') or '')
                if cid:
                    capsule_cu_failures[cid] = int(vals.get('consecutive_cu_failures', 0))

        wave_nodes = [n for n in nodes if n.wave_id == wave_id]
        wave_diags = [d for d in diags if d.wave_id == wave_id]
        zero_l3_streak = _compute_consecutive_zero_l3_waves(nodes, all_slot_rows, diags)

        valid_ids: list[str] = []
        for n in nodes:
            if n.node_id not in valid_ids:
                valid_ids.append(n.node_id)
        for s in slots.values():
            if s.candidate_id and s.candidate_id not in valid_ids:
                valid_ids.append(s.candidate_id)
        for d in wave_diags:
            for eid in (d.diag_id, d.candidate_id, d.parent_id):
                if eid and eid not in valid_ids:
                    valid_ids.append(eid)

        slot_outcomes = tuple(s.to_dict() for _, s in sorted(slots.items()))
        surviving_l1 = sum(1 for s in slots.values() if s.l1_status in {'PASS', 'BUILT'})
        if not slots and wave_nodes:
            surviving_l1 = len(wave_nodes)
        l3_pass_count = sum(1 for n in wave_nodes if n.verdict == NodeVerdict.L3_PASS.value)
        if l3_pass_count == 0:
            l3_pass_count = sum(1 for s in slots.values() if s.l3_status == 'L3_PASS')

        # Cap failure summaries so total JSON is guaranteed <= 8192 bytes
        excerpt_limit = 320
        failure_summaries: list[dict[str, Any]] = []
        for d in wave_diags[:8]:
            failure_summaries.append(
                {
                    'diag_id': d.diag_id,
                    'slot_index': d.slot_index,
                    'parent_id': d.parent_id,
                    'capsule_id': d.capsule_id,
                    'candidate_id': d.candidate_id,
                    'stage': d.stage,
                    'error_summary': truncate_utf8_bytes(d.error_summary, 200),
                    'stderr_excerpt': truncate_utf8_bytes(d.stderr_excerpt, excerpt_limit),
                }
            )

        while True:
            card = WaveAttributionCard(
                wave_id=wave_id,
                baseline_commit=BASELINE_COMMIT,
                surviving_l1_count=surviving_l1,
                l3_pass_count=l3_pass_count,
                consecutive_zero_l3_waves=zero_l3_streak,
                slot_outcomes=slot_outcomes,
                failure_summaries=tuple(failure_summaries),
                capsule_cu_failures=capsule_cu_failures,
                valid_evidence_ids=tuple(valid_ids[:32]),
            )
            try:
                encoded = card.to_json()
                return replace(card, byte_size=len(encoded.encode('utf-8')))
            except ValueError:
                if excerpt_limit > 64:
                    excerpt_limit //= 2
                    for item in failure_summaries:
                        item['stderr_excerpt'] = truncate_utf8_bytes(item['stderr_excerpt'], excerpt_limit)
                elif failure_summaries:
                    failure_summaries.pop()
                else:
                    slot_outcomes = slot_outcomes[:4]
                    valid_ids = valid_ids[:8]
                    if len(slot_outcomes) == 0:
                        raise
