"""Thin hook facade exposing M3 Spark RSI ([E00]..[E24] & F01..F15) to M2 trunk files.

Every legacy M2 file in the ``[HOOK-ONLY]`` allowlist delegates here in 3-8 lines with
zero inline RSI business logic. Non-RSI M2 runs bypass cleanly with zero overhead.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .adapters.hw_gate import (
    HardwareIsolationGate,
    check_phase_a_build_headroom,
    hard_stop_and_reclaim,
    terminate_process_group,
)
from .adapters.llm_client import global_serial_inference_lock
from .adapters.m2_store import (
    apply_plan_patch_via_m2,
    load_spark_capsule_specs,
    persist_tactic_entries,
    read_historical_diffs,
    refresh_cc_scorecard_file,
)
from .blackboard import BlackboardProjector
from .contracts import (
    CompiledCandidateBinary,
    DEFAULT_CONTROL_TASK_ID,
    DEFAULT_DEMO_CAPSULES,
    DEFAULT_SPARK_DISPATCH_DB_NAME,
    FailureDiagnosticRecord,
    HardwareTacticEntry,
    L1_CU_FAIL_STOPLOSS,
    L1_STDERR_MAX_BYTES,
    LineageNodeRecord,
    NodeVerdict,
    OutboxAck,
    OutboxAckStatus,
    OutboxCommandType,
    PromptContextBundle,
    RsiPhase,
    SCORECARD_STATE_OBS_KIND,
    SlotAllocation,
    TARGET_PROFILE_SPARK,
    VerificationReceipt,
    WaveSlotStatus,
    truncate_utf8_bytes,
)
from .gates.l0_novelty import L0GateResult, evaluate_l0_gate
from .gates.l2_bench import L2BenchResult, evaluate_l2_benchmark
from .outbox import OutboxBus
from .prompt_assembler import assemble_prompt_context
from .reflector import ReflectionResult, distill_wave_tactics
from .selector import select_wave_slots


def is_spark_rsi_enabled(
    factory_home: str | Path | None = None,
    *,
    spec: Mapping[str, Any] | None = None,
) -> bool:
    """True only when M3 Spark RSI mode is explicitly active for this run/home."""
    if os.environ.get('SPARK_RSI_ENABLED') == '1':
        return True
    if isinstance(spec, Mapping) and (
        spec.get('spark_rsi') is True
        or (spec.get('target_profile') == TARGET_PROFILE_SPARK and spec.get('mode') == 'spark_rsi')
    ):
        return True
    if factory_home is not None and (Path(factory_home) / 'spark_rsi.enabled').is_file():
        return True
    return False


def _capsule_runtime_map(factory_home: Path) -> dict[str, dict[str, Any]]:
    proj = BlackboardProjector(factory_home, capsule_specs=load_spark_capsule_specs())
    obs = proj._read_factory_observations()
    states: dict[str, dict[str, Any]] = {}
    active_override: list[str] | None = None
    for row in obs:
        if row['kind'] == SCORECARD_STATE_OBS_KIND:
            cid = str(row['values'].get('capsule_id') or '')
            if cid:
                states[cid] = dict(row['values'])
        elif row['kind'] == 'rsi_plan_patch_state':
            ccs = row['values'].get('active_capsules')
            if isinstance(ccs, list) and ccs:
                active_override = [str(c) for c in ccs if str(c)]
    if active_override is not None:
        states['__active_capsules__'] = {'active_capsules': active_override}
    return states


def effective_capsule_whitelist(
    factory_home: str | Path,
    capsule_id: str,
    *,
    fallback_cpp_only: bool | None = None,
) -> tuple[str, ...]:
    """Return active mutable file whitelist for ``capsule_id`` (narrowed to `.cpp` if stop-loss active)."""
    home = Path(factory_home).expanduser().resolve()
    specs = load_spark_capsule_specs()
    spec = specs.get(capsule_id) or {}
    if fallback_cpp_only is None:
        st = _capsule_runtime_map(home).get(capsule_id) or {}
        fallback_cpp_only = bool(st.get('fallback_cpp_active', False))
    if fallback_cpp_only and spec.get('fallback_cpp_touches'):
        return tuple(spec['fallback_cpp_touches'])
    return tuple(spec.get('touches') or ())


def allocate_wave_slots(
    factory_home: str | Path,
    wave_id: str,
    *,
    num_slots: int = 4,
    active_capsules: Sequence[str] | None = None,
) -> list[SlotAllocation]:
    """[E00c, E07, E08] Deterministically allocate 2-4 ``(parent_id, capsule_id)`` slots for ``wave_id``."""
    home = Path(factory_home).expanduser().resolve()
    specs = load_spark_capsule_specs()
    proj = BlackboardProjector(home, capsule_specs=specs)
    snap = proj.project()
    states = _capsule_runtime_map(home)

    if active_capsules is None:
        override = (states.get('__active_capsules__') or {}).get('active_capsules')
        active_capsules = tuple(override) if override else DEFAULT_DEMO_CAPSULES

    fallback_set = frozenset(
        cid for cid, st in states.items() if cid != '__active_capsules__' and st.get('fallback_cpp_active')
    )
    dispatch_counts = {
        c['capsule_id']: int(c.get('dispatches', 0))
        for c in snap.block4_knowledge['scorecards']
    }
    nodes = [LineageNodeRecord.from_dict(n) for n in snap.block2_lineage['nodes']]
    baseline_tok_s = snap.block2_lineage.get('baseline_tok_s')

    last_cc: str | None = None
    if nodes:
        non_base = [n for n in nodes if n.verdict != NodeVerdict.BASELINE.value]
        if non_base:
            last_cc = non_base[-1].capsule_id

    slots = select_wave_slots(
        nodes,
        wave_id=wave_id,
        num_slots=num_slots,
        active_capsules=active_capsules,
        fallback_cpp_capsules=fallback_set,
        capsule_dispatch_counts=dispatch_counts,
        consecutive_zero_l3_waves=int(snap.block2_lineage.get('consecutive_zero_l3_waves', 0)),
        last_wave_primary_capsule=last_cc,
        baseline_tok_s=baseline_tok_s,
    )
    bus = OutboxBus(home)
    for slot in slots:
        bus.record_wave_slot_status(
            wave_id,
            WaveSlotStatus(
                slot_index=slot.slot_index,
                candidate_id=f'{wave_id}-slot{slot.slot_index}',
                parent_id=slot.parent_id,
                capsule_id=slot.capsule_id,
            ),
        )
    return slots


def build_actor_prompt_bundle(
    factory_home: str | Path,
    slot: SlotAllocation,
) -> PromptContextBundle:
    """[E09, E10a-b] Build 4-6K token ``PromptContextBundle`` for ``AGT_CODE_ACTOR``."""
    home = Path(factory_home).expanduser().resolve()
    specs = load_spark_capsule_specs()
    proj = BlackboardProjector(home, capsule_specs=specs)
    snap = proj.project()
    obs = proj._read_factory_observations()

    nodes = [LineageNodeRecord.from_dict(n) for n in snap.block2_lineage['nodes']]
    failures = [
        FailureDiagnosticRecord.from_dict(r['values'])
        for r in obs
        if r['kind'] == 'rsi_failure_diagnostic'
    ]
    tactics: list[HardwareTacticEntry] = []
    for t_raw in snap.block4_knowledge['tactics']:
        ev_ids = tuple(str(e) for e in (t_raw.get('evidence_node_ids') or ()) if str(e).strip())
        if not ev_ids:
            continue
        try:
            tactics.append(HardwareTacticEntry.from_dict({**t_raw, 'evidence_node_ids': ev_ids}))
        except (KeyError, TypeError, ValueError):
            continue

    touches = effective_capsule_whitelist(home, slot.capsule_id, fallback_cpp_only=slot.fallback_cpp_only)
    return assemble_prompt_context(
        slot,
        lineage_nodes=nodes,
        failures=failures,
        tactics=tactics,
        allowed_touches=touches,
        baseline_tok_s=snap.block2_lineage.get('baseline_tok_s'),
    )


def append_actor_trace_unbuffered(trace_path: str | Path, record: Mapping[str, Any]) -> None:
    """[E12b] Unbuffered append-only write of an Actor turn record to ``.trace.jsonl``."""
    target = Path(trace_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + '\n').encode('utf-8')
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def run_l0_gate(
    factory_home: str | Path,
    *,
    candidate_id: str,
    wave_id: str,
    slot_index: int,
    parent_id: str,
    capsule_id: str,
    diff_text: str,
    retry_index: int = 0,
    fallback_cpp_only: bool | None = None,
    local_patch_check_fn: Callable[[str], tuple[bool, str]] | None = None,
    semantic_dedup_fn: Callable[[str, str, float], bool] | None = None,
) -> L0GateResult:
    """[E13, E14, E18a] Run L0 static/novelty gate; persist ``CASCADE_PRUNE`` & diagnostic on failure."""
    home = Path(factory_home).expanduser().resolve()
    touches = effective_capsule_whitelist(home, capsule_id, fallback_cpp_only=fallback_cpp_only)
    history = read_historical_diffs(home)
    result = evaluate_l0_gate(
        candidate_id=candidate_id,
        wave_id=wave_id,
        slot_index=slot_index,
        parent_id=parent_id,
        capsule_id=capsule_id,
        diff_text=diff_text,
        allowed_touches=touches,
        historical_diffs=history,
        retry_index=retry_index,
        local_patch_check_fn=local_patch_check_fn,
        semantic_dedup_fn=semantic_dedup_fn,
    )
    bus = OutboxBus(home)
    if result.passed:
        bus.record_wave_slot_status(
            wave_id,
            WaveSlotStatus(
                slot_index=slot_index,
                candidate_id=candidate_id,
                parent_id=parent_id,
                capsule_id=capsule_id,
                l0_status='PASS',
            ),
        )
    elif not result.allow_retry and result.outbox_cmd_type == OutboxCommandType.CASCADE_PRUNE.value:
        if result.diagnostic is not None:
            bus.record_failure_diagnostic(result.diagnostic)
        cand_sha = result.candidate.normalized_sha256 if result.candidate else ''
        bus.record_lineage_node(
            LineageNodeRecord(
                node_id=candidate_id,
                parent_id=parent_id,
                wave_id=wave_id,
                capsule_id=capsule_id,
                commit_or_tree=cand_sha[:12] or '9048bad8d',
                verdict=NodeVerdict.PRUNED.value,
                scores={'speedup_ratio': 0.0},
                flags={'l0_pruned': True, 'l3_passed': False},
                diff_sha256=cand_sha,
                diff_excerpt=truncate_utf8_bytes(diff_text or '', 2000),
            )
        )
        bus.publish(
            idem_key=f'l0-prune-{wave_id}-s{slot_index}-{candidate_id}',
            issuer='PY_GATE_L0',
            cmd_type=OutboxCommandType.CASCADE_PRUNE,
            payload={
                'wave_id': wave_id,
                'slot_index': slot_index,
                'candidate_id': candidate_id,
                'stage': result.stage,
                'reason': result.feedback,
            },
        )
        bus.record_wave_slot_status(
            wave_id,
            WaveSlotStatus(
                slot_index=slot_index,
                candidate_id=candidate_id,
                parent_id=parent_id,
                capsule_id=capsule_id,
                l0_status='PRUNED',
                l1_status='SKIPPED',
                l2_status='SKIPPED',
                l3_status='SKIPPED',
                prune_reason=result.stage,
            ),
        )
    return result


def on_l1_review_reject(
    factory_home: str | Path,
    *,
    wave_id: str,
    slot_index: int,
    parent_id: str,
    capsule_id: str,
    candidate_id: str,
    reason: str,
    diff_sha256: str = '',
    diff_excerpt: str = '',
) -> FailureDiagnosticRecord:
    """[E15b, E16a-b, F03] Heterogeneous L1 reviewer rejection (keeps resident models loaded)."""
    home = Path(factory_home).expanduser().resolve()
    bus = OutboxBus(home)
    diag = FailureDiagnosticRecord(
        diag_id=f'diag-{wave_id}-s{slot_index}-l1-review',
        wave_id=wave_id,
        slot_index=slot_index,
        parent_id=parent_id,
        capsule_id=capsule_id,
        candidate_id=candidate_id,
        stage='L1_REVIEW_REJECT',
        error_summary=truncate_utf8_bytes(reason or 'Rejected by heterogeneous L1 reviewer', 400),
        stderr_excerpt=truncate_utf8_bytes(reason or '', L1_STDERR_MAX_BYTES),
    )
    bus.record_failure_diagnostic(diag)
    bus.record_lineage_node(
        LineageNodeRecord(
            node_id=candidate_id,
            parent_id=parent_id,
            wave_id=wave_id,
            capsule_id=capsule_id,
            commit_or_tree=diff_sha256[:12] or '9048bad8d',
            verdict=NodeVerdict.PRUNED.value,
            scores={'speedup_ratio': 0.0},
            flags={'l1_pruned': True, 'review_rejected': True, 'l3_passed': False},
            diff_sha256=diff_sha256,
            diff_excerpt=truncate_utf8_bytes(diff_excerpt, 2000),
        )
    )
    bus.publish(
        idem_key=f'l1-review-prune-{wave_id}-s{slot_index}-{candidate_id}',
        issuer='PY_BUILDER_L1',
        cmd_type=OutboxCommandType.CASCADE_PRUNE,
        payload={
            'wave_id': wave_id,
            'slot_index': slot_index,
            'candidate_id': candidate_id,
            'stage': 'L1_REVIEW_REJECT',
            'reason': diag.error_summary,
        },
    )
    bus.record_wave_slot_status(
        wave_id,
        WaveSlotStatus(
            slot_index=slot_index,
            candidate_id=candidate_id,
            parent_id=parent_id,
            capsule_id=capsule_id,
            l0_status='PASS',
            l1_status='PRUNED',
            l2_status='SKIPPED',
            l3_status='SKIPPED',
            prune_reason='L1_REVIEW_REJECT',
        ),
    )
    return diag


def extract_first_build_errors(stderr_text: str) -> str:
    """Extract first ``error:`` and ``ptxas warning:`` lines capped strictly to ``<= 1536 bytes`` (F04)."""
    priority_lines: list[str] = []
    fallback_lines: list[str] = []
    for raw_line in (stderr_text or '').splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if 'error:' in low or 'ptxas warning:' in low or 'fatal error:' in low:
            priority_lines.append(stripped)
        elif len(fallback_lines) < 12:
            fallback_lines.append(stripped)
    selected = '\n'.join(priority_lines[:16] if priority_lines else fallback_lines)
    return truncate_utf8_bytes(selected or (stderr_text or ''), L1_STDERR_MAX_BYTES)


def on_l1_build_fail(
    factory_home: str | Path,
    *,
    wave_id: str,
    slot_index: int,
    parent_id: str,
    capsule_id: str,
    candidate_id: str,
    stderr_text: str,
    touched_paths: Sequence[str] = (),
    diff_sha256: str = '',
    diff_excerpt: str = '',
) -> dict[str, Any]:
    """[E18b, F04, F05] Handle Phase A SM121 build failure WITHOUT unloading models; emit stop-loss on 3x `.cu` fail."""
    home = Path(factory_home).expanduser().resolve()
    bus = OutboxBus(home)
    compact_err = extract_first_build_errors(stderr_text)
    first_line = (compact_err.splitlines()[0] if compact_err else 'SM121 build failed')[:240]

    diag = FailureDiagnosticRecord(
        diag_id=f'diag-{wave_id}-s{slot_index}-l1-build',
        wave_id=wave_id,
        slot_index=slot_index,
        parent_id=parent_id,
        capsule_id=capsule_id,
        candidate_id=candidate_id,
        stage='L1_BUILD_FAIL',
        error_summary=first_line,
        stderr_excerpt=compact_err,
    )
    bus.record_failure_diagnostic(diag)
    bus.record_lineage_node(
        LineageNodeRecord(
            node_id=candidate_id,
            parent_id=parent_id,
            wave_id=wave_id,
            capsule_id=capsule_id,
            commit_or_tree=diff_sha256[:12] or '9048bad8d',
            verdict=NodeVerdict.PRUNED.value,
            scores={'speedup_ratio': 0.0},
            flags={'l1_pruned': True, 'build_failed': True, 'l3_passed': False},
            diff_sha256=diff_sha256,
            diff_excerpt=truncate_utf8_bytes(diff_excerpt, 2000),
        )
    )
    prune_cmd = bus.publish(
        idem_key=f'l1-build-prune-{wave_id}-s{slot_index}-{candidate_id}',
        issuer='PY_BUILDER_L1',
        cmd_type=OutboxCommandType.CASCADE_PRUNE,
        payload={
            'wave_id': wave_id,
            'slot_index': slot_index,
            'candidate_id': candidate_id,
            'stage': 'L1_BUILD_FAIL',
            'stderr_bytes': len(compact_err.encode('utf-8')),
        },
    )
    bus.record_wave_slot_status(
        wave_id,
        WaveSlotStatus(
            slot_index=slot_index,
            candidate_id=candidate_id,
            parent_id=parent_id,
            capsule_id=capsule_id,
            l0_status='PASS',
            l1_status='FAIL',
            l2_status='SKIPPED',
            l3_status='SKIPPED',
            prune_reason='L1_BUILD_FAIL',
        ),
    )

    # Check whether this patch touched CUDA (.cu / .cuh) files
    is_cuda_patch = (
        any(str(p).endswith(('.cu', '.cuh')) for p in touched_paths)
        if touched_paths
        else ('.cu' in stderr_text or capsule_id == 'backend.build_quantized_matmul_kernel')
    )
    states = _capsule_runtime_map(home)
    prev_state = states.get(capsule_id) or {}
    cu_fails = int(prev_state.get('consecutive_cu_failures', 0))
    fallback_active = bool(prev_state.get('fallback_cpp_active', False))
    stoploss_cmd = None

    if is_cuda_patch:
        cu_fails += 1
        bus.record_capsule_runtime_state(
            capsule_id,
            consecutive_cu_failures=cu_fails,
            fallback_cpp_active=fallback_active,
        )
        if cu_fails >= L1_CU_FAIL_STOPLOSS:
            stoploss_cmd = bus.publish(
                idem_key=f'stoploss-{capsule_id}-{wave_id}-s{slot_index}-n{cu_fails}',
                issuer='PY_BUILDER_L1',
                cmd_type=OutboxCommandType.STOP_LOSS_FALLBACK,
                payload={
                    'capsule_id': capsule_id,
                    'wave_id': wave_id,
                    'consecutive_cu_failures': cu_fails,
                    'action': 'narrow_to_cpp_or_switch_capsule',
                },
            )

    return {
        'diagnostic': diag,
        'prune_cmd': prune_cmd,
        'consecutive_cu_failures': cu_fails,
        'stoploss_cmd': stoploss_cmd,
    }


def on_l1_build_success(
    factory_home: str | Path,
    binary: CompiledCandidateBinary,
    *,
    touched_paths: Sequence[str] = (),
) -> CompiledCandidateBinary:
    """[E21a] Record surviving SM121 binary and reset `.cu` consecutive failure streak on `.cu` success."""
    home = Path(factory_home).expanduser().resolve()
    bus = OutboxBus(home)
    if any(str(p).endswith(('.cu', '.cuh')) for p in touched_paths):
        prev = _capsule_runtime_map(home).get(binary.capsule_id) or {}
        bus.record_capsule_runtime_state(
            binary.capsule_id,
            consecutive_cu_failures=0,
            fallback_cpp_active=bool(prev.get('fallback_cpp_active', False)),
        )
    bus.record_wave_slot_status(
        binary.wave_id,
        WaveSlotStatus(
            slot_index=binary.slot_index,
            candidate_id=binary.candidate_id,
            parent_id=binary.parent_id,
            capsule_id=binary.capsule_id,
            l0_status='PASS',
            l1_status='PASS',
            binary_sha256=binary.binary_sha256,
        ),
    )
    return binary


def run_l1_sm121_build(
    factory_home: str | Path,
    *,
    wave_id: str,
    slot_index: int,
    parent_id: str,
    capsule_id: str,
    candidate_id: str,
    diff_sha256: str,
    worktree_dir: str | Path,
    build_cmd: Sequence[str],
    output_binary_path: str | Path,
    touched_paths: Sequence[str] = (),
    worker_log_path: str | Path | None = None,
    timeout_s: float = 600.0,
    max_parallel_jobs: int = 6,
    mem_probe_fn: Callable[[], float | None] | None = None,
) -> CompiledCandidateBinary | None:
    """[E16c, E17, E18b, F04, F11] Execute Phase A SM121 build under serial lock & <=6 parallel jobs."""
    import subprocess
    import time

    home = Path(factory_home).expanduser().resolve()
    log_path = Path(worker_log_path) if worker_log_path is not None else (home / 'worker.log')
    log_path.parent.mkdir(parents=True, exist_ok=True)

    probe_kwargs = {'mem_probe_fn': mem_probe_fn} if mem_probe_fn is not None else {}
    headroom_ok, _, headroom_msg = check_phase_a_build_headroom(**probe_kwargs)
    if not headroom_ok:
        on_l1_build_fail(
            home,
            wave_id=wave_id,
            slot_index=slot_index,
            parent_id=parent_id,
            capsule_id=capsule_id,
            candidate_id=candidate_id,
            stderr_text=headroom_msg,
            touched_paths=touched_paths,
        )
        return None

    capped_jobs = max(1, min(int(max_parallel_jobs), 6))
    env = {
        **os.environ,
        'CMAKE_BUILD_PARALLEL_LEVEL': str(capped_jobs),
        'PYTHONUNBUFFERED': '1',
    }
    t0 = time.monotonic()
    captured_lines: list[str] = []

    # F11: Hold Phase A serial lock during compilation so no LLM RPC contends for 118 GiB unified RAM
    with global_serial_inference_lock(home / 'locks'), log_path.open('a', encoding='utf-8', buffering=1) as log_f:
        proc = subprocess.Popen(
            list(build_cmd),
            cwd=str(worktree_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        timed_out = False
        deadline = time.monotonic() + float(timeout_s)
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                log_f.write(line)
                log_f.flush()
                captured_lines.append(line)
                if time.monotonic() > deadline:
                    timed_out = True
                    terminate_process_group(proc.pid, grace_s=1.0)
                    break
            proc.wait(timeout=max(1.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            terminate_process_group(proc.pid, grace_s=1.0)
            proc.wait()

    out_bin = Path(output_binary_path)
    if timed_out or proc.returncode != 0 or not out_bin.is_file():
        err_blob = ''.join(captured_lines)
        if timed_out:
            err_blob = f'error: SM121 build timed out after {timeout_s}s\n' + err_blob
        on_l1_build_fail(
            home,
            wave_id=wave_id,
            slot_index=slot_index,
            parent_id=parent_id,
            capsule_id=capsule_id,
            candidate_id=candidate_id,
            stderr_text=err_blob,
            touched_paths=touched_paths,
        )
        return None

    bin_sha = hashlib.sha256(out_bin.read_bytes()).hexdigest()
    built = CompiledCandidateBinary(
        candidate_id=candidate_id,
        wave_id=wave_id,
        slot_index=slot_index,
        parent_id=parent_id,
        capsule_id=capsule_id,
        binary_path=str(out_bin.resolve()),
        binary_sha256=bin_sha,
        diff_sha256=diff_sha256,
        build_elapsed_s=round(time.monotonic() - t0, 3),
    )
    return on_l1_build_success(home, built, touched_paths=touched_paths)


def on_phase_a_l1_complete(
    factory_home: str | Path,
    *,
    wave_id: str,
    surviving_binaries: Sequence[CompiledCandidateBinary],
    campaign_id: str | None = None,
) -> dict[str, Any]:
    """[E19, F06] Emit ``PHASE_SWITCH(to=PHASE_B)`` ONLY when 1..4 L1 binaries survive; skip Phase B on 0."""
    home = Path(factory_home).expanduser().resolve()
    survivors = list(surviving_binaries)
    if not survivors:
        return {
            'enter_phase_b': False,
            'phase_switch_cmd': None,
            'reason': 'zero_l1_survivors_stay_in_phase_a',
        }
    if len(survivors) > 4:
        raise ValueError(f'Wave {wave_id} exceeds 4 surviving binaries cap ({len(survivors)})')
    bus = OutboxBus(home)
    sw_payload: dict[str, Any] = {
        'to': RsiPhase.PHASE_B.value,
        'wave_id': wave_id,
        'surviving_count': len(survivors),
        'binaries': [b.to_dict() for b in survivors],
    }
    if campaign_id:
        sw_payload['campaign_id'] = campaign_id
    cmd = bus.publish(
        idem_key=f'phase-switch-b-{wave_id}',
        issuer='PY_WAVE_EXECUTOR',
        cmd_type=OutboxCommandType.PHASE_SWITCH,
        payload=sw_payload,
    )
    return {
        'enter_phase_b': True,
        'phase_switch_cmd': cmd,
        'reason': 'l1_survivors_batched_for_phase_b',
    }


def _extract_finite_metric(source: Mapping[str, Any] | None, key: str) -> float | None:
    if not source:
        return None
    val = source.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        import math
        if math.isfinite(fval):
            return fval
    return None


def on_l2_bench_result(
    factory_home: str | Path,
    *,
    binary: CompiledCandidateBinary,
    parent_tok_s: float | None,
    candidate_tok_s: float | None,
    returncode: int = 0,
    timed_out: bool = False,
    stderr_text: str = '',
    diff_excerpt: str = '',
    l2_metrics: Mapping[str, Any] | None = None,
) -> L2BenchResult:
    """[E18c, E21c, F08] Evaluate L2 paired fast benchmark; emit ``CASCADE_PRUNE`` if < 1.005x or crashed."""
    home = Path(factory_home).expanduser().resolve()
    res = evaluate_l2_benchmark(
        candidate_id=binary.candidate_id,
        wave_id=binary.wave_id,
        slot_index=binary.slot_index,
        parent_id=binary.parent_id,
        capsule_id=binary.capsule_id,
        parent_tok_s=parent_tok_s,
        candidate_tok_s=candidate_tok_s,
        returncode=returncode,
        timed_out=timed_out,
        stderr_text=stderr_text,
    )
    bus = OutboxBus(home)
    if res.passed:
        bus.record_wave_slot_status(
            binary.wave_id,
            WaveSlotStatus(
                slot_index=binary.slot_index,
                candidate_id=binary.candidate_id,
                parent_id=binary.parent_id,
                capsule_id=binary.capsule_id,
                l0_status='PASS',
                l1_status='PASS',
                l2_status='PASS',
                speedup_ratio=res.speedup_ratio,
                candidate_tok_s=res.candidate_tok_s,
                binary_sha256=binary.binary_sha256,
            ),
        )
    else:
        if res.diagnostic is not None:
            bus.record_failure_diagnostic(res.diagnostic)
        l2_scores: dict[str, float] = {'speedup_ratio': float(res.speedup_ratio or 0.0)}
        if res.candidate_tok_s is not None and not isinstance(res.candidate_tok_s, bool):
            l2_scores['tok_s'] = float(res.candidate_tok_s)
        if res.parent_tok_s is not None and not isinstance(res.parent_tok_s, bool):
            l2_scores['parent_tok_s'] = float(res.parent_tok_s)
        for mkey in ('prefill_tok_s', 'ttft_ms', 'tpot_ms', 'peak_mem_mib'):
            mval = _extract_finite_metric(l2_metrics, mkey)
            if mval is not None:
                l2_scores[mkey] = mval
        bus.record_lineage_node(
            LineageNodeRecord(
                node_id=binary.candidate_id,
                parent_id=binary.parent_id,
                wave_id=binary.wave_id,
                capsule_id=binary.capsule_id,
                commit_or_tree=binary.tree_sha or binary.diff_sha256[:12] or '9048bad8d',
                verdict=NodeVerdict.PRUNED.value,
                scores=l2_scores,
                flags={'l2_pruned': True, 'l3_passed': False, 'crashed': res.stage == 'L2_CRASH'},
                diff_sha256=binary.diff_sha256,
                diff_excerpt=truncate_utf8_bytes(diff_excerpt, 2000),
                binary_sha256=binary.binary_sha256,
            )
        )
        bus.publish(
            idem_key=f'l2-prune-{binary.wave_id}-s{binary.slot_index}-{binary.candidate_id}',
            issuer='PY_BENCH_L2',
            cmd_type=OutboxCommandType.CASCADE_PRUNE,
            payload={
                'wave_id': binary.wave_id,
                'slot_index': binary.slot_index,
                'candidate_id': binary.candidate_id,
                'stage': res.stage,
                'speedup_ratio': res.speedup_ratio,
            },
        )
        bus.record_wave_slot_status(
            binary.wave_id,
            WaveSlotStatus(
                slot_index=binary.slot_index,
                candidate_id=binary.candidate_id,
                parent_id=binary.parent_id,
                capsule_id=binary.capsule_id,
                l0_status='PASS',
                l1_status='PASS',
                l2_status='PRUNED',
                l3_status='SKIPPED',
                speedup_ratio=res.speedup_ratio,
                candidate_tok_s=res.candidate_tok_s,
                binary_sha256=binary.binary_sha256,
                prune_reason=res.stage,
            ),
        )
    return res


def on_l3_oracle_receipt(
    factory_home: str | Path,
    *,
    binary: CompiledCandidateBinary,
    verdict: str,
    gsm8k_cases: int,
    gsm8k_drop_pp: float,
    ppl_ratio: float,
    candidate_tok_s: float,
    parent_tok_s: float,
    diff_excerpt: str = '',
    failure_reason: str = '',
    l3_receipt: Mapping[str, Any] | None = None,
    l2_metrics: Mapping[str, Any] | None = None,
) -> tuple[VerificationReceipt, LineageNodeRecord]:
    """[E22, F09] Persist immutable L3 ``VerificationReceipt`` and ``LineageNodeRecord`` (L3_PASS / L3_FAIL)."""
    home = Path(factory_home).expanduser().resolve()
    bus = OutboxBus(home)
    speedup = candidate_tok_s / parent_tok_s if parent_tok_s > 0 else 0.0
    resolved_verdict = (
        NodeVerdict.L3_PASS.value
        if verdict == NodeVerdict.L3_PASS.value
        else NodeVerdict.L3_FAIL.value
    )

    acc_block = ((l3_receipt or {}).get('result') or {}).get('accuracy') or {}
    ppl_block = ((l3_receipt or {}).get('result') or {}).get('perplexity') or {}
    receipt_sha = str((l3_receipt or {}).get('sha256') or '')

    cand_acc = _extract_finite_metric(acc_block, 'candidate_accuracy')
    ref_acc = _extract_finite_metric(acc_block, 'reference_accuracy')
    ci_low = _extract_finite_metric(acc_block, 'ci_low_pp')
    ci_high = _extract_finite_metric(acc_block, 'ci_high_pp')
    cand_ppl = _extract_finite_metric(ppl_block, 'candidate')
    ref_ppl = _extract_finite_metric(ppl_block, 'reference')
    ppl_tok_raw = ppl_block.get('token_count')
    ppl_tok = int(ppl_tok_raw) if isinstance(ppl_tok_raw, int) and not isinstance(ppl_tok_raw, bool) else None

    prefill_tok_s = _extract_finite_metric(l2_metrics, 'prefill_tok_s')
    ttft_ms = _extract_finite_metric(l2_metrics, 'ttft_ms')
    tpot_ms = _extract_finite_metric(l2_metrics, 'tpot_ms')
    peak_mem_mib = _extract_finite_metric(l2_metrics, 'peak_mem_mib')

    receipt = VerificationReceipt(
        receipt_id=f'l3-{binary.wave_id}-{binary.candidate_id}',
        candidate_id=binary.candidate_id,
        parent_id=binary.parent_id,
        wave_id=binary.wave_id,
        capsule_id=binary.capsule_id,
        binary_sha256=binary.binary_sha256,
        verdict=resolved_verdict,
        gsm8k_cases=int(gsm8k_cases),
        gsm8k_drop_pp=float(gsm8k_drop_pp),
        ppl_ratio=float(ppl_ratio),
        candidate_tok_s=float(candidate_tok_s),
        parent_tok_s=float(parent_tok_s),
        speedup_ratio=float(speedup),
        gsm8k_accuracy=cand_acc,
        gsm8k_ref_accuracy=ref_acc,
        ci_low_pp=ci_low,
        ci_high_pp=ci_high,
        ppl=cand_ppl,
        ref_ppl=ref_ppl,
        ppl_tokens=ppl_tok,
        receipt_sha256=receipt_sha,
        prefill_tok_s=prefill_tok_s,
        ttft_ms=ttft_ms,
        tpot_ms=tpot_ms,
        peak_mem_mib=peak_mem_mib,
    )
    bus.record_verification_receipt(receipt)

    node_scores: dict[str, float] = {
        'tok_s': float(candidate_tok_s),
        'parent_tok_s': float(parent_tok_s),
        'speedup_ratio': float(speedup),
        'gsm8k_drop_pp': float(gsm8k_drop_pp),
        'ppl_ratio': float(ppl_ratio),
    }
    for k_opt, v_opt in (
        ('gsm8k_accuracy', cand_acc),
        ('gsm8k_ref_accuracy', ref_acc),
        ('ci_low_pp', ci_low),
        ('ci_high_pp', ci_high),
        ('ppl', cand_ppl),
        ('ref_ppl', ref_ppl),
        ('prefill_tok_s', prefill_tok_s),
        ('ttft_ms', ttft_ms),
        ('tpot_ms', tpot_ms),
        ('peak_mem_mib', peak_mem_mib),
    ):
        if v_opt is not None:
            node_scores[k_opt] = float(v_opt)

    node = LineageNodeRecord(
        node_id=binary.candidate_id,
        parent_id=binary.parent_id,
        wave_id=binary.wave_id,
        capsule_id=binary.capsule_id,
        commit_or_tree=binary.tree_sha or binary.diff_sha256[:12] or '9048bad8d',
        verdict=resolved_verdict,
        scores=node_scores,
        flags={
            'l3_passed': resolved_verdict == NodeVerdict.L3_PASS.value,
            'cache_hit': bool(binary.cache_hit),
        },
        diff_sha256=binary.diff_sha256,
        diff_excerpt=diff_excerpt,
        binary_sha256=binary.binary_sha256,
    )
    bus.record_lineage_node(node)
    bus.record_wave_slot_status(
        binary.wave_id,
        WaveSlotStatus(
            slot_index=binary.slot_index,
            candidate_id=binary.candidate_id,
            parent_id=binary.parent_id,
            capsule_id=binary.capsule_id,
            l0_status='PASS',
            l1_status='PASS',
            l2_status='PASS',
            l3_status=resolved_verdict,
            speedup_ratio=speedup,
            candidate_tok_s=candidate_tok_s,
            binary_sha256=binary.binary_sha256,
            prune_reason=None if resolved_verdict == NodeVerdict.L3_PASS.value else 'L3_QUALITY_FAIL',
        ),
    )

    if resolved_verdict == NodeVerdict.L3_FAIL.value:
        bus.record_failure_diagnostic(
            FailureDiagnosticRecord(
                diag_id=f'diag-{binary.wave_id}-s{binary.slot_index}-l3-fail',
                wave_id=binary.wave_id,
                slot_index=binary.slot_index,
                parent_id=binary.parent_id,
                capsule_id=binary.capsule_id,
                candidate_id=binary.candidate_id,
                stage='L3_QUALITY_FAIL',
                error_summary=(
                    failure_reason
                    or f'L3 rejected: gsm8k_cases={gsm8k_cases}, drop_pp={gsm8k_drop_pp:.2f}, ppl_ratio={ppl_ratio:.5f}'
                ),
                metrics={
                    'gsm8k_cases': float(gsm8k_cases),
                    'gsm8k_drop_pp': float(gsm8k_drop_pp),
                    'ppl_ratio': float(ppl_ratio),
                },
            )
        )
    return receipt, node


def poll_wave_outbox(factory_home: str | Path) -> list[OutboxAck]:
    """[E05a, E06a] Poll and consume ``CASCADE_PRUNE`` and ``TACTIC_WRITE`` commands in WaveExecutor."""
    home = Path(factory_home).expanduser().resolve()
    bus = OutboxBus(home)
    pending = bus.poll_unacked(
        consumer='PY_WAVE_EXECUTOR',
        cmd_types=[OutboxCommandType.CASCADE_PRUNE, OutboxCommandType.TACTIC_WRITE],
    )
    acks: list[OutboxAck] = []
    for cmd in pending:
        if cmd.cmd_type == OutboxCommandType.CASCADE_PRUNE.value:
            acks.append(
                bus.ack(
                    cmd,
                    consumer='PY_WAVE_EXECUTOR',
                    status=OutboxAckStatus.APPLIED,
                    detail=f"pruned slot={cmd.payload.get('slot_index')} stage={cmd.payload.get('stage')}",
                )
            )
        elif cmd.cmd_type == OutboxCommandType.TACTIC_WRITE.value:
            raw_tactics = cmd.payload.get('tactics') or []
            try:
                saved = persist_tactic_entries(home, raw_tactics, task_id=cmd.task_id)
                refresh_cc_scorecard_file(home)
                acks.append(
                    bus.ack(
                        cmd,
                        consumer='PY_WAVE_EXECUTOR',
                        status=OutboxAckStatus.APPLIED,
                        detail=f'persisted {len(saved)} tactic(s) to tactics_ledger',
                    )
                )
            except Exception as exc:
                acks.append(
                    bus.ack(
                        cmd,
                        consumer='PY_WAVE_EXECUTOR',
                        status=OutboxAckStatus.REJECTED,
                        detail=str(exc)[:300],
                    )
                )
    return acks


def poll_controller_outbox(
    factory_home: str | Path,
    *,
    dispatch_db_path: str | Path | None = None,
    hw_gate: HardwareIsolationGate | None = None,
    worktree_dirs: Sequence[str | Path] = (),
) -> list[OutboxAck]:
    """[E05b, E06b, E20a-d, F07, F10, F14] Consume ``PHASE_SWITCH`` and ``HARD_STOP`` in Controller."""
    home = Path(factory_home).expanduser().resolve()
    dispatch_db = (
        Path(dispatch_db_path)
        if dispatch_db_path is not None
        else (hw_gate.dispatch_db if hw_gate is not None else (home / DEFAULT_SPARK_DISPATCH_DB_NAME))
    )
    gate = hw_gate or HardwareIsolationGate(dispatch_db)
    bus = OutboxBus(home)
    pending = bus.poll_unacked(
        consumer='PY_CONTROLLER',
        cmd_types=[OutboxCommandType.PHASE_SWITCH, OutboxCommandType.HARD_STOP],
    )
    acks: list[OutboxAck] = []
    for cmd in pending:
        if cmd.cmd_type == OutboxCommandType.HARD_STOP.value:
            reclaim = hard_stop_and_reclaim(dispatch_db, worktree_dirs=worktree_dirs)
            acks.append(
                bus.ack(
                    cmd,
                    consumer='PY_CONTROLLER',
                    status=OutboxAckStatus.APPLIED,
                    detail=f"killed_pgids={len(reclaim['killed_pgids'])} released={len(reclaim['released_jobs'])}",
                )
            )
        elif cmd.cmd_type == OutboxCommandType.PHASE_SWITCH.value:
            target_phase = str(cmd.payload.get('to') or '')
            wave_id = str(cmd.payload.get('wave_id') or 'wave_active')
            campaign_id = str(cmd.payload.get('campaign_id') or cmd.task_id)
            if target_phase == RsiPhase.PHASE_B.value:
                clear = gate.enter_phase_b(
                    campaign_id=campaign_id,
                    wave_id=wave_id,
                    eval_pgid=cmd.payload.get('pgid'),
                )
                if clear.passed:
                    acks.append(
                        bus.ack(
                            cmd,
                            consumer='PY_CONTROLLER',
                            status=OutboxAckStatus.APPLIED,
                            detail=f'PHASE_B isolated: mem={clear.mem_available_gib}GiB procs={clear.active_gpu_procs}',
                        )
                    )
                else:
                    acks.append(
                        bus.ack(
                            cmd,
                            consumer='PY_CONTROLLER',
                            status=OutboxAckStatus.REJECTED,
                            detail=clear.alert or 'HW_GATE_BLOCKED',
                        )
                    )
            elif target_phase == RsiPhase.PHASE_A.value:
                ok, note = gate.restore_phase_a(job_id=cmd.payload.get('job_id'))
                acks.append(
                    bus.ack(
                        cmd,
                        consumer='PY_CONTROLLER',
                        status=OutboxAckStatus.APPLIED if ok else OutboxAckStatus.REJECTED,
                        detail=note,
                    )
                )
            else:
                acks.append(
                    bus.ack(
                        cmd,
                        consumer='PY_CONTROLLER',
                        status=OutboxAckStatus.REJECTED,
                        detail=f'Unknown PHASE_SWITCH target: {target_phase!r}',
                    )
                )
    return acks


def poll_scheduler_outbox(
    factory_home: str | Path,
    *,
    task_id: str = DEFAULT_CONTROL_TASK_ID,
) -> list[OutboxAck]:
    """[E00b, E05c, E06c, F05] Consume ``PLAN_PATCH`` and ``STOP_LOSS_FALLBACK`` in Scheduler."""
    home = Path(factory_home).expanduser().resolve()
    bus = OutboxBus(home)
    specs = load_spark_capsule_specs()
    pending = bus.poll_unacked(
        consumer='PY_SCHEDULER',
        cmd_types=[OutboxCommandType.PLAN_PATCH, OutboxCommandType.STOP_LOSS_FALLBACK],
    )
    acks: list[OutboxAck] = []
    for cmd in pending:
        if cmd.cmd_type == OutboxCommandType.PLAN_PATCH.value:
            try:
                res = apply_plan_patch_via_m2(home, task_id=task_id, payload=cmd.payload)
                acks.append(
                    bus.ack(
                        cmd,
                        consumer='PY_SCHEDULER',
                        status=OutboxAckStatus.APPLIED,
                        detail=json.dumps(res, sort_keys=True)[:240],
                    )
                )
            except Exception as exc:
                acks.append(
                    bus.ack(
                        cmd,
                        consumer='PY_SCHEDULER',
                        status=OutboxAckStatus.REJECTED,
                        detail=str(exc)[:240],
                    )
                )
        elif cmd.cmd_type == OutboxCommandType.STOP_LOSS_FALLBACK.value:
            cid = str(cmd.payload.get('capsule_id') or '')
            spec = specs.get(cid) or {}
            fallback_cc = spec.get('fallback_capsule')
            # Reset consecutive .cu failure counter and activate .cpp fallback / switch capsule (F05)
            if fallback_cc and fallback_cc in specs:
                bus.record_capsule_runtime_state(
                    cid,
                    consecutive_cu_failures=0,
                    fallback_cpp_active=True,
                )
                bus.record_capsule_runtime_state(
                    fallback_cc,
                    consecutive_cu_failures=0,
                    fallback_cpp_active=True,
                )
                apply_plan_patch_via_m2(
                    home,
                    task_id=task_id,
                    payload={
                        'active_capsules': [fallback_cc],
                        'reason': f'STOP_LOSS_FALLBACK switched {cid} -> {fallback_cc} (.cpp middle-layer)',
                    },
                )
                detail = f'switched {cid} -> {fallback_cc} (.cpp fallback) and zeroed .cu fail counter'
            else:
                bus.record_capsule_runtime_state(
                    cid or DEFAULT_DEMO_CAPSULES[1],
                    consecutive_cu_failures=0,
                    fallback_cpp_active=True,
                )
                detail = f'narrowed {cid or DEFAULT_DEMO_CAPSULES[1]} to .cpp fallback and zeroed .cu fail counter'
            acks.append(
                bus.ack(
                    cmd,
                    consumer='PY_SCHEDULER',
                    status=OutboxAckStatus.APPLIED,
                    detail=detail,
                )
            )
    return acks


def run_wave_reflection(
    factory_home: str | Path,
    *,
    wave_id: str,
    llm_extract_fn: Callable[[str, str | None], str | list[dict[str, Any]] | dict[str, Any]] | None = None,
) -> ReflectionResult:
    """[E24a-b] Read ONLY ``WaveAttributionCard`` (<=8KB), extract 1-3 tactics, emit & apply ``TACTIC_WRITE``."""
    home = Path(factory_home).expanduser().resolve()
    proj = BlackboardProjector(home, capsule_specs=load_spark_capsule_specs())
    card = proj.project_wave_attribution_card(wave_id)
    result = distill_wave_tactics(card, llm_extract_fn=llm_extract_fn)
    if (
        result.status == OutboxAckStatus.APPLIED.value
        and result.outbox_cmd_type == OutboxCommandType.TACTIC_WRITE.value
        and result.tactic_write_payload is not None
    ):
        bus = OutboxBus(home)
        digest = hashlib.sha256(json.dumps(result.tactic_write_payload, sort_keys=True).encode('utf-8')).hexdigest()[:10]
        bus.publish(
            idem_key=f'tactic-write-{wave_id}-{digest}',
            issuer='AGT_WAVE_REFLECTOR',
            cmd_type=OutboxCommandType.TACTIC_WRITE,
            payload=result.tactic_write_payload,
        )
        poll_wave_outbox(home)
    return result


def finish_phase_b_and_reflect(
    factory_home: str | Path,
    *,
    wave_id: str,
    job_id: str | None = None,
    dispatch_db_path: str | Path | None = None,
    hw_gate: HardwareIsolationGate | None = None,
    llm_extract_fn: Callable[[str, str | None], str | list[dict[str, Any]] | dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """[E23b, E24a-b] Emit ``PHASE_SWITCH(to=PHASE_A)``, restore dual models, then run Wave Reflector."""
    home = Path(factory_home).expanduser().resolve()
    bus = OutboxBus(home)
    cmd = bus.publish(
        idem_key=f'phase-switch-a-{wave_id}',
        issuer='PY_WAVE_EXECUTOR',
        cmd_type=OutboxCommandType.PHASE_SWITCH,
        payload={'to': RsiPhase.PHASE_A.value, 'wave_id': wave_id, 'job_id': job_id},
    )
    acks = poll_controller_outbox(home, dispatch_db_path=dispatch_db_path, hw_gate=hw_gate)
    switch_ack = next((a for a in acks if a.cmd_seq == cmd.cmd_seq), None)
    reflection = None
    if switch_ack is not None and switch_ack.status == OutboxAckStatus.APPLIED.value:
        reflection = run_wave_reflection(home, wave_id=wave_id, llm_extract_fn=llm_extract_fn)
    return {
        'phase_switch_cmd': cmd,
        'phase_switch_ack': switch_ack,
        'reflection': reflection,
    }


def recover_after_crash(
    factory_home: str | Path,
    *,
    dispatch_db_path: str | Path | None = None,
    worktree_dirs: Sequence[str | Path] = (),
    hw_gate: HardwareIsolationGate | None = None,
    now_ts: float | None = None,
    killpg_fn: Callable[[int, int], None] = os.killpg,
) -> dict[str, Any]:
    """[F14] Post-crash/restart recovery: kill orphan PGIDs, release GPU leases, expire stale cmds, replay live cmds."""
    home = Path(factory_home).expanduser().resolve()
    dispatch_db = (
        Path(dispatch_db_path)
        if dispatch_db_path is not None
        else (hw_gate.dispatch_db if hw_gate is not None else (home / DEFAULT_SPARK_DISPATCH_DB_NAME))
    )
    reclaim = hard_stop_and_reclaim(
        dispatch_db,
        worktree_dirs=worktree_dirs,
        grace_s=0.1,
        killpg_fn=killpg_fn,
    )
    bus = OutboxBus(home)
    if (home / 'factory.sqlite').is_file():
        # Auto-expire stale TTL commands first
        bus.poll_unacked(consumer='PY_CONTROLLER', now_ts=now_ts)
    ctrl_acks = poll_controller_outbox(home, dispatch_db_path=dispatch_db, hw_gate=hw_gate, worktree_dirs=worktree_dirs)
    sched_acks = poll_scheduler_outbox(home)
    wave_acks = poll_wave_outbox(home)
    return {
        'reclaim': reclaim,
        'controller_acks': [a.to_dict() for a in ctrl_acks],
        'scheduler_acks': [a.to_dict() for a in sched_acks],
        'wave_acks': [a.to_dict() for a in wave_acks],
    }


# ============================================================================
# Ultra-thin Opt-In Delegates Called from M2 [HOOK-ONLY] Files (3-6 lines each)
# ============================================================================
def maybe_on_controller_checkpoint(factory_home: str | Path) -> None:
    if is_spark_rsi_enabled(factory_home):
        poll_controller_outbox(factory_home)


def maybe_on_scheduler_checkpoint(host: Any, task_id: str) -> None:
    if getattr(host, '_db', None) is not None and host._db.in_transaction:
        return
    if getattr(host, '_db', None) is not None and host._db.execute('PRAGMA query_only').fetchone()[0]:
        return
    home = getattr(host, 'home', host)
    if home is not None and is_spark_rsi_enabled(home):
        poll_scheduler_outbox(home, task_id=task_id)


def maybe_on_wave_checkpoint(factory_home: str | Path, spec: Mapping[str, Any] | None = None) -> None:
    if is_spark_rsi_enabled(factory_home, spec=spec):
        poll_wave_outbox(factory_home)


def maybe_enrich_actor_turn(
    factory_home: str | Path,
    task_id: str,
    node_id: str | None,
    message: dict[str, Any],
) -> None:
    if not is_spark_rsi_enabled(factory_home):
        return
    trace_file = Path(factory_home) / 'sessions' / f'{task_id}.trace.jsonl'
    append_actor_trace_unbuffered(
        trace_file,
        {'event': 'spark_rsi_actor_dispatch', 'task_id': task_id, 'node_id': node_id},
    )
    wave_id = str(os.environ.get('SPARK_RSI_WAVE_ID') or '')
    if wave_id:
        slots = allocate_wave_slots(factory_home, wave_id)
        if slots:
            bundle = build_actor_prompt_bundle(factory_home, slots[0])
            message['spark_rsi_context'] = bundle.rendered_prompt


def maybe_on_cdr_build_error(
    worktree_dir: str | Path,
    stderr_text: str,
) -> None:
    if not is_spark_rsi_enabled():
        return
    home = os.environ.get('SPARK_RSI_HOME') or os.environ.get('FACTORY_HOME')
    if not home:
        return
    on_l1_build_fail(
        home,
        wave_id=os.environ.get('SPARK_RSI_WAVE_ID', 'wave_cdr'),
        slot_index=int(os.environ.get('SPARK_RSI_SLOT_INDEX', '0')),
        parent_id=os.environ.get('SPARK_RSI_PARENT_ID', 'baseline_9048bad8d'),
        capsule_id=os.environ.get('SPARK_RSI_CAPSULE_ID', DEFAULT_DEMO_CAPSULES[0]),
        candidate_id=f'cdr-{Path(worktree_dir).name}',
        stderr_text=stderr_text,
    )


def maybe_reclaim_spark_isolation(dispatch_db_path: str | Path | None = None) -> dict[str, Any] | None:
    if not is_spark_rsi_enabled():
        return None
    db_path = dispatch_db_path or os.environ.get('SPARK_RSI_DISPATCH_DB')
    if not db_path:
        env_home = (os.environ.get('SPARK_RSI_HOME') or os.environ.get('FACTORY_HOME') or '').strip()
        if env_home:
            db_path = Path(env_home) / DEFAULT_SPARK_DISPATCH_DB_NAME
    if not db_path:
        return None
    return hard_stop_and_reclaim(db_path)
