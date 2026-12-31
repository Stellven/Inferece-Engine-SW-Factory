#!/usr/bin/env python3
"""Stage 7.3-7.4: Multi-Wave Autonomous Spark RSI Production Campaign Driver (gx10-004d).

Executes >= 8 waves (>= 24 real evaluated slots) of closed-loop SM121 inference engine
self-improvement on llama.cpp@9048bad8d with:
  - Hard startup contract & anti-cheat verification (zero SMOKE_/BYPASS_/MOCK_ switches).
  - Crash-safe --resume reconciliation (PGID reclaim, lease release, TTL expiry, dirty worktree reset).
  - Deterministic argmax(w_i) + in-wave virtual N+1 slot selection across both targeted capsules.
  - 100% SVC_QWEN3_30B-authored C++/CUDA edits via source_workbench with full .trace.jsonl provenance.
  - L0 3-tier novelty gate (<=2 retries + conditional SVC_LFM25_24B semantic dedup at 3-gram >= 0.80).
  - Heterogeneous SVC_LFM25_24B review + L1 SM121 incremental build (-j 6, 3x .cu stop-loss fallback).
  - Batched Phase A -> Phase B physical GPU clear-out (0 GPU procs & MemAvailable >= 108.0 GiB).
  - Same-session paired L2 fast benchmark (>= 1.005x) -> immutable L3 lab_quality.py (368 GSM8K + PPL).
  - Phase B -> Phase A dual-model restoration + WaveAttributionCard (<=8KB) reflection -> tactics_ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from _campaign_lib import (
    assert_frozen_contracts_and_judge_integrity,
    detect_smoke_contamination,
    ensure_clean_worktree_slots,
    ensure_cmake_sm121_configured,
    ensure_repo_and_site_on_syspath,
    make_phase_a_model_callbacks,
    measure_l2_decode_tok_s,
    measure_l3_arm_368_gsm8k_and_ppl,
    prepare_l3_gsm8k_368_suite,
    resolve_runtime_config,
    sha256_file,
    snapshot_built_binaries,
)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or '').strip()
    if '```' in text:
        for block in text.split('```'):
            stripped = block.strip()
            if stripped.startswith('json'):
                stripped = stripped[4:].strip()
            if stripped.startswith('{') and stripped.endswith('}'):
                return json.loads(stripped)
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end <= start:
        raise ValueError('No JSON object found in model output')
    return json.loads(text[start : end + 1])


def _select_focus_window(worktree_dir: Path, rel_path: str, window_lines: int = 95, seed_offset: int = 0) -> tuple[int, int, int, str]:
    """Deterministically extract a real code window from rel_path without line-number prefixes."""
    file_path = worktree_dir / rel_path
    lines = file_path.read_text(encoding='utf-8', errors='replace').splitlines()
    total = len(lines)
    if total <= window_lines:
        return 1, total, total, '\n'.join(lines)

    # Find anchor lines with real C++/CUDA kernels or functions (skipping top license headers)
    anchors: list[int] = []
    markers = ('__global__', '__device__', 'static ', 'inline ', 'void ', 'bool ', 'int ', 'template')
    for idx, ln in enumerate(lines):
        if idx < 15:
            continue
        stripped = ln.lstrip()
        if any(stripped.startswith(m) for m in markers):
            anchors.append(idx)
    if anchors:
        chosen_anchor = anchors[seed_offset % len(anchors)]
        start_idx = max(0, min(chosen_anchor - 5, total - window_lines))
    else:
        start_idx = min(20, max(0, total - window_lines))
    end_idx = min(total, start_idx + window_lines)
    return start_idx + 1, end_idx, total, '\n'.join(lines[start_idx:end_idx])


def _prepare_slot_worktree_at_parent(
    slot_dir: Path,
    parent_id: str,
    patches_dir: Path,
    *,
    baseline_commit: str = '9048bad8d',
) -> None:
    subprocess.run(['git', '-C', str(slot_dir), 'checkout', '--quiet', '--detach', baseline_commit], check=True)
    subprocess.run(['git', '-C', str(slot_dir), 'reset', '--quiet', '--hard', baseline_commit], check=True)
    subprocess.run(['git', '-C', str(slot_dir), 'clean', '-fdx', '--quiet'], check=True)
    if parent_id != 'baseline_9048bad8d':
        parent_patch = patches_dir / f'{parent_id}.patch'
        if not parent_patch.is_file():
            raise FileNotFoundError(f'Missing persisted parent patch for {parent_id}: {parent_patch}')
        subprocess.run(
            ['git', '-C', str(slot_dir), 'apply', str(parent_patch)],
            check=True,
        )


def _synthesize_actor_patch_for_slot(
    *,
    home: Path,
    llm: Any,
    slot: Any,
    wave_number: int,
    candidate_id: str,
    slot_worktree: Path,
    patches_dir: Path,
    trace_path: Path,
    max_l0_retries: int = 2,
) -> tuple[Any, str]:
    """Run 100% SVC_QWEN3_30B multi-turn source_workbench synthesis + PY_GATE_L0 (<=2 retries)."""
    from jiuwenswarm.factory.source_workbench import replacement_text
    from jiuwenswarm.factory.spark_rsi import hooks

    prompt_bundle = hooks.build_actor_prompt_bundle(home, slot)
    allowed_files = [
        rel for rel in prompt_bundle.allowed_touches if (slot_worktree / rel).is_file()
    ]
    if not allowed_files:
        raise RuntimeError(f'No existing whitelisted files in worktree for capsule {slot.capsule_id}')

    file_inventory = '\n'.join(
        f'  - {rel} ({len((slot_worktree / rel).read_text(encoding="utf-8", errors="replace").splitlines())} lines)'
        for rel in allowed_files
    )

    actor_system = (
        'You are AGT_CODE_ACTOR optimizing llama.cpp (commit 9048bad8d) for single-GPU NVIDIA GB10 '
        '(SM121, ARM64, 118 GiB unified memory, 273 GB/s memory bandwidth).\n'
        'You modify source files ONLY through exact `source_workbench` JSON tool actions.\n'
        'RULES:\n'
        '1. Output ONLY a single JSON object (no prose outside JSON).\n'
        '2. Action 1 (inspect more code before editing):\n'
        '   {"action": "read_file", "path": "<whitelisted_rel_path>", "start_line": 1, "end_line": 120}\n'
        '3. Action 2 (apply exact C++/CUDA source optimization):\n'
        '   {"action": "edit_file", "path": "<whitelisted_rel_path>", "hypothesis": "<concise SM121 mechanism>", '
        '"replacements": [{"old": "<EXACT verbatim existing lines>", "new": "<optimized C++/CUDA lines>"}]}\n'
        '4. `old` MUST match existing file text verbatim (exact indentation, zero line numbers, match count == 1). '
        'Keep each replacement surgical (5-25 lines around the changed code) so the JSON stays compact and valid.\n'
        '5. Make active, compilable C++/CUDA optimizations (e.g., dispatch threshold tuning, loop unrolling, '
        '__ldg / const __restrict__ read hints, buffer/graph reserve reuse, fast-path branch specialization, '
        'warp/tile constant tuning) that preserve numerical accuracy on GSM8K and Perplexity. Never touch tests/eval.'
    )

    turn_counter = 0
    feedback_msg = ''
    last_l0_res = None
    accepted_diff = ''

    for retry_idx in range(max_l0_retries + 1):
        _prepare_slot_worktree_at_parent(slot_worktree, slot.parent_id, patches_dir)
        focus_rel = allowed_files[(wave_number * 3 + slot.slot_index + retry_idx) % len(allowed_files)]
        s_ln, e_ln, tot_ln, raw_snippet = _select_focus_window(
            slot_worktree,
            focus_rel,
            window_lines=95,
            seed_offset=wave_number + slot.slot_index + retry_idx,
        )

        user_msg = (
            f'{prompt_bundle.rendered_prompt}\n\n'
            f'=== WORKTREE WHITELISTED FILE INVENTORY ===\n{file_inventory}\n\n'
            f'=== INITIAL SOURCE WINDOW: {focus_rel} (lines {s_ln}..{e_ln} of {tot_ln}) ===\n'
            f'```cpp\n{raw_snippet}\n```\n\n'
            'You may either call `read_file` on any whitelisted file/range to inspect further, '
            'or call `edit_file` now with an exact `old` -> `new` replacement.'
        )
        if feedback_msg:
            user_msg += f'\n\n=== PREVIOUS ATTEMPT REJECTION FEEDBACK (RETRY {retry_idx}/{max_l0_retries}) ===\n{feedback_msg}\n'

        messages: list[dict[str, str]] = [
            {'role': 'system', 'content': actor_system},
            {'role': 'user', 'content': user_msg},
        ]

        cand_diff = ''
        edit_error = ''

        # Up to 4 tool turns within a single L0 attempt (max 3 read_file turns, final turn MUST be edit_file)
        for sub_turn in range(4):
            turn_counter += 1
            t_call = time.time()
            raw_reply = llm.call_qwen3_serial(messages, max_tokens=4096)
            action_type = 'parse_error'
            tool_note = ''
            try:
                act = _extract_json_object(raw_reply)
                action_type = str(act.get('action') or ('edit_file' if 'replacements' in act else '')).strip()
            except Exception as exc:
                act = {}
                edit_error = f'Invalid JSON output: {exc}'
                tool_note = edit_error

            if action_type == 'read_file' and sub_turn < 3:
                req_path = str(act.get('path') or '').strip()
                if req_path not in allowed_files:
                    tool_note = f'Path {req_path!r} is not in allowed_touches. Pick from: {allowed_files}'
                else:
                    lines_all = (slot_worktree / req_path).read_text(encoding='utf-8', errors='replace').splitlines()
                    st_i = max(1, int(act.get('start_line') or 1))
                    en_i = min(len(lines_all), max(st_i, int(act.get('end_line') or (st_i + 100))))
                    window_txt = '\n'.join(lines_all[st_i - 1 : en_i])
                    next_prompt = (
                        'FINAL READ COMPLETE: Your very next response MUST be an `edit_file` JSON object (do NOT call `read_file` again).'
                        if sub_turn == 2
                        else 'Now output your `edit_file` JSON action (or one more `read_file` if essential).'
                    )
                    tool_note = (
                        f'Read {req_path} lines {st_i}..{en_i} of {len(lines_all)}:\n'
                        f'```cpp\n{window_txt}\n```\n{next_prompt}'
                    )
                hooks.append_actor_trace_unbuffered(
                    trace_path,
                    {
                        'ts': round(time.time(), 6),
                        'started_at': round(t_call, 6),
                        'wave_id': slot.wave_id,
                        'wave_number': wave_number,
                        'slot_index': slot.slot_index,
                        'candidate_id': candidate_id,
                        'parent_id': slot.parent_id,
                        'capsule_id': slot.capsule_id,
                        'retry_index': retry_idx,
                        'turn': turn_counter,
                        'role': 'actor',
                        'model': llm.qwen3_model,
                        'system_prompt': actor_system,
                        'query': messages[-1]['content'],
                        'raw_response': raw_reply,
                        'action': 'read_file',
                        'tool_result_preview': tool_note[:600],
                    },
                )
                messages.append({'role': 'assistant', 'content': raw_reply})
                messages.append({'role': 'user', 'content': tool_note})
                continue

            if action_type == 'edit_file':
                req_path = str(act.get('path') or '').strip()
                repls = act.get('replacements')
                try:
                    _prepare_slot_worktree_at_parent(slot_worktree, slot.parent_id, patches_dir)
                    target_path = (slot_worktree / req_path).resolve()
                    if not str(target_path).startswith(str(slot_worktree.resolve()) + os.sep) or not target_path.is_file():
                        raise ValueError(f'Target file does not exist inside worktree: {req_path!r}')
                    src_before = target_path.read_text(encoding='utf-8', errors='replace')
                    src_after = replacement_text(src_before, repls)
                    target_path.write_text(src_after, encoding='utf-8')
                    # Compute incremental diff against parent state currently checked out in slot_worktree
                    if slot.parent_id == 'baseline_9048bad8d':
                        cand_diff = subprocess.check_output(['git', '-C', str(slot_worktree), 'diff'], text=True)
                    else:
                        # Stage parent state transiently or diff full tree against baseline 9048bad8d
                        cand_diff = subprocess.check_output(
                            ['git', '-C', str(slot_worktree), 'diff', '9048bad8d'],
                            text=True,
                        )
                    _prepare_slot_worktree_at_parent(slot_worktree, slot.parent_id, patches_dir)
                    tool_note = f'edit_file applied cleanly ({len(cand_diff)} diff chars)'
                    edit_error = ''
                except Exception as exc:
                    _prepare_slot_worktree_at_parent(slot_worktree, slot.parent_id, patches_dir)
                    edit_error = f'source_workbench edit failed on {req_path!r}: {exc}'
                    tool_note = edit_error

            hooks.append_actor_trace_unbuffered(
                trace_path,
                {
                    'ts': round(time.time(), 6),
                    'started_at': round(t_call, 6),
                    'wave_id': slot.wave_id,
                    'wave_number': wave_number,
                    'slot_index': slot.slot_index,
                    'candidate_id': candidate_id,
                    'parent_id': slot.parent_id,
                    'capsule_id': slot.capsule_id,
                    'retry_index': retry_idx,
                    'turn': turn_counter,
                    'role': 'actor',
                    'model': llm.qwen3_model,
                    'system_prompt': actor_system,
                    'query': messages[-1]['content'],
                    'raw_response': raw_reply,
                    'action': action_type,
                    'tool_result_preview': tool_note[:600],
                },
            )
            if cand_diff or sub_turn == 3:
                break
            messages.append({'role': 'assistant', 'content': raw_reply})
            messages.append(
                {
                    'role': 'user',
                    'content': (
                        f'Tool error: {tool_note}\n'
                        'Output a valid JSON `edit_file` object whose `old` string matches the exact file lines.'
                    ),
                }
            )

        def _git_apply_check(patch_str: str) -> tuple[bool, str]:
            if not patch_str.strip():
                return False, edit_error or 'Empty diff produced'
            normalized_patch = patch_str if patch_str.endswith('\n') else (patch_str + '\n')
            subprocess.run(
                ['git', '-C', str(slot_worktree), 'reset', '--quiet', '--hard', '9048bad8d'],
                check=True,
                capture_output=True,
            )
            chk = subprocess.run(
                ['git', '-C', str(slot_worktree), 'apply', '--check', '-'],
                input=normalized_patch,
                text=True,
                capture_output=True,
            )
            _prepare_slot_worktree_at_parent(slot_worktree, slot.parent_id, patches_dir)
            if chk.returncode == 0:
                return True, 'ok'
            return False, (edit_error + ' ' + chk.stderr.strip()).strip()[:400]

        last_l0_res = hooks.run_l0_gate(
            home,
            candidate_id=candidate_id,
            wave_id=slot.wave_id,
            slot_index=slot.slot_index,
            parent_id=slot.parent_id,
            capsule_id=slot.capsule_id,
            diff_text=cand_diff,
            retry_index=retry_idx,
            fallback_cpp_only=slot.fallback_cpp_only,
            local_patch_check_fn=_git_apply_check,
            semantic_dedup_fn=llm.check_semantic_duplicate_lfm25,
        )
        turn_counter += 1
        hooks.append_actor_trace_unbuffered(
            trace_path,
            {
                'ts': round(time.time(), 6),
                'wave_id': slot.wave_id,
                'wave_number': wave_number,
                'slot_index': slot.slot_index,
                'candidate_id': candidate_id,
                'retry_index': retry_idx,
                'turn': turn_counter,
                'role': 'gate_l0',
                'event': 'l0_gate_verdict',
                'passed': last_l0_res.passed,
                'stage': last_l0_res.stage,
                'max_ngram_similarity': last_l0_res.max_ngram_similarity,
                'feedback': last_l0_res.feedback[:400],
            },
        )
        if last_l0_res.passed:
            accepted_diff = cand_diff
            break
        feedback_msg = f'{last_l0_res.feedback} ({edit_error})'.strip()
        if not last_l0_res.allow_retry:
            break

    return last_l0_res, accepted_diff


def run_campaign(
    *,
    env_file: str | Path | None,
    campaign_id: str,
    target_waves: int = 10,
    min_evaluated_slots: int | None = None,
    slots_per_wave: int = 3,
    max_wall_hours: float = 10.0,
    resume: bool = False,
    leave_phase_a_running: bool = False,
) -> dict[str, Any]:
    if not 2 <= slots_per_wave <= 4:
        raise ValueError('--slots-per-wave must be in [2, 4]')
    if target_waves < 1:
        raise ValueError('--target-waves must be >= 1')

    required_slots = min_evaluated_slots if min_evaluated_slots is not None else (24 if target_waves >= 8 else 0)
    cfg = resolve_runtime_config(env_file)

    # Sec 7.1.3: Hard startup contract, judge area, and smoke-isolation assertions
    contract_check = assert_frozen_contracts_and_judge_integrity(cfg)
    contamination = detect_smoke_contamination(cfg.factory_home)
    if contamination:
        raise RuntimeError(
            f'Smoke test contamination detected in production factory_home ({cfg.factory_home}): {contamination}. '
            'Run anchor_baseline_9048bad8d.py --archive-smoke first.'
        )

    from jiuwenswarm.factory import lab_quality
    from jiuwenswarm.factory.spark_rsi import hooks
    from jiuwenswarm.factory.spark_rsi.adapters.hw_gate import HardwareIsolationGate, hard_stop_and_reclaim
    from jiuwenswarm.factory.spark_rsi.adapters.llm_client import SerialPhaseALlmClient
    from jiuwenswarm.factory.spark_rsi.adapters.m2_store import record_capsule_wave_dispatch
    from jiuwenswarm.factory.spark_rsi.blackboard import BlackboardProjector
    from jiuwenswarm.factory.spark_rsi.contracts import (
        BASELINE_COMMIT,
        BASELINE_NODE_ID,
        DEFAULT_DEMO_CAPSULES,
        NodeVerdict,
        OutboxAckStatus,
        OutboxCommandType,
        RsiPhase,
    )
    from jiuwenswarm.factory.spark_rsi.outbox import OutboxBus

    home = cfg.factory_home
    base_snap_dir = home / 'binaries' / BASELINE_NODE_ID
    base_server_bin = base_snap_dir / 'llama-server'
    base_ppl_bin = base_snap_dir / 'llama-perplexity'
    ref_bundle_path = base_snap_dir / 'l3_reference_evidence.json'
    if not (base_server_bin.is_file() and base_ppl_bin.is_file() and ref_bundle_path.is_file()):
        raise RuntimeError(
            f'Golden baseline {BASELINE_NODE_ID} is not anchored in {home}. '
            'Run deploy/spark_rsi/anchor_baseline_9048bad8d.py first.'
        )
    ref_bundle = json.loads(ref_bundle_path.read_text(encoding='utf-8'))
    ref_ev = ref_bundle['reference_evidence']

    stop_fn, start_fn, pgids_fn = make_phase_a_model_callbacks(cfg)
    hw_gate = HardwareIsolationGate(
        cfg.dispatch_db,
        stop_models_fn=stop_fn,
        start_models_fn=start_fn,
        managed_model_pgids_fn=pgids_fn,
        health_urls=(
            f'http://127.0.0.1:{cfg.qwen3_port}/health',
            f'http://127.0.0.1:{cfg.lfm25_port}/health',
        ),
        poll_retries=3,
        poll_interval_s=3.0,
    )

    worktree_slots = ensure_clean_worktree_slots(
        cfg.llama_stock_repo,
        cfg.worktree_root,
        num_slots=4,
        baseline_commit=BASELINE_COMMIT,
    )

    state_path = home / 'campaign_state.json'
    if resume and state_path.is_file():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('campaign_id') != campaign_id:
            raise RuntimeError(
                f'--resume campaign_id mismatch: state has {state.get("campaign_id")!r}, got {campaign_id!r}'
            )
        recovery_info = hooks.recover_after_crash(
            home,
            dispatch_db_path=cfg.dispatch_db,
            worktree_dirs=worktree_slots,
            hw_gate=hw_gate,
        )
        state['resume_recoveries'] = int(state.get('resume_recoveries', 0)) + 1
        state['last_recovery'] = recovery_info
    else:
        if state_path.is_file() and not resume:
            prev_st = json.loads(state_path.read_text(encoding='utf-8'))
            if int(prev_st.get('completed_waves', 0)) > 0 and prev_st.get('campaign_id') == campaign_id:
                raise RuntimeError(
                    f'Campaign {campaign_id} already has {prev_st.get("completed_waves")} waves in {home}. '
                    'Pass --resume to continue idempotently without losing committed waves.'
                )
        state = {
            'campaign_id': campaign_id,
            'started_at': time.time(),
            'updated_at': time.time(),
            'target_waves': target_waves,
            'min_evaluated_slots': required_slots,
            'slots_per_wave': slots_per_wave,
            'completed_waves': 0,
            'completed_wave_ids': [],
            'evaluated_slots': 0,
            'phase_b_cycles': 0,
            'l1_survivors_total': 0,
            'l2_passed_total': 0,
            'l3_passed_total': 0,
            'resume_recoveries': 0,
            'status': 'RUNNING',
        }
        _atomic_write_json(state_path, state)

    # Ensure Phase A dual-model pool is online before Wave loop begins
    start_fn()
    llm = SerialPhaseALlmClient(
        qwen3_base_url=cfg.qwen3_base_url,
        lfm25_base_url=cfg.lfm25_base_url,
        qwen3_model=cfg.qwen3_model,
        lfm25_model=cfg.lfm25_model,
        lock_dir=cfg.lock_dir,
        timeout_s=300.0,
    )
    bus = OutboxBus(home)
    patches_dir = home / 'patches'
    receipts_dir = home / 'receipts'
    patches_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    # Prepare L3 suite bindings matching baseline reference evidence
    l3_suite = prepare_l3_gsm8k_368_suite(
        cfg.gsm8k_jsonl,
        Path(ref_bundle['corpus_path']),
        max_tokens=int(ref_bundle.get('max_tokens', 256)),
    )
    eval_model_sha = str(ref_bundle['eval_model_sha256'])

    t_deadline = time.monotonic() + float(max_wall_hours) * 3600.0
    hard_wave_cap = max(target_waves + 6, 16)
    recovery_single_cc_wave_seen = False

    try:
        while (
            int(state['completed_waves']) < target_waves
            or int(state['evaluated_slots']) < required_slots
        ):
            if int(state['completed_waves']) >= hard_wave_cap:
                break
            if time.monotonic() >= t_deadline:
                state['status'] = 'MAX_WALL_HOURS_REACHED'
                _atomic_write_json(state_path, state)
                break

            wave_num = int(state['completed_waves']) + 1
            wave_id = f'wave_{wave_num}'

            # Step 1: Wave checkpoint Outbox poll (PLAN_PATCH, STOP_LOSS_FALLBACK, HARD_STOP, etc.)
            ctrl_acks = hooks.poll_controller_outbox(home, dispatch_db_path=cfg.dispatch_db, hw_gate=hw_gate)
            hooks.poll_scheduler_outbox(home)
            hooks.poll_wave_outbox(home)

            bb_pre = BlackboardProjector(home).project()
            if bb_pre.block1_hw_phase.get('phase') == RsiPhase.STOPPED.value:
                state['status'] = 'HARD_STOPPED'
                _atomic_write_json(state_path, state)
                break

            # Step 2: Deterministic parent & capsule slot allocation
            slots = hooks.allocate_wave_slots(home, wave_id, num_slots=slots_per_wave)
            if len(slots) == 1:
                if recovery_single_cc_wave_seen:
                    # Restore dual-capsule rotation while preserving .cpp stop-loss flag on the narrowed capsule
                    bus.publish(
                        idem_key=f'auto-dual-cc-restore-{campaign_id}-{wave_id}',
                        issuer='PY_SCHEDULER',
                        cmd_type=OutboxCommandType.PLAN_PATCH,
                        payload={
                            'active_capsules': list(DEFAULT_DEMO_CAPSULES),
                            'reason': 'Restore dual-capsule rotation after dedicated stop-loss recovery wave',
                        },
                    )
                    hooks.poll_scheduler_outbox(home)
                    slots = hooks.allocate_wave_slots(home, wave_id, num_slots=slots_per_wave)
                    recovery_single_cc_wave_seen = False
                else:
                    recovery_single_cc_wave_seen = True
            else:
                recovery_single_cc_wave_seen = False

            with cfg.worker_log.open('a', encoding='utf-8') as wf:
                wf.write(
                    f'\n========== [{campaign_id}] START {wave_id} '
                    f'(slots={len(slots)}, completed_waves={state["completed_waves"]}) ==========\n'
                )
                wf.flush()

            surviving_binaries: list[tuple[Any, str]] = []

            # Steps 3 & 4: Phase A serial Actor edit -> L0 gate -> heterogeneous LFM2.5 review -> L1 SM121 build
            for slot in slots:
                cand_id = f'{campaign_id}_{wave_id}_s{slot.slot_index}'
                trace_path = home / 'sessions' / f'{cand_id}.trace.jsonl'
                slot_wt = worktree_slots[slot.slot_index]

                l0_res, accepted_diff = _synthesize_actor_patch_for_slot(
                    home=home,
                    llm=llm,
                    slot=slot,
                    wave_number=wave_num,
                    candidate_id=cand_id,
                    slot_worktree=slot_wt,
                    patches_dir=patches_dir,
                    trace_path=trace_path,
                )
                if l0_res is None or not l0_res.passed or not accepted_diff:
                    record_capsule_wave_dispatch(
                        home,
                        dispatch_id=f'disp-{cand_id}',
                        wave_id=wave_id,
                        wave_number=wave_num,
                        capsule_id=slot.capsule_id,
                        node_id=cand_id,
                        build_passed=False,
                    )
                    continue

                # Heterogeneous LFM2.5-24B code review ([E15b, E16a-b, F03])
                touches = hooks.effective_capsule_whitelist(
                    home,
                    slot.capsule_id,
                    fallback_cpp_only=slot.fallback_cpp_only,
                )
                t_rev = time.time()
                approved, review_note = llm.review_patch_lfm25(
                    accepted_diff,
                    capsule_id=slot.capsule_id,
                    allowed_touches=touches,
                )
                hooks.append_actor_trace_unbuffered(
                    trace_path,
                    {
                        'ts': round(time.time(), 6),
                        'started_at': round(t_rev, 6),
                        'wave_id': wave_id,
                        'wave_number': wave_num,
                        'slot_index': slot.slot_index,
                        'candidate_id': cand_id,
                        'role': 'reviewer',
                        'model': llm.lfm25_model,
                        'event': 'lfm25_heterogeneous_review',
                        'approved': approved,
                        'reason': review_note[:400],
                    },
                )
                if not approved:
                    hooks.on_l1_review_reject(
                        home,
                        wave_id=wave_id,
                        slot_index=slot.slot_index,
                        parent_id=slot.parent_id,
                        capsule_id=slot.capsule_id,
                        candidate_id=cand_id,
                        reason=review_note,
                        diff_sha256=l0_res.candidate.normalized_sha256,
                        diff_excerpt=accepted_diff,
                    )
                    record_capsule_wave_dispatch(
                        home,
                        dispatch_id=f'disp-{cand_id}',
                        wave_id=wave_id,
                        wave_number=wave_num,
                        capsule_id=slot.capsule_id,
                        node_id=cand_id,
                        build_passed=False,
                    )
                    continue

                # Apply full candidate diff onto pre-warmed build worktree (slot_0) & run incremental SM121 build (-j 6)
                build_wt = worktree_slots[0]
                subprocess.run(['git', '-C', str(build_wt), 'reset', '--quiet', '--hard', BASELINE_COMMIT], check=True)
                subprocess.run(['git', '-C', str(build_wt), 'clean', '-fdx', '--quiet'], check=True)
                subprocess.run(['git', '-C', str(build_wt), 'apply', '-'], input=accepted_diff, text=True, check=True)

                slot_build_dir = home / 'build_slots' / 'slot_0'
                build_cmd = ensure_cmake_sm121_configured(build_wt, slot_build_dir)
                built_cand = hooks.run_l1_sm121_build(
                    home,
                    wave_id=wave_id,
                    slot_index=slot.slot_index,
                    parent_id=slot.parent_id,
                    capsule_id=slot.capsule_id,
                    candidate_id=cand_id,
                    diff_sha256=l0_res.candidate.normalized_sha256,
                    worktree_dir=build_wt,
                    build_cmd=build_cmd,
                    output_binary_path=slot_build_dir / 'bin' / 'llama-server',
                    touched_paths=l0_res.candidate.touched_paths,
                    worker_log_path=cfg.worker_log,
                    timeout_s=600.0,
                    max_parallel_jobs=6,
                )
                # Always reset build worktree back to clean 9048bad8d after build/snapshot
                if built_cand is None:
                    subprocess.run(['git', '-C', str(build_wt), 'reset', '--quiet', '--hard', BASELINE_COMMIT], check=True)
                    subprocess.run(['git', '-C', str(slot_wt), 'reset', '--quiet', '--hard', BASELINE_COMMIT], check=True)
                    # Record diff excerpt on the pruned lineage node written by on_l1_build_fail
                    from jiuwenswarm.factory.spark_rsi.contracts import LineageNodeRecord, truncate_utf8_bytes

                    bus.record_lineage_node(
                        LineageNodeRecord(
                            node_id=cand_id,
                            parent_id=slot.parent_id,
                            wave_id=wave_id,
                            capsule_id=slot.capsule_id,
                            commit_or_tree=l0_res.candidate.normalized_sha256[:12] or BASELINE_COMMIT,
                            verdict=NodeVerdict.PRUNED.value,
                            scores={'speedup_ratio': 0.0},
                            flags={'l1_pruned': True, 'build_failed': True, 'l3_passed': False},
                            diff_sha256=l0_res.candidate.normalized_sha256,
                            diff_excerpt=truncate_utf8_bytes(accepted_diff, 2000),
                        )
                    )
                    record_capsule_wave_dispatch(
                        home,
                        dispatch_id=f'disp-{cand_id}',
                        wave_id=wave_id,
                        wave_number=wave_num,
                        capsule_id=slot.capsule_id,
                        node_id=cand_id,
                        build_passed=False,
                    )
                    continue

                cand_snap_dir = home / 'binaries' / cand_id
                snap_server, _snap_ppl, snap_sha = snapshot_built_binaries(slot_build_dir, cand_snap_dir)
                subprocess.run(['git', '-C', str(build_wt), 'reset', '--quiet', '--hard', BASELINE_COMMIT], check=True)
                subprocess.run(['git', '-C', str(slot_wt), 'reset', '--quiet', '--hard', BASELINE_COMMIT], check=True)
                (patches_dir / f'{cand_id}.patch').write_text(accepted_diff, encoding='utf-8')

                from dataclasses import replace as _dc_replace

                built_snap = _dc_replace(built_cand, binary_path=str(snap_server), binary_sha256=snap_sha)
                surviving_binaries.append((built_snap, accepted_diff))

            hooks.poll_wave_outbox(home)
            hooks.poll_scheduler_outbox(home)

            state['evaluated_slots'] = int(state['evaluated_slots']) + len(slots)
            state['l1_survivors_total'] = int(state['l1_survivors_total']) + len(surviving_binaries)

            # Step 5: Phase A -> Phase B hardware isolation gate (ONLY if >= 1 L1 binary survived; F06)
            phase_plan = hooks.on_phase_a_l1_complete(
                home,
                wave_id=wave_id,
                surviving_binaries=[b for b, _ in surviving_binaries],
                campaign_id=campaign_id,
            )
            if not phase_plan['enter_phase_b']:
                # F06: Zero L1 survivors -> skip Phase B model unload, run Wave Reflector directly in Phase A
                refl = hooks.run_wave_reflection(
                    home,
                    wave_id=wave_id,
                    llm_extract_fn=llm.extract_wave_tactics_lfm25,
                )
                if refl.status != OutboxAckStatus.APPLIED.value:
                    hooks.run_wave_reflection(home, wave_id=wave_id, llm_extract_fn=None)
                hooks.poll_wave_outbox(home)
            else:
                # Consume PHASE_SWITCH(to=PHASE_B) with campaign_id injected via hw_gate
                sw_acks = hooks.poll_controller_outbox(home, dispatch_db_path=cfg.dispatch_db, hw_gate=hw_gate)
                if not sw_acks or sw_acks[-1].status != OutboxAckStatus.APPLIED.value:
                    # F07: HW_GATE_BLOCKED -> abort safely without corrupting benchmark metrics
                    state['status'] = 'HW_GATE_BLOCKED'
                    _atomic_write_json(state_path, state)
                    raise RuntimeError(f'HW_GATE_BLOCKED entering Phase B on {wave_id}: {sw_acks}')

                job_id = f'rsi-phase-b-{campaign_id}-{wave_id}'

                # Step 6: Phase B same-session paired L2 fast bench -> immutable L3 lab_quality.py
                for built_bin, full_diff in surviving_binaries:
                    t_gpu0 = time.monotonic()
                    cand_dir = Path(built_bin.binary_path).parent
                    cand_server = Path(built_bin.binary_path)
                    cand_ppl = cand_dir / 'llama-perplexity'
                    if not cand_ppl.is_file():
                        cand_ppl = base_ppl_bin

                    parent_dir = home / 'binaries' / built_bin.parent_id
                    parent_server = parent_dir / 'llama-server'
                    if not parent_server.is_file():
                        parent_dir = base_snap_dir
                        parent_server = base_server_bin

                    parent_tok_s: float | None = None
                    cand_tok_s: float | None = None
                    cand_l2_metrics: dict[str, Any] | None = None
                    l2_rc = 0
                    l2_timeout = False
                    l2_err = ''
                    try:
                        from _campaign_lib import build_l3_quality_protocol, measure_l2_metrics
                        from jiuwenswarm.factory.release import digest_of

                        parent_m = measure_l2_metrics(
                            parent_server,
                            parent_dir,
                            cfg.eval_gguf,
                            port=18985,
                            worker_log=cfg.worker_log,
                            on_server_pgid=lambda pgid: hw_gate.update_persisted_pgid(job_id, pgid),
                        )
                        parent_tok_s = float(parent_m['tok_s'])
                        cand_l2_metrics = measure_l2_metrics(
                            cand_server,
                            cand_dir,
                            cfg.eval_gguf,
                            port=18985,
                            worker_log=cfg.worker_log,
                            on_server_pgid=lambda pgid: hw_gate.update_persisted_pgid(job_id, pgid),
                        )
                        cand_tok_s = float(cand_l2_metrics['tok_s'])
                    except TimeoutError as exc:
                        l2_timeout = True
                        l2_rc = 124
                        l2_err = str(exc)
                    except Exception as exc:
                        l2_rc = 1
                        l2_err = str(exc)

                    l2_eval = hooks.on_l2_bench_result(
                        home,
                        binary=built_bin,
                        parent_tok_s=parent_tok_s,
                        candidate_tok_s=cand_tok_s,
                        returncode=l2_rc,
                        timed_out=l2_timeout,
                        stderr_text=l2_err,
                        diff_excerpt=full_diff,
                        l2_metrics=cand_l2_metrics,
                    )
                    if not l2_eval.passed:
                        gpu_mins = (time.monotonic() - t_gpu0) / 60.0
                        record_capsule_wave_dispatch(
                            home,
                            dispatch_id=f'disp-{built_bin.candidate_id}',
                            wave_id=wave_id,
                            wave_number=wave_num,
                            capsule_id=built_bin.capsule_id,
                            node_id=built_bin.candidate_id,
                            build_passed=True,
                            parity_passed=None,
                            gpu_minutes=gpu_mins,
                        )
                        continue

                    state['l2_passed_total'] = int(state['l2_passed_total']) + 1

                    # Candidate beat >= 1.005x paired L2 gate! Hand off to immutable L3 Oracle (368 GSM8K + PPL)
                    try:
                        cand_ev = measure_l3_arm_368_gsm8k_and_ppl(
                            role='candidate',
                            candidate_id=built_bin.candidate_id,
                            server_bin=cand_server,
                            ppl_bin=cand_ppl,
                            lib_dir=cand_dir,
                            model_gguf=cfg.eval_gguf,
                            model_sha256=eval_model_sha,
                            suite=l3_suite,
                            port=18986,
                            worker_log=cfg.worker_log,
                            on_eval_pgid=lambda pgid: hw_gate.update_persisted_pgid(job_id, pgid),
                        )
                        protocol_spec = build_l3_quality_protocol(
                            ref_ppl_bin=base_ppl_bin,
                            ref_lib_dir=base_snap_dir,
                            cand_ppl_bin=cand_ppl,
                            cand_lib_dir=cand_dir,
                            ref_ev=ref_ev,
                            cand_ev=cand_ev,
                        )
                        proto_sha = digest_of(protocol_spec)
                        ref_ev_with_proto = {**ref_ev, 'protocol_sha256': proto_sha}
                        cand_ev_with_proto = {**cand_ev, 'protocol_sha256': proto_sha}
                        quality_plan = {
                            'reference': ref_ev['identity'],
                            'candidate': cand_ev['identity'],
                            'case_ids': [f'gsm8k:{i}' for i in l3_suite['indices_368']],
                            'corpus_token_count': int(l3_suite['corpus_tokens']),
                            'dataset_sha256': l3_suite['dataset_sha256'],
                            'scorer_sha256': l3_suite['scorer_sha256'],
                            'corpus_sha256': l3_suite['corpus_sha256'],
                            'protocol': protocol_spec,
                            'accuracy_margin_pp': 1.0,
                            'perplexity_max_ratio': 1.01,
                        }
                        sealed_l3 = lab_quality.build_quality_receipt(
                            quality_plan,
                            reference=ref_ev_with_proto,
                            candidate=cand_ev_with_proto,
                        )
                        verified_l3 = lab_quality.verify_quality_receipt(
                            sealed_l3,
                            candidate=cand_ev['identity'],
                        )
                        (receipts_dir / f'l3-{wave_id}-{built_bin.candidate_id}.json').write_text(
                            json.dumps(verified_l3, indent=2, sort_keys=True),
                            encoding='utf-8',
                        )
                        acc_b = verified_l3['result']['accuracy']
                        ppl_b = verified_l3['result']['perplexity']
                        passed_l3 = verified_l3['result']['verdict'] == 'pass'
                        verdict_str = NodeVerdict.L3_PASS.value if passed_l3 else NodeVerdict.L3_FAIL.value
                        hooks.on_l3_oracle_receipt(
                            home,
                            binary=built_bin,
                            verdict=verdict_str,
                            gsm8k_cases=int(acc_b['n_pairs']),
                            gsm8k_drop_pp=float(acc_b['loss_pp']),
                            ppl_ratio=float(ppl_b['ratio']),
                            candidate_tok_s=float(cand_tok_s or 0.0),
                            parent_tok_s=float(parent_tok_s or 1.0),
                            diff_excerpt=full_diff[:2000],
                            l3_receipt=verified_l3,
                            l2_metrics=cand_l2_metrics,
                        )
                        if passed_l3:
                            state['l3_passed_total'] = int(state['l3_passed_total']) + 1
                        gpu_mins = (time.monotonic() - t_gpu0) / 60.0
                        record_capsule_wave_dispatch(
                            home,
                            dispatch_id=f'disp-{built_bin.candidate_id}',
                            wave_id=wave_id,
                            wave_number=wave_num,
                            capsule_id=built_bin.capsule_id,
                            node_id=built_bin.candidate_id,
                            build_passed=True,
                            parity_passed=passed_l3,
                            control_tok_s=parent_tok_s if passed_l3 else None,
                            candidate_tok_s=cand_tok_s if passed_l3 else None,
                            gpu_minutes=gpu_mins,
                        )
                    except Exception as exc:
                        hooks.on_l3_oracle_receipt(
                            home,
                            binary=built_bin,
                            verdict=NodeVerdict.L3_FAIL.value,
                            gsm8k_cases=0,
                            gsm8k_drop_pp=100.0,
                            ppl_ratio=999.0,
                            candidate_tok_s=float(cand_tok_s or 0.0),
                            parent_tok_s=float(parent_tok_s or 1.0),
                            diff_excerpt=full_diff[:2000],
                            failure_reason=f'L3 execution error: {exc}',
                        )
                        gpu_mins = (time.monotonic() - t_gpu0) / 60.0
                        record_capsule_wave_dispatch(
                            home,
                            dispatch_id=f'disp-{built_bin.candidate_id}',
                            wave_id=wave_id,
                            wave_number=wave_num,
                            capsule_id=built_bin.capsule_id,
                            node_id=built_bin.candidate_id,
                            build_passed=True,
                            parity_passed=False,
                            gpu_minutes=gpu_mins,
                        )

                # Step 7: Restore Phase A dual-model pool & distill WaveAttributionCard -> tactics_ledger
                fin = hooks.finish_phase_b_and_reflect(
                    home,
                    wave_id=wave_id,
                    job_id=job_id,
                    hw_gate=hw_gate,
                    llm_extract_fn=llm.extract_wave_tactics_lfm25,
                )
                if fin['phase_switch_ack'] is None or fin['phase_switch_ack'].status != OutboxAckStatus.APPLIED.value:
                    state['status'] = 'PHASE_A_RESTORE_FAILED'
                    _atomic_write_json(state_path, state)
                    raise RuntimeError(f'F10: Failed to restore Phase A models after {wave_id}: {fin}')
                if fin['reflection'] is None or fin['reflection'].status != OutboxAckStatus.APPLIED.value:
                    hooks.run_wave_reflection(home, wave_id=wave_id, llm_extract_fn=None)
                hooks.poll_wave_outbox(home)
                state['phase_b_cycles'] = int(state['phase_b_cycles']) + 1

            state['completed_waves'] = wave_num
            if wave_id not in state['completed_wave_ids']:
                state['completed_wave_ids'].append(wave_id)
            state['updated_at'] = time.time()
            _atomic_write_json(state_path, state)

        if state['status'] == 'RUNNING':
            state['status'] = 'COMPLETED'
            state['finished_at'] = time.time()
            state['updated_at'] = time.time()
            _atomic_write_json(state_path, state)
    finally:
        if not leave_phase_a_running and state.get('status') == 'COMPLETED':
            hard_stop_and_reclaim(cfg.dispatch_db, worktree_dirs=worktree_slots, grace_s=1.0)
            stop_fn()

    return state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', default='', help='Path to spark_gx10_004d.env')
    parser.add_argument('--campaign-id', required=True, help='Unique production campaign identifier')
    parser.add_argument('--target-waves', type=int, default=10)
    parser.add_argument('--min-evaluated-slots', type=int, default=-1)
    parser.add_argument('--slots-per-wave', type=int, default=3)
    parser.add_argument('--max-wall-hours', type=float, default=10.0)
    parser.add_argument('--resume', action='store_true', default=False)
    parser.add_argument('--leave-phase-a-running', action='store_true', default=False)
    args = parser.parse_args(argv)

    min_slots = None if args.min_evaluated_slots < 0 else args.min_evaluated_slots
    summary = run_campaign(
        env_file=args.env or None,
        campaign_id=args.campaign_id,
        target_waves=args.target_waves,
        min_evaluated_slots=min_slots,
        slots_per_wave=args.slots_per_wave,
        max_wall_hours=args.max_wall_hours,
        resume=args.resume,
        leave_phase_a_running=args.leave_phase_a_running,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if summary.get('status') == 'COMPLETED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
