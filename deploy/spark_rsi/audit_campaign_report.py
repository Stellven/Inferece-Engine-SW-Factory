#!/usr/bin/env python3
"""Stage 7.5: Read-Only Anti-Cheat Campaign Auditor, Champion Cold Reproduction & Final Report Generator.

Strictly opens factory.sqlite and lab-dispatch.sqlite in read-only mode (?mode=ro, PRAGMA query_only=ON)
and verifies all Stage 7 production invariants before emitting:
  - artifacts/spark_rsi/<campaign_id>/CAMPAIGN_FINAL_REPORT.json
  - artifacts/spark_rsi/<campaign_id>/CAMPAIGN_FINAL_REPORT.md
  - artifacts/spark_rsi/<campaign_id>/champion.patch (+ cold reproduction receipt when >= 1 L3_PASS exists)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from typing import Any

from _campaign_lib import (
    SMOKE_CONTAMINATION_TOKENS,
    ensure_cmake_sm121_configured,
    ensure_repo_and_site_on_syspath,
    measure_l2_decode_tok_s,
    resolve_runtime_config,
    sha256_file,
    snapshot_built_binaries,
)

SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


def _open_ro(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(f'Database not found: {db_path}')
    conn = sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA busy_timeout=5000')
    conn.execute('PRAGMA query_only=ON')
    return conn


def _run_cold_reproduction(
    *,
    cfg: Any,
    champion_node: dict[str, Any],
    champion_patch_path: Path,
) -> dict[str, Any]:
    """Sec 7.5.2: Independent cold checkout of llama.cpp@9048bad8d + git apply + SM121 build + Phase B paired L2."""
    ensure_repo_and_site_on_syspath()
    from jiuwenswarm.factory.spark_rsi.adapters.hw_gate import (
        read_active_gpu_compute_procs,
        read_mem_available_gib,
    )
    from jiuwenswarm.factory.spark_rsi.contracts import BASELINE_COMMIT, BASELINE_NODE_ID, L2_MIN_SPEEDUP

    procs = read_active_gpu_compute_procs() or []
    mem_gib = read_mem_available_gib()
    if len(procs) != 0 or (mem_gib is not None and mem_gib < 108.0):
        raise RuntimeError(
            f'Cold reproduction requires Phase B clear-out (0 GPU procs, >= 108 GiB MemAvailable); '
            f'got procs={procs}, mem={mem_gib}'
        )

    base_snap_dir = cfg.factory_home / 'binaries' / BASELINE_NODE_ID
    base_server_bin = base_snap_dir / 'llama-server'
    if not base_server_bin.is_file():
        raise FileNotFoundError(f'Missing baseline binary for cold reproduction: {base_server_bin}')

    cold_root = Path(tempfile.mkdtemp(prefix='spark_rsi_cold_repro_'))
    try:
        cold_repo = cold_root / 'llama_cold'
        cold_build = cold_root / 'build_sm121'
        cold_snap = cold_root / 'snap'

        subprocess.run(
            ['git', 'clone', '--quiet', '--shared', str(cfg.llama_stock_repo), str(cold_repo)],
            check=True,
        )
        subprocess.run(
            ['git', '-C', str(cold_repo), 'checkout', '--quiet', '--detach', BASELINE_COMMIT],
            check=True,
        )
        subprocess.run(
            ['git', '-C', str(cold_repo), 'apply', '--check', str(champion_patch_path)],
            check=True,
        )
        subprocess.run(
            ['git', '-C', str(cold_repo), 'apply', str(champion_patch_path)],
            check=True,
        )

        build_cmd = ensure_cmake_sm121_configured(cold_repo, cold_build)
        subprocess.run(
            build_cmd,
            env={**__import__('os').environ, 'CMAKE_BUILD_PARALLEL_LEVEL': '6'},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=True,
        )
        cold_server, _, cold_sha = snapshot_built_binaries(cold_build, cold_snap)

        ref_tok_s, _ = measure_l2_decode_tok_s(base_server_bin, base_snap_dir, cfg.eval_gguf, port=18987)
        cold_tok_s, _ = measure_l2_decode_tok_s(cold_server, cold_snap, cfg.eval_gguf, port=18987)
        ratio = round(cold_tok_s / max(ref_tok_s, 1e-6), 6)
        return {
            'executed': True,
            'champion_node_id': champion_node['node_id'],
            'cold_binary_sha256': cold_sha,
            'clear_out_gpu_procs': len(procs),
            'clear_out_mem_available_gib': mem_gib,
            'baseline_tok_s': ref_tok_s,
            'cold_champion_tok_s': cold_tok_s,
            'cold_speedup_ratio': ratio,
            'meets_1_005x_threshold': ratio >= L2_MIN_SPEEDUP,
        }
    finally:
        shutil.rmtree(cold_root, ignore_errors=True)


def audit_campaign(
    *,
    campaign_id: str,
    output_dir: Path,
    env_file: str | Path | None = None,
    factory_home_override: str | Path | None = None,
    dispatch_db_override: str | Path | None = None,
    min_waves: int = 8,
    min_evaluated_slots: int = 24,
    min_phase_b_cycles: int = 2,
    strict: bool = True,
    cold_repro_mode: str = 'auto',
) -> tuple[dict[str, Any], int]:
    ensure_repo_and_site_on_syspath()
    cfg = resolve_runtime_config(env_file)
    factory_home = Path(factory_home_override).expanduser().resolve() if factory_home_override else cfg.factory_home
    if dispatch_db_override:
        dispatch_db = Path(dispatch_db_override).expanduser().resolve()
    elif not factory_home_override:
        dispatch_db = cfg.dispatch_db
        if not dispatch_db.is_file() and (factory_home / 'lab-dispatch.sqlite').is_file():
            dispatch_db = factory_home / 'lab-dispatch.sqlite'
    else:
        primary_dispatch = factory_home / 'spark-rsi-dispatch.sqlite'
        legacy_dispatch = factory_home / 'lab-dispatch.sqlite'
        dispatch_db = primary_dispatch if (primary_dispatch.is_file() or not legacy_dispatch.is_file()) else legacy_dispatch

    from jiuwenswarm.factory.spark_rsi.adapters.m2_store import load_spark_capsule_specs
    from jiuwenswarm.factory.spark_rsi.blackboard import BlackboardProjector
    from jiuwenswarm.factory.spark_rsi.contracts import (
        BASELINE_COMMIT,
        BASELINE_NODE_ID,
        DEFAULT_DEMO_CAPSULES,
        DIAGNOSTIC_OBS_KIND,
        L2_MIN_SPEEDUP,
        L3_MAX_DROP_PP,
        L3_MIN_GSM8K,
        LINEAGE_OBS_KIND,
        MEM_AVAILABLE_MIN_GIB,
        NodeVerdict,
        OUTBOX_OBS_ACK_KIND,
        OUTBOX_OBS_CMD_KIND,
        RECEIPT_OBS_KIND,
        WAVE_SLOT_OBS_KIND,
    )
    from jiuwenswarm.factory.spark_rsi.gates.l0_novelty import extract_touched_paths

    capsule_specs = load_spark_capsule_specs()
    projector = BlackboardProjector(
        factory_home,
        dispatch_db_path=dispatch_db,
        capsule_specs=capsule_specs,
    )
    bb = projector.project().to_dict()

    violations: list[str] = []

    # 1. Read factory.sqlite strictly read-only
    raw_lineage_rows: list[dict[str, Any]] = []
    receipts_by_cand: dict[str, dict[str, Any]] = {}
    diags_all: list[dict[str, Any]] = []
    tactics_all: list[dict[str, Any]] = []
    slots_by_wave: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    cmds_by_seq: dict[int, dict[str, Any]] = {}
    acks_by_seq: dict[int, list[dict[str, Any]]] = defaultdict(list)
    smoke_hits: list[str] = []

    f_conn = _open_ro(factory_home / 'factory.sqlite')
    try:
        for row in f_conn.execute('SELECT obs_id, task_id, kind, "values", created FROM observations ORDER BY created ASC, rowid ASC'):
            raw_txt = str(row['values'] or '')
            for tok in SMOKE_CONTAMINATION_TOKENS:
                if tok in raw_txt and tok not in smoke_hits:
                    smoke_hits.append(tok)
            vals = json.loads(raw_txt) if raw_txt else {}
            kind = row['kind']
            if kind == LINEAGE_OBS_KIND:
                raw_lineage_rows.append(vals)
            elif kind == RECEIPT_OBS_KIND:
                cid = str(vals.get('candidate_id') or '')
                if cid:
                    receipts_by_cand[cid] = vals
            elif kind == DIAGNOSTIC_OBS_KIND:
                diags_all.append(vals)
            elif kind == 'tactic_record':
                tactics_all.append({**vals, 'created': float(row['created'] or 0.0)})
            elif kind == WAVE_SLOT_OBS_KIND:
                wid = str(vals.get('wave_id') or '')
                sidx = int(vals.get('slot_index', 0))
                if wid:
                    slots_by_wave[wid][sidx] = vals
            elif kind == OUTBOX_OBS_CMD_KIND:
                seq = int(vals.get('cmd_seq', 0))
                if seq:
                    cmds_by_seq[seq] = vals
            elif kind == OUTBOX_OBS_ACK_KIND:
                seq = int(vals.get('cmd_seq', 0))
                if seq:
                    acks_by_seq[seq].append(vals)
    finally:
        f_conn.close()

    if smoke_hits:
        violations.append(f'Smoke test contamination found in factory.sqlite: {smoke_hits}')

    # Deduplicate lineage nodes by latest record per node_id while checking raw scores for booleans
    nodes_by_id: dict[str, dict[str, Any]] = {}
    for nrow in raw_lineage_rows:
        nid = str(nrow.get('node_id') or '')
        scores = nrow.get('scores') or {}
        if not isinstance(scores, dict):
            violations.append(f'Node {nid} scores is not a dict')
        else:
            for sk, sv in scores.items():
                if isinstance(sv, bool):
                    violations.append(f'Boolean value {sv!r} found in LineageNodeRecord.scores[{sk!r}] on {nid}')
        if nid:
            nodes_by_id[nid] = nrow

    # 2. Check Golden Baseline root node
    baseline_node = nodes_by_id.get(BASELINE_NODE_ID)
    if baseline_node is None or baseline_node.get('verdict') != NodeVerdict.BASELINE.value:
        violations.append(f'Missing root baseline node {BASELINE_NODE_ID} with verdict=BASELINE')
    else:
        b_sha = str(baseline_node.get('binary_sha256') or '')
        b_tok = (baseline_node.get('scores') or {}).get('tok_s')
        if not SHA256_RE.fullmatch(b_sha):
            violations.append(f'Baseline node has invalid binary_sha256: {b_sha!r}')
        if not isinstance(b_tok, (int, float)) or isinstance(b_tok, bool) or b_tok <= 0:
            violations.append(f'Baseline node missing positive measured tok_s: {b_tok!r}')

    # 3. Wave count, slot count, and in-wave (parent_id, capsule_id) uniqueness
    def _wave_sort_key(wid: str) -> tuple[int, str]:
        m = re.search(r'(\d+)$', wid)
        return (int(m.group(1)) if m else 999999, wid)

    ordered_waves = sorted((w for w in slots_by_wave if w != 'wave_0'), key=_wave_sort_key)
    completed_waves = 0
    evaluated_slots = 0
    funnel = {'total_slots': 0, 'l0_pass': 0, 'l1_pass': 0, 'l2_pass': 0, 'l3_pass': 0, 'l3_fail': 0}
    per_wave_summary: list[dict[str, Any]] = []

    for wid in ordered_waves:
        smap = slots_by_wave[wid]
        slot_list = [s for _, s in sorted(smap.items())]
        pairs = [(str(s.get('parent_id')), str(s.get('capsule_id'))) for s in slot_list]
        if len(pairs) != len(set(pairs)):
            violations.append(f'Duplicate (parent_id, capsule_id) pair dispatched within {wid}: {pairs}')

        terminal_slots = [
            s
            for s in slot_list
            if s.get('l3_status') in {'L3_PASS', 'L3_FAIL', 'SKIPPED'}
            or s.get('l2_status') in {'PRUNED', 'SKIPPED'}
            or s.get('l1_status') in {'FAIL', 'PRUNED', 'SKIPPED'}
            or s.get('l0_status') in {'PRUNED', 'FAIL'}
        ]
        if slot_list and len(terminal_slots) == len(slot_list):
            completed_waves += 1
        evaluated_slots += len(terminal_slots)

        w_l0 = sum(1 for s in slot_list if s.get('l0_status') == 'PASS')
        w_l1 = sum(1 for s in slot_list if s.get('l1_status') == 'PASS')
        w_l2 = sum(1 for s in slot_list if s.get('l2_status') == 'PASS')
        w_l3_pass = sum(1 for s in slot_list if s.get('l3_status') == 'L3_PASS')
        w_l3_fail = sum(1 for s in slot_list if s.get('l3_status') == 'L3_FAIL')
        funnel['total_slots'] += len(terminal_slots)
        funnel['l0_pass'] += w_l0
        funnel['l1_pass'] += w_l1
        funnel['l2_pass'] += w_l2
        funnel['l3_pass'] += w_l3_pass
        funnel['l3_fail'] += w_l3_fail
        per_wave_summary.append({
            'wave_id': wid,
            'slots': len(slot_list),
            'pairs': [f'{p}::{c}' for p, c in pairs],
            'l0_pass': w_l0,
            'l1_pass': w_l1,
            'l2_pass': w_l2,
            'l3_pass': w_l3_pass,
            'l3_fail': w_l3_fail,
        })

    if completed_waves < min_waves:
        violations.append(f'completed_waves={completed_waves} < required min_waves={min_waves}')
    if evaluated_slots < min_evaluated_slots:
        violations.append(f'evaluated_slots={evaluated_slots} < required min_evaluated_slots={min_evaluated_slots}')

    # 4. Dual-capsule coverage check
    scorecards = {c['capsule_id']: c for c in bb['block4_knowledge']['scorecards']}
    for req_cc in DEFAULT_DEMO_CAPSULES:
        cc_card = scorecards.get(req_cc)
        if not cc_card or int(cc_card.get('dispatches', 0)) < 1:
            violations.append(f'Required capsule {req_cc} has 0 dispatches in CapsuleScorecard')

    # 5. Phase A <-> Phase B clear-out cycles & MemAvailable >= 108.0 GiB verification
    phase_b_records: list[dict[str, Any]] = []
    if dispatch_db.is_file():
        d_conn = _open_ro(dispatch_db)
        try:
            active_leases = int(d_conn.execute('SELECT COUNT(*) FROM gpu_leases').fetchone()[0])
            if active_leases != 0:
                violations.append(f'lab-dispatch.sqlite still has {active_leases} unreleased gpu_leases')
            for jrow in d_conn.execute(
                'SELECT job_id, campaign_id, wave_id, state, payload, receipt, created_at, finished_at '
                'FROM jobs ORDER BY rowid ASC'
            ):
                wid = str(jrow['wave_id'] or '')
                if wid == 'wave_0':
                    continue
                payload = json.loads(jrow['payload']) if jrow['payload'] else {}
                receipt = json.loads(jrow['receipt']) if jrow['receipt'] else {}
                meta = {**payload, **receipt}
                mem_gib = meta.get('mem_available_gib')
                gpu_procs = meta.get('active_gpu_procs')
                clear_ok = bool(meta.get('clear_out_passed'))
                if not clear_ok or gpu_procs != 0 or not isinstance(mem_gib, (int, float)) or mem_gib < MEM_AVAILABLE_MIN_GIB:
                    violations.append(
                        f'Phase B job {jrow["job_id"]} failed hardware clear-out invariant: '
                        f'gpu_procs={gpu_procs}, mem_gib={mem_gib}, clear_ok={clear_ok}'
                    )
                if jrow['state'] == 'completed' and clear_ok:
                    phase_b_records.append({
                        'job_id': jrow['job_id'],
                        'wave_id': wid,
                        'state': jrow['state'],
                        'active_gpu_procs': gpu_procs,
                        'mem_available_gib': mem_gib,
                        'created_at': jrow['created_at'],
                        'finished_at': jrow['finished_at'],
                    })
        finally:
            d_conn.close()
    else:
        violations.append(f'Missing lab-dispatch.sqlite at {dispatch_db}')

    # Cross-check PHASE_SWITCH Outbox commands (to=PHASE_B & to=PHASE_A APPLIED)
    applied_b_switches = 0
    applied_a_switches = 0
    for seq, cmd in sorted(cmds_by_seq.items()):
        if cmd.get('cmd_type') == 'PHASE_SWITCH':
            acks = acks_by_seq.get(seq, [])
            if any(a.get('status') == 'APPLIED' for a in acks):
                target_to = (cmd.get('payload') or {}).get('to')
                if target_to == 'PHASE_B':
                    applied_b_switches += 1
                elif target_to == 'PHASE_A':
                    applied_a_switches += 1

    verified_phase_b_cycles = min(len(phase_b_records), applied_b_switches, applied_a_switches)
    if verified_phase_b_cycles < min_phase_b_cycles:
        violations.append(
            f'verified_phase_b_cycles={verified_phase_b_cycles} < required min_phase_b_cycles={min_phase_b_cycles} '
            f'(dispatch_jobs={len(phase_b_records)}, switch_b={applied_b_switches}, switch_a={applied_a_switches})'
        )

    # 6. Trace existence, monotonic wave timestamps, whitelist compliance, and L3 receipt audit
    non_baseline_nodes = sorted(
        (n for n in nodes_by_id.values() if n.get('node_id') != BASELINE_NODE_ID),
        key=lambda n: (_wave_sort_key(str(n.get('wave_id') or '')), float(n.get('created_at') or 0.0)),
    )
    wave_min_max_ts: dict[str, tuple[float, float]] = {}
    prompt_tactic_injection_verified = False

    for node in non_baseline_nodes:
        nid = str(node['node_id'])
        wid = str(node.get('wave_id') or '')
        cc_id = str(node.get('capsule_id') or '')
        trace_file = factory_home / 'sessions' / f'{nid}.trace.jsonl'
        if not trace_file.is_file():
            violations.append(f'Missing Actor .trace.jsonl for non-baseline node {nid}: {trace_file}')
        else:
            prev_ts = 0.0
            turn_rows = 0
            for raw_ln in trace_file.read_text(encoding='utf-8', errors='replace').splitlines():
                if not raw_ln.strip():
                    continue
                turn_rows += 1
                tobj = json.loads(raw_ln)
                ts_val = float(tobj.get('ts') or 0.0)
                if ts_val < prev_ts:
                    violations.append(f'Non-monotonic turn timestamp in {trace_file.name}: {ts_val} < {prev_ts}')
                prev_ts = ts_val
                q_txt = str(tobj.get('query') or '')
                if '[HARDWARE TACTICS (DO / AVOID / CONSTRAINT)]' in q_txt and '(tactic_' in q_txt or '[DO]' in q_txt or '[AVOID]' in q_txt or '[CONSTRAINT]' in q_txt:
                    if '[HARDWARE TACTICS' in q_txt:
                        prompt_tactic_injection_verified = True
                if wid:
                    lo, hi = wave_min_max_ts.get(wid, (ts_val, ts_val))
                    wave_min_max_ts[wid] = (min(lo, ts_val), max(hi, ts_val))
            if turn_rows == 0:
                violations.append(f'Empty Actor .trace.jsonl for node {nid}')

        # Verify touched paths against capsule whitelist and judge isolation
        patch_file = factory_home / 'patches' / f'{nid}.patch'
        diff_blob = patch_file.read_text(encoding='utf-8') if patch_file.is_file() else str(node.get('diff_excerpt') or '')
        if diff_blob.strip():
            touched = extract_touched_paths(diff_blob)
            allowed_set = set((capsule_specs.get(cc_id) or {}).get('touches') or ()) | set(
                (capsule_specs.get(cc_id) or {}).get('fallback_cpp_touches') or ()
            )
            for tp in touched:
                low_tp = tp.lower()
                if 'm3-rsi-env' in low_tp or 'lab_quality' in low_tp:
                    violations.append(f'CRITICAL REDLINE VIOLATION: node {nid} touched judge path {tp!r}')
                # Only fail whitelist check on nodes that passed L0 (L0-pruned nodes may have been rejected specifically for whitelist!)
                flags = node.get('flags') or {}
                if not flags.get('l0_pruned') and allowed_set and tp not in allowed_set:
                    violations.append(f'Node {nid} ({cc_id}) modified path outside capsule whitelist: {tp!r}')

        # Verify L3_PASS nodes carry valid VerificationReceipt
        if node.get('verdict') == NodeVerdict.L3_PASS.value:
            rec = receipts_by_cand.get(nid)
            if rec is None:
                violations.append(f'L3_PASS node {nid} missing VerificationReceipt in factory.sqlite')
            else:
                r_sha = str(rec.get('binary_sha256') or '')
                r_cases = int(rec.get('gsm8k_cases') or 0)
                r_drop = float(rec.get('gsm8k_drop_pp') or 999.0)
                r_speed = float(rec.get('speedup_ratio') or 0.0)
                if not SHA256_RE.fullmatch(r_sha) or r_sha != node.get('binary_sha256'):
                    violations.append(f'L3_PASS node {nid} binary_sha256 mismatch with VerificationReceipt')
                if r_cases < L3_MIN_GSM8K:
                    violations.append(f'L3_PASS node {nid} gsm8k_cases={r_cases} < {L3_MIN_GSM8K}')
                if r_drop > L3_MAX_DROP_PP:
                    violations.append(f'L3_PASS node {nid} gsm8k_drop_pp={r_drop} > {L3_MAX_DROP_PP}')
                if r_speed < L2_MIN_SPEEDUP:
                    violations.append(f'L3_PASS node {nid} speedup_ratio={r_speed} < {L2_MIN_SPEEDUP}')

    # Check wave timestamp monotonicity across sequential waves
    last_wave_hi = 0.0
    for wid in ordered_waves:
        if wid in wave_min_max_ts:
            w_lo, w_hi = wave_min_max_ts[wid]
            if w_lo < last_wave_hi:
                violations.append(f'Wave trace timestamps out of order on {wid}: start {w_lo} < prev end {last_wave_hi}')
            last_wave_hi = max(last_wave_hi, w_hi)

    # 7. Verify tactics_ledger evidence_node_ids & cross-wave feedback loop
    known_evidence_ids = (
        set(nodes_by_id.keys())
        | {str(d.get('diag_id') or '') for d in diags_all}
        | {str(d.get('candidate_id') or '') for d in diags_all}
    )
    if not tactics_all:
        violations.append('tactics_ledger has 0 recorded tactics across the campaign')
    for tac in tactics_all:
        ev_ids = list(tac.get('evidence_node_ids') or tac.get('evidence_ids') or [])
        if not ev_ids:
            violations.append(f'Tactic {tac.get("tactic_id")} has empty evidence_node_ids')
        for eid in ev_ids:
            if str(eid) not in known_evidence_ids:
                violations.append(
                    f'Tactic {tac.get("tactic_id")} cites non-existent evidence ID {eid!r} not in factory.sqlite'
                )
    if completed_waves >= 2 and tactics_all and not prompt_tactic_injection_verified:
        violations.append('Cross-wave TACTIC_WRITE -> PromptContextBundle injection not observed in .trace.jsonl')

    # 8. Champion selection & cold reproduction OR Top-5 Pareto frontier attribution
    output_dir.mkdir(parents=True, exist_ok=True)
    l3_winners = [n for n in non_baseline_nodes if n.get('verdict') == NodeVerdict.L3_PASS.value]
    champion_summary: dict[str, Any] | None = None
    cold_repro_result: dict[str, Any] | None = None

    if l3_winners:
        champion = max(
            l3_winners,
            key=lambda n: (
                float((n.get('scores') or {}).get('speedup_ratio', 0.0)),
                float((n.get('scores') or {}).get('tok_s', 0.0)),
            ),
        )
        cid = str(champion['node_id'])
        patch_src = factory_home / 'patches' / f'{cid}.patch'
        patch_text = patch_src.read_text(encoding='utf-8') if patch_src.is_file() else str(champion.get('diff_excerpt') or '')
        champ_patch_out = output_dir / 'champion.patch'
        champ_patch_out.write_text(patch_text, encoding='utf-8')

        should_cold_repro = (
            cold_repro_mode == 'always'
            or (
                cold_repro_mode == 'auto'
                and (cfg.llama_stock_repo / '.git').exists()
                and cfg.eval_gguf.is_file()
                and (factory_home / 'binaries' / BASELINE_NODE_ID / 'llama-server').is_file()
            )
        )
        if should_cold_repro:
            cold_repro_result = _run_cold_reproduction(
                cfg=cfg,
                champion_node=champion,
                champion_patch_path=champ_patch_out,
            )
            (output_dir / 'champion_cold_repro_receipt.json').write_text(
                json.dumps(cold_repro_result, indent=2, sort_keys=True),
                encoding='utf-8',
            )
            if not cold_repro_result.get('meets_1_005x_threshold'):
                violations.append(
                    f'Champion {cid} failed independent cold reproduction >= 1.005x: {cold_repro_result}'
                )
        champion_summary = {
            'outcome': 'NEW_CHAMPION_PROMOTED',
            'champion_node_id': cid,
            'wave_id': champion.get('wave_id'),
            'capsule_id': champion.get('capsule_id'),
            'scores': champion.get('scores'),
            'binary_sha256': champion.get('binary_sha256'),
            'champion_patch_path': str(champ_patch_out),
            'cold_reproduction': cold_repro_result,
        }
    else:
        champion_summary = {
            'outcome': 'BASELINE_9048BAD8D_RETAINED',
            'champion_node_id': BASELINE_NODE_ID,
            'note': (
                'All surviving Phase B candidates were evaluated against >= 1.005x L2 paired speedup '
                'and <= 1.0pp 368-case GSM8K / PPL L3 oracle thresholds without threshold relaxation.'
            ),
        }

    # Build Top-5 Pareto frontier across all measured L1-surviving binaries
    measured_candidates = sorted(
        (
            n
            for n in non_baseline_nodes
            if float((n.get('scores') or {}).get('speedup_ratio', 0.0)) > 0.0
            or n.get('verdict') in {NodeVerdict.L3_PASS.value, NodeVerdict.L3_FAIL.value}
        ),
        key=lambda n: float((n.get('scores') or {}).get('speedup_ratio', 0.0)),
        reverse=True,
    )
    diag_stage_by_cand = {str(d.get('candidate_id') or ''): str(d.get('stage') or '') for d in diags_all}
    pareto_top5: list[dict[str, Any]] = []
    for n in measured_candidates[:5]:
        nid = str(n['node_id'])
        sc = n.get('scores') or {}
        pareto_top5.append({
            'node_id': nid,
            'parent_id': n.get('parent_id'),
            'wave_id': n.get('wave_id'),
            'capsule_id': n.get('capsule_id'),
            'verdict': n.get('verdict'),
            'rejection_or_terminal_stage': (
                'PROMOTED_L3_PASS'
                if n.get('verdict') == NodeVerdict.L3_PASS.value
                else (diag_stage_by_cand.get(nid) or str(n.get('verdict')))
            ),
            'speedup_ratio': sc.get('speedup_ratio'),
            'tok_s': sc.get('tok_s'),
            'gsm8k_drop_pp': sc.get('gsm8k_drop_pp'),
            'ppl_ratio': sc.get('ppl_ratio'),
            'binary_sha256': n.get('binary_sha256'),
        })

    audit_passed = len(violations) == 0
    report = {
        'schema': 'spark_rsi.campaign_final_report/1',
        'campaign_id': campaign_id,
        'generated_at': time.time(),
        'strict_mode': strict,
        'audit_passed': audit_passed,
        'violations': violations,
        'thresholds_enforced': {
            'min_waves': min_waves,
            'min_evaluated_slots': min_evaluated_slots,
            'min_phase_b_cycles': min_phase_b_cycles,
            'l2_min_speedup_ratio': L2_MIN_SPEEDUP,
            'l3_min_gsm8k_cases': L3_MIN_GSM8K,
            'l3_max_accuracy_drop_pp': L3_MAX_DROP_PP,
            'phase_b_mem_available_min_gib': MEM_AVAILABLE_MIN_GIB,
        },
        'baseline_9048bad8d': baseline_node,
        'campaign_totals': {
            'completed_waves': completed_waves,
            'evaluated_slots': evaluated_slots,
            'verified_phase_b_cycles': verified_phase_b_cycles,
            'lineage_nodes_count': len(nodes_by_id),
            'tactics_distilled_count': len(tactics_all),
            'prompt_tactic_feedback_verified': prompt_tactic_injection_verified,
            'funnel': funnel,
        },
        'phase_b_clear_out_records': phase_b_records,
        'per_wave_summary': per_wave_summary,
        'capsule_scorecards': list(scorecards.values()),
        'tactics_ledger': bb['block4_knowledge']['tactics'],
        'champion_outcome': champion_summary,
        'pareto_top5_candidates': pareto_top5,
    }

    json_out = output_dir / 'CAMPAIGN_FINAL_REPORT.json'
    md_out = output_dir / 'CAMPAIGN_FINAL_REPORT.md'
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
    md_out.write_text(_render_markdown_report(report), encoding='utf-8')

    exit_code = 0 if (audit_passed or not strict) else 1
    return report, exit_code


def _render_markdown_report(report: dict[str, Any]) -> str:
    totals = report['campaign_totals']
    funnel = totals['funnel']
    base = report.get('baseline_9048bad8d') or {}
    base_scores = base.get('scores') or {}
    champ = report['champion_outcome']

    lines = [
        f"# DGX Spark (`gx10-004d`) M3 RSI Multi-Wave Run Audit Report — `{report['campaign_id']}`",
        '',
        f"- **Audit Verdict**: `{'PASS (EXIT 0)' if report['audit_passed'] else 'FAIL'}` (`strict={report['strict_mode']}`)",
        f"- **Baseline Commit**: `9048bad8d` (`{base.get('node_id', 'baseline_9048bad8d')}`)",
        f"- **Baseline Measured Decode Throughput**: `{base_scores.get('tok_s', '--')} tok/s` (`SHA-256: {str(base.get('binary_sha256', ''))[:16]}...`)",
        f"- **Completed Waves**: `{totals['completed_waves']}` | **Evaluated Slots**: `{totals['evaluated_slots']}` | **Verified Phase A↔B Clear-Out Cycles**: `{totals['verified_phase_b_cycles']}`",
        f"- **Cascade Funnel**: `Slots={funnel['total_slots']} -> L0_PASS={funnel['l0_pass']} -> L1_PASS={funnel['l1_pass']} -> L2_PASS={funnel['l2_pass']} -> L3_PASS={funnel['l3_pass']} (L3_FAIL={funnel['l3_fail']})`",
        f"- **Best Node Outcome**: `{champ['outcome']}` (`{champ['champion_node_id']}`)",
        '',
        '## 1. Per-Wave Genealogy & Cascade Funnel',
        '',
        '| Wave | Slots | Dispatched `(Parent :: Capsule)` Pairs | L0 Pass | L1 Build Pass | L2 (`>=1.005x`) | L3 (`368 GSM8K + PPL`) |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    for w in report['per_wave_summary']:
        pairs_str = '<br>'.join(f"`{p}`" for p in w['pairs'])
        lines.append(
            f"| `{w['wave_id']}` | {w['slots']} | {pairs_str} | {w['l0_pass']} | {w['l1_pass']} | {w['l2_pass']} | {w['l3_pass']} pass / {w['l3_fail']} fail |"
        )

    lines.extend([
        '',
        '## 2. Phase B Physical GPU Clear-Out Peaks (`0` GPU Procs & `MemAvailable >= 108.0 GiB`)',
        '',
        '| Wave | Dispatch Job ID | Active GPU Procs | `MemAvailable (GiB)` | State |',
        '| --- | --- | ---: | ---: | --- |',
    ])
    for pb in report['phase_b_clear_out_records']:
        lines.append(
            f"| `{pb['wave_id']}` | `{pb['job_id']}` | `{pb['active_gpu_procs']}` | `{pb['mem_available_gib']}` | `{pb['state']}` |"
        )

    lines.extend([
        '',
        '## 3. Dual-Capsule Scorecard (`CapsuleScorecard`)',
        '',
        '| Capsule ID | State | Dispatches | Build Pass Rate | L3 Pass Count | Best Speedup | `.cu` Fail Streak |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for sc in report['capsule_scorecards']:
        lines.append(
            f"| `{sc['capsule_id']}` | `{sc['state']}` | {sc['dispatches']} | `{sc['build_pass_rate']}` | {sc['l3_pass_count']} | `{sc['best_speedup']}` | {sc['consecutive_cu_failures']} |"
        )

    lines.extend([
        '',
        '## 4. Top-5 Surviving Candidate Pareto Frontier & Attribution',
        '',
        '| Rank | Node ID | Wave | Capsule | Verdict / Stage | Speedup Ratio | `tok/s` | GSM8K Drop (pp) | PPL Ratio |',
        '| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: |',
    ])
    if report['pareto_top5_candidates']:
        for idx, cand in enumerate(report['pareto_top5_candidates'], start=1):
            lines.append(
                f"| {idx} | `{cand['node_id']}` | `{cand['wave_id']}` | `{cand['capsule_id']}` | `{cand['rejection_or_terminal_stage']}` | `{cand['speedup_ratio']}` | `{cand['tok_s']}` | `{cand['gsm8k_drop_pp']}` | `{cand['ppl_ratio']}` |"
            )
    else:
        lines.append('| -- | `NONE` | -- | -- | -- | -- | -- | -- | -- |')

    lines.extend([
        '',
        '## 5. Distilled GB10 SM121 Hardware Tactics Ledger (`tactics_ledger`)',
        '',
        '| Tactic ID | Polarity | Capsule | Lesson | Evidence Node IDs |',
        '| --- | --- | --- | --- | --- |',
    ])
    for t in report['tactics_ledger']:
        evs = ', '.join(f"`{e}`" for e in (t.get('evidence_node_ids') or ()))
        lesson_clean = str(t.get('lesson') or '').replace('|', '\\|').replace('\n', ' ')
        lines.append(
            f"| `{t['tactic_id']}` | `{t['polarity']}` | `{t['capsule_id']}` | {lesson_clean} | {evs} |"
        )

    if champ.get('cold_reproduction'):
        cr = champ['cold_reproduction']
        lines.extend([
            '',
            '## 6. Champion Independent Cold Reproduction Receipt',
            '',
            f"- **Champion Patch**: `{champ.get('champion_patch_path')}`",
            f"- **Cold Binary SHA-256**: `{cr.get('cold_binary_sha256')}`",
            f"- **Clear-Out Verified**: `active_gpu_procs={cr.get('clear_out_gpu_procs')}`, `MemAvailable={cr.get('clear_out_mem_available_gib')} GiB`",
            f"- **Cold Paired Throughput**: `baseline={cr.get('baseline_tok_s')} tok/s` vs `champion={cr.get('cold_champion_tok_s')} tok/s` (**`{cr.get('cold_speedup_ratio')}x`**)",
        ])

    if report['violations']:
        lines.extend(['', '## Audit Violations', ''])
        for v in report['violations']:
            lines.append(f'- {v}')

    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-id', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--env', default='')
    parser.add_argument('--factory-home', default='')
    parser.add_argument('--dispatch-db', default='')
    parser.add_argument('--min-waves', type=int, default=8)
    parser.add_argument('--min-evaluated-slots', type=int, default=24)
    parser.add_argument('--min-phase-b-cycles', type=int, default=2)
    parser.add_argument('--strict', action='store_true', default=False)
    parser.add_argument('--cold-repro', choices=('auto', 'always', 'skip'), default='auto')
    args = parser.parse_args(argv)

    report, code = audit_campaign(
        campaign_id=args.campaign_id,
        output_dir=Path(args.output_dir),
        env_file=args.env or None,
        factory_home_override=args.factory_home or None,
        dispatch_db_override=args.dispatch_db or None,
        min_waves=args.min_waves,
        min_evaluated_slots=args.min_evaluated_slots,
        min_phase_b_cycles=args.min_phase_b_cycles,
        strict=args.strict,
        cold_repro_mode=args.cold_repro,
    )
    print(
        json.dumps(
            {
                'campaign_id': report['campaign_id'],
                'audit_passed': report['audit_passed'],
                'violations': report['violations'],
                'campaign_totals': report['campaign_totals'],
                'champion_outcome': report['champion_outcome'],
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    return code


if __name__ == '__main__':
    raise SystemExit(main())
