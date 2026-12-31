"""Deterministic Winning-Lineage Waterfall & Capsule Gain Attribution (M3_MERGE_BACK_PLAN Sec 3.2).

Enforces strict additive and multiplicative conservation along any root-to-target lineage path
P_0 (baseline_9048bad8d) -> P_1 -> ... -> P_m = P*:
  - Additive:       sum_{j=1..m} (F(P_j) - F(P_{j-1})) == F(P*) - F(P_0)
  - Multiplicative: prod_{j=1..m} (F(P_j) / F(P_{j-1})) == F(P*) / F(P_0)
Preserves negative exploratory steps (Delta F_j < 0) honestly without clamping or truncation.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping, Sequence

from .contracts import (
    BASELINE_NODE_ID,
    DEFAULT_DEMO_CAPSULES,
    FailureDiagnosticRecord,
    LineageNodeRecord,
    NodeVerdict,
    VerificationReceipt,
)
from .selector import node_fitness


def _resolve_node_tok_s(node: LineageNodeRecord, baseline_tok_s: float | None) -> float | None:
    tok = node.scores.get('tok_s')
    if isinstance(tok, (int, float)) and not isinstance(tok, bool) and math.isfinite(float(tok)) and float(tok) > 0:
        return float(tok)
    ratio = node.scores.get('speedup_ratio')
    if (
        baseline_tok_s is not None
        and baseline_tok_s > 0
        and isinstance(ratio, (int, float))
        and not isinstance(ratio, bool)
        and math.isfinite(float(ratio))
        and float(ratio) > 0
    ):
        return float(ratio) * baseline_tok_s
    return None


def compute_gain_breakdown(
    nodes: Sequence[LineageNodeRecord | Mapping[str, Any]],
    receipts: Sequence[VerificationReceipt | Mapping[str, Any]] = (),
    diagnostics: Sequence[FailureDiagnosticRecord | Mapping[str, Any]] = (),
    tactics: Sequence[Mapping[str, Any]] = (),
    slots: Sequence[Mapping[str, Any]] = (),
    *,
    target_node_id: str | None = None,
    baseline_id: str = BASELINE_NODE_ID,
) -> dict[str, Any]:
    """Compute root-to-target waterfall steps and per-capsule attribution & efficiency rollup."""
    parsed_nodes: list[LineageNodeRecord] = [
        n if isinstance(n, LineageNodeRecord) else LineageNodeRecord.from_dict(dict(n))
        for n in nodes
    ]
    parsed_receipts: list[VerificationReceipt] = [
        r if isinstance(r, VerificationReceipt) else VerificationReceipt.from_dict(dict(r))
        for r in receipts
    ]
    parsed_diags: list[FailureDiagnosticRecord] = [
        d if isinstance(d, FailureDiagnosticRecord) else FailureDiagnosticRecord.from_dict(dict(d))
        for d in diagnostics
    ]

    nodes_by_id: dict[str, LineageNodeRecord] = {}
    for n in sorted(parsed_nodes, key=lambda x: x.created_at):
        nodes_by_id[n.node_id] = n

    receipt_by_cand: dict[str, VerificationReceipt] = {}
    for r in sorted(parsed_receipts, key=lambda x: x.created_at):
        receipt_by_cand[r.candidate_id] = r

    baseline_node = nodes_by_id.get(baseline_id)
    if baseline_node is None:
        baseline_node = next(
            (n for n in nodes_by_id.values() if n.verdict == NodeVerdict.BASELINE.value),
            None,
        )

    baseline_tok_s = _resolve_node_tok_s(baseline_node, None) if baseline_node is not None else None

    target_node: LineageNodeRecord | None = None
    if target_node_id and target_node_id in nodes_by_id:
        target_node = nodes_by_id[target_node_id]
    else:
        survivors = [
            n
            for n in nodes_by_id.values()
            if n.verdict in {NodeVerdict.BASELINE.value, NodeVerdict.L3_PASS.value}
        ]
        if survivors:
            target_node = max(
                survivors,
                key=lambda n: (node_fitness(n, baseline_tok_s=baseline_tok_s), -n.created_at),
            )

    # Reconstruct unique ancestor chain P_0 -> P_1 -> ... -> P_m = target_node
    chain_rev: list[LineageNodeRecord] = []
    if target_node is not None:
        cur: LineageNodeRecord | None = target_node
        seen_ids: set[str] = set()
        while cur is not None and cur.node_id not in seen_ids:
            seen_ids.add(cur.node_id)
            chain_rev.append(cur)
            if baseline_node is not None and cur.node_id == baseline_node.node_id:
                break
            if not cur.parent_id:
                break
            parent_obj = nodes_by_id.get(cur.parent_id)
            if parent_obj is None and baseline_node is not None and cur.parent_id == baseline_id:
                parent_obj = baseline_node
            cur = parent_obj
        if baseline_node is not None and chain_rev and chain_rev[-1].node_id != baseline_node.node_id:
            chain_rev.append(baseline_node)
    chain = list(reversed(chain_rev))

    p0 = chain[0] if chain else baseline_node
    pm = chain[-1] if chain else target_node
    f0 = _resolve_node_tok_s(p0, baseline_tok_s) if p0 is not None else None
    fm = _resolve_node_tok_s(pm, f0) if pm is not None else None

    total_delta = (fm - f0) if (f0 is not None and fm is not None) else 0.0
    total_ratio = (fm / f0) if (f0 is not None and f0 > 0 and fm is not None) else 1.0
    total_gain_pct = ((fm - f0) / f0 * 100.0) if (f0 is not None and f0 > 0 and fm is not None) else 0.0

    steps: list[dict[str, Any]] = []
    sum_delta = 0.0
    prod_ratio = 1.0
    capsule_win_delta: dict[str, float] = defaultdict(float)
    capsule_win_hops: dict[str, int] = defaultdict(int)

    for hop_idx in range(1, len(chain)):
        prev_node = chain[hop_idx - 1]
        curr_node = chain[hop_idx]
        f_prev = _resolve_node_tok_s(prev_node, f0)
        f_curr = _resolve_node_tok_s(curr_node, f0)
        if f_prev is None or f_curr is None:
            continue

        delta_f = f_curr - f_prev
        ratio_j = f_curr / f_prev if f_prev > 0 else 1.0
        base_pct_j = (delta_f / f0 * 100.0) if (f0 is not None and f0 > 0) else 0.0
        share_j: float | None
        if total_delta > 0:
            share_j = (delta_f / total_delta) * 100.0
        elif total_delta == 0:
            share_j = 0.0
        else:
            share_j = None

        sum_delta += delta_f
        prod_ratio *= ratio_j
        capsule_win_delta[curr_node.capsule_id] += delta_f
        capsule_win_hops[curr_node.capsule_id] += 1

        rec = receipt_by_cand.get(curr_node.node_id)
        prev_rec = receipt_by_cand.get(prev_node.node_id)

        curr_tpot = curr_node.scores.get('tpot_ms', rec.tpot_ms if rec else None)
        prev_tpot = prev_node.scores.get('tpot_ms', prev_rec.tpot_ms if prev_rec else None)
        delta_tpot = (
            float(curr_tpot) - float(prev_tpot)
            if isinstance(curr_tpot, (int, float)) and isinstance(prev_tpot, (int, float))
            else None
        )

        curr_ttft = curr_node.scores.get('ttft_ms', rec.ttft_ms if rec else None)
        prev_ttft = prev_node.scores.get('ttft_ms', prev_rec.ttft_ms if prev_rec else None)
        delta_ttft = (
            float(curr_ttft) - float(prev_ttft)
            if isinstance(curr_ttft, (int, float)) and isinstance(prev_ttft, (int, float))
            else None
        )

        gsm8k_acc = curr_node.scores.get('gsm8k_accuracy', rec.gsm8k_accuracy if rec else None)
        gsm8k_drop = curr_node.scores.get('gsm8k_drop_pp', rec.gsm8k_drop_pp if rec else None)
        ppl_val = curr_node.scores.get('ppl', rec.ppl if rec else None)
        ppl_ratio_val = curr_node.scores.get('ppl_ratio', rec.ppl_ratio if rec else None)
        rec_sha = rec.receipt_sha256 if (rec and rec.receipt_sha256) else ''

        steps.append(
            {
                'step_index': hop_idx,
                'parent_id': prev_node.node_id,
                'node_id': curr_node.node_id,
                'wave_id': curr_node.wave_id,
                'capsule_id': curr_node.capsule_id,
                'verdict': curr_node.verdict,
                'parent_tok_s': f_prev,
                'child_tok_s': f_curr,
                'start_tok_s': f_prev,
                'end_tok_s': f_curr,
                'delta_tok_s': delta_f,
                'step_ratio': ratio_j,
                'baseline_gain_pct': base_pct_j,
                'share_pct': share_j,
                'is_regression_step': delta_f < 0,
                'delta_tpot_ms': delta_tpot,
                'delta_ttft_ms': delta_ttft,
                'gsm8k_accuracy': gsm8k_acc,
                'gsm8k_drop_pp': gsm8k_drop,
                'ppl': ppl_val,
                'ppl_ratio': ppl_ratio_val,
                'diff_sha256': curr_node.diff_sha256,
                'binary_sha256': curr_node.binary_sha256,
                'receipt_sha256': rec_sha,
            }
        )

    if not steps:
        expected_delta = 0.0
        expected_ratio = 1.0
    else:
        expected_delta = total_delta
        expected_ratio = total_ratio

    conservation_ok = (
        math.isclose(sum_delta, expected_delta, rel_tol=1e-9, abs_tol=1e-9)
        and math.isclose(prod_ratio, expected_ratio, rel_tol=1e-9, abs_tol=1e-9)
    )

    # Full-campaign per-capsule exploration efficiency & winning-path attribution rollup
    known_capsules: list[str] = list(DEFAULT_DEMO_CAPSULES)
    for n in nodes_by_id.values():
        if n.capsule_id and n.capsule_id != 'baseline' and n.capsule_id not in known_capsules:
            known_capsules.append(n.capsule_id)
    for d in parsed_diags:
        if d.capsule_id and d.capsule_id != 'baseline' and d.capsule_id not in known_capsules:
            known_capsules.append(d.capsule_id)
    for s in slots:
        cid = str(s.get('capsule_id') or '')
        if cid and cid != 'baseline' and cid not in known_capsules:
            known_capsules.append(cid)

    # Map latest slot statuses per (wave_id, slot_index / candidate_id)
    slot_by_cand: dict[str, Mapping[str, Any]] = {}
    for s in slots:
        cand_key = str(s.get('candidate_id') or '')
        if cand_key:
            slot_by_cand[cand_key] = s

    capsule_rollup: list[dict[str, Any]] = []
    for cid in known_capsules:
        c_nodes = [n for n in nodes_by_id.values() if n.capsule_id == cid]
        c_diags = [d for d in parsed_diags if d.capsule_id == cid]
        c_slots = [s for s in slot_by_cand.values() if str(s.get('capsule_id') or '') == cid]

        cand_ids = (
            {n.node_id for n in c_nodes}
            | {d.candidate_id for d in c_diags if d.candidate_id}
            | {str(s.get('candidate_id')) for s in c_slots if s.get('candidate_id')}
        )
        dispatched = max(len(cand_ids), len(c_slots))

        l1_fail_ids = {
            d.candidate_id for d in c_diags if d.stage in {'L0_WHITELIST', 'L0_DEDUP', 'L0_JUDGE_ISOLATION', 'L1_REVIEW_REJECT', 'L1_BUILD_FAIL'}
        } | {
            n.node_id for n in c_nodes if n.flags.get('l0_pruned') or n.flags.get('l1_pruned')
        }
        l1_passed_ids = {
            n.node_id
            for n in c_nodes
            if n.verdict in {NodeVerdict.L3_PASS.value, NodeVerdict.L3_FAIL.value}
            or n.flags.get('l2_pruned')
        } | {
            str(s.get('candidate_id'))
            for s in c_slots
            if s.get('l1_status') in {'PASS', 'BUILT'} and s.get('candidate_id')
        }
        l1_passed = max(len(l1_passed_ids), max(0, dispatched - len(l1_fail_ids)) if c_nodes or c_slots else 0)
        if not c_nodes and not c_slots and c_diags:
            l1_passed = len(l1_passed_ids)

        l2_passed_ids = {
            n.node_id for n in c_nodes if n.verdict in {NodeVerdict.L3_PASS.value, NodeVerdict.L3_FAIL.value}
        } | {
            str(s.get('candidate_id'))
            for s in c_slots
            if s.get('l2_status') == 'PASS' and s.get('candidate_id')
        }
        l3_passed_nodes = [n for n in c_nodes if n.verdict == NodeVerdict.L3_PASS.value]

        # Step deltas across all measured candidates of this capsule
        measured_deltas: list[float] = []
        for n in c_nodes:
            child_f = _resolve_node_tok_s(n, f0)
            if child_f is None:
                continue
            p_tok = n.scores.get('parent_tok_s')
            if not (isinstance(p_tok, (int, float)) and not isinstance(p_tok, bool) and p_tok > 0):
                p_obj = nodes_by_id.get(n.parent_id or '')
                p_tok = _resolve_node_tok_s(p_obj, f0) if p_obj is not None else f0
            if isinstance(p_tok, (int, float)) and p_tok > 0:
                measured_deltas.append(float(child_f) - float(p_tok))

        intercepted = sum(
            1
            for n in c_nodes
            if n.verdict in {NodeVerdict.PRUNED.value, NodeVerdict.L3_FAIL.value}
        )
        if intercepted == 0 and c_diags:
            intercepted = len({d.candidate_id for d in c_diags})

        linked_tactics = [
            str(t.get('tactic_id'))
            for t in tactics
            if str(t.get('capsule_id') or t.get('cc') or '') == cid and t.get('tactic_id')
        ]

        win_delta = float(capsule_win_delta.get(cid, 0.0))
        win_share = (win_delta / total_delta * 100.0) if total_delta > 0 else 0.0

        capsule_rollup.append(
            {
                'capsule_id': cid,
                'winning_path_hops': int(capsule_win_hops.get(cid, 0)),
                'winning_path_delta_tok_s': win_delta,
                'winning_path_share_pct': win_share,
                'dispatched_slots': dispatched,
                'l1_passed': min(dispatched, l1_passed),
                'l2_passed': len(l2_passed_ids),
                'l3_passed': len(l3_passed_nodes),
                'max_step_delta_tok_s': max(measured_deltas) if measured_deltas else None,
                'mean_step_delta_tok_s': (sum(measured_deltas) / len(measured_deltas)) if measured_deltas else None,
                'intercepted_regressions': intercepted,
                'linked_tactic_ids': linked_tactics,
            }
        )

    is_hold = (
        target_node is None
        or (baseline_node is not None and target_node.node_id == baseline_node.node_id)
        or len(steps) == 0
    )

    return {
        'baseline_node_id': p0.node_id if p0 is not None else baseline_id,
        'baseline_tok_s': f0,
        'target_node_id': pm.node_id if pm is not None else None,
        'target_tok_s': fm,
        'is_baseline_hold': is_hold,
        'total_delta_tok_s': expected_delta,
        'total_speedup_ratio': expected_ratio,
        'total_gain_pct': total_gain_pct if steps else 0.0,
        'additive_sum_delta_tok_s': sum_delta,
        'multiplicative_product_ratio': prod_ratio,
        'conservation_ok': conservation_ok,
        'steps': steps,
        'capsule_rollup': capsule_rollup,
    }
