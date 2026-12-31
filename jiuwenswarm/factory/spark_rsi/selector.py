"""Deterministic parent & capsule scoring selector (PY_PARENT_SELECTOR).

Zero stochastic sampling:
  - Eligible pool E = {baseline 9048bad8d} U {P_i | verdict == L3_PASS}
  - alpha_0 = median_{j in E} F(P_j)
  - s_i = 1 / (1 + exp(-lambda * (F(P_i) - alpha_0)))
  - h_i = 1 / (1 + N(P_i))
  - w_i = s_i * h_i
  - Deterministic argmax order: (-w_i, -F(P_i), node_id)
  - In-wave virtual count N <- N + 1 re-weighting and strict (parent_id, capsule_id) dedup
  - Anti-stagnation: 2 consecutive waves with 0 L3_PASS forces Slot 1 back to 9048bad8d or switches capsule
"""
from __future__ import annotations

import math
from statistics import median
from typing import Mapping, Sequence

from .contracts import (
    BASELINE_COMMIT,
    BASELINE_NODE_ID,
    DEFAULT_DEMO_CAPSULES,
    DEFAULT_LAMBDA,
    NodeVerdict,
    ParentScoreDetail,
    STAGNATION_WAVES,
    SlotAllocation,
    LineageNodeRecord,
)


def node_fitness(node: LineageNodeRecord, *, baseline_tok_s: float | None = None) -> float:
    """Extract deterministic scalar fitness F(P_i) (speedup ratio vs baseline 9048bad8d)."""
    if 'speedup_ratio' in node.scores:
        return float(node.scores['speedup_ratio'])
    if 'fitness' in node.scores:
        return float(node.scores['fitness'])
    if 'tok_s' in node.scores:
        tok_s = float(node.scores['tok_s'])
        if baseline_tok_s is not None and baseline_tok_s > 0:
            return tok_s / baseline_tok_s
        return tok_s
    return 1.0


def build_eligible_pool(nodes: Sequence[LineageNodeRecord]) -> list[LineageNodeRecord]:
    """Build E = {baseline 9048bad8d} U {P_i | verdict == L3_PASS}, deduplicated by latest node_id."""
    latest_by_id: dict[str, LineageNodeRecord] = {}
    for node in nodes:
        prev = latest_by_id.get(node.node_id)
        if prev is None or node.created_at >= prev.created_at:
            latest_by_id[node.node_id] = node

    eligible: list[LineageNodeRecord] = []
    has_baseline = False
    for node in latest_by_id.values():
        is_base = (
            node.verdict == NodeVerdict.BASELINE.value
            or node.node_id == BASELINE_NODE_ID
            or node.commit_or_tree == BASELINE_COMMIT
            and node.verdict in {NodeVerdict.BASELINE.value, NodeVerdict.L3_PASS.value}
        )
        if is_base:
            has_baseline = True
            eligible.append(node)
        elif node.verdict == NodeVerdict.L3_PASS.value:
            eligible.append(node)

    if not has_baseline:
        eligible.append(
            LineageNodeRecord(
                node_id=BASELINE_NODE_ID,
                parent_id=None,
                wave_id='wave_0',
                capsule_id='baseline',
                commit_or_tree=BASELINE_COMMIT,
                verdict=NodeVerdict.BASELINE.value,
                scores={'speedup_ratio': 1.0},
                flags={'is_baseline': True},
                trial_count=0,
                created_at=0.0,
            )
        )

    eligible.sort(key=lambda n: n.node_id)
    return eligible


def _sigmoid(x: float) -> float:
    clamped = max(-60.0, min(60.0, x))
    return 1.0 / (1.0 + math.exp(-clamped))


def score_eligible_pool(
    eligible_nodes: Sequence[LineageNodeRecord],
    *,
    virtual_counts: Mapping[str, int] | None = None,
    baseline_tok_s: float | None = None,
    lambda_gain: float = DEFAULT_LAMBDA,
) -> list[ParentScoreDetail]:
    """Compute deterministic (alpha_0, s_i, h_i, w_i) for every node in E, sorted by argmax priority."""
    if not eligible_nodes:
        return []
    fitness_map = {n.node_id: node_fitness(n, baseline_tok_s=baseline_tok_s) for n in eligible_nodes}
    alpha_0 = float(median(fitness_map.values()))
    details: list[ParentScoreDetail] = []
    for node in eligible_nodes:
        fit = fitness_map[node.node_id]
        trials = int(node.trial_count)
        if virtual_counts and node.node_id in virtual_counts:
            trials = int(virtual_counts[node.node_id])
        s_i = _sigmoid(lambda_gain * (fit - alpha_0))
        h_i = 1.0 / (1.0 + float(trials))
        w_i = s_i * h_i
        details.append(
            ParentScoreDetail(
                node_id=node.node_id,
                fitness=fit,
                alpha_0=alpha_0,
                s_i=s_i,
                trial_count=trials,
                h_i=h_i,
                w_i=w_i,
            )
        )
    details.sort(key=lambda d: (-d.w_i, -d.fitness, d.node_id))
    return details


def select_wave_slots(
    nodes: Sequence[LineageNodeRecord],
    *,
    wave_id: str,
    num_slots: int = 4,
    active_capsules: Sequence[str] = DEFAULT_DEMO_CAPSULES,
    fallback_cpp_capsules: set[str] | frozenset[str] = frozenset(),
    capsule_dispatch_counts: Mapping[str, int] | None = None,
    consecutive_zero_l3_waves: int = 0,
    last_wave_primary_capsule: str | None = None,
    baseline_tok_s: float | None = None,
    lambda_gain: float = DEFAULT_LAMBDA,
) -> list[SlotAllocation]:
    """Deterministically allocate 2-4 unique (parent_id, capsule_id) slots for ``wave_id``."""
    if isinstance(num_slots, bool) or not isinstance(num_slots, int) or not 2 <= num_slots <= 4:
        raise ValueError('num_slots must be an integer in [2, 4]')
    capsules = tuple(dict.fromkeys(c.strip() for c in active_capsules if c and c.strip()))
    if not capsules:
        raise ValueError('active_capsules must contain at least one capsule ID')

    eligible = build_eligible_pool(nodes)
    by_id = {n.node_id: n for n in eligible}
    baseline_node = next(
        (n for n in eligible if n.node_id == BASELINE_NODE_ID or n.verdict == NodeVerdict.BASELINE.value),
        eligible[0],
    )

    virtual_counts: dict[str, int] = {n.node_id: int(n.trial_count) for n in eligible}
    cc_counts: dict[str, int] = {c: int((capsule_dispatch_counts or {}).get(c, 0)) for c in capsules}
    used_pairs: set[tuple[str, str]] = set()
    max_unique_pairs = len(eligible) * len(capsules)
    target_slots = min(num_slots, max_unique_pairs)

    allocations: list[SlotAllocation] = []
    stagnated = consecutive_zero_l3_waves >= STAGNATION_WAVES

    for slot_idx in range(target_slots):
        ranked_parents = score_eligible_pool(
            eligible,
            virtual_counts=virtual_counts,
            baseline_tok_s=baseline_tok_s,
            lambda_gain=lambda_gain,
        )
        score_by_id = {s.node_id: s for s in ranked_parents}

        chosen_parent_id: str | None = None
        chosen_capsule_id: str | None = None
        forced = False
        reason = 'deterministic_argmax_w_i'

        if slot_idx == 0 and stagnated:
            # Anti-stagnation rule (F13): reset Slot 1 back to clean baseline 9048bad8d
            # and prefer switching away from last_wave_primary_capsule when multiple capsules exist.
            alt_capsules = sorted(
                capsules,
                key=lambda c: (
                    1 if (last_wave_primary_capsule and c == last_wave_primary_capsule and len(capsules) > 1) else 0,
                    cc_counts[c],
                    c,
                ),
            )
            for cand_cc in alt_capsules:
                pair = (baseline_node.node_id, cand_cc)
                if pair not in used_pairs:
                    chosen_parent_id = baseline_node.node_id
                    chosen_capsule_id = cand_cc
                    forced = True
                    reason = (
                        f'anti_stagnation_reset(consecutive_zero_l3_waves={consecutive_zero_l3_waves})'
                    )
                    break

        if chosen_parent_id is None or chosen_capsule_id is None:
            for parent_score in ranked_parents:
                pid = parent_score.node_id
                parent_node = by_id[pid]
                # Prefer capsules different from parent's own capsule or least-dispatched so branches diversify
                ordered_capsules = sorted(
                    capsules,
                    key=lambda c: (
                        cc_counts[c],
                        1 if parent_node.capsule_id == c else 0,
                        c,
                    ),
                )
                for cand_cc in ordered_capsules:
                    if (pid, cand_cc) not in used_pairs:
                        chosen_parent_id = pid
                        chosen_capsule_id = cand_cc
                        break
                if chosen_parent_id is not None:
                    break

        if chosen_parent_id is None or chosen_capsule_id is None:
            break

        chosen_score = score_by_id[chosen_parent_id]
        used_pairs.add((chosen_parent_id, chosen_capsule_id))
        # In-wave virtual N <- N + 1 re-weighting
        virtual_counts[chosen_parent_id] += 1
        cc_counts[chosen_capsule_id] += 1

        allocations.append(
            SlotAllocation(
                slot_index=slot_idx,
                wave_id=wave_id,
                parent_id=chosen_parent_id,
                capsule_id=chosen_capsule_id,
                selection_score=chosen_score,
                fallback_cpp_only=chosen_capsule_id in fallback_cpp_capsules,
                anti_stagnation_forced=forced,
                reason=reason,
            )
        )

    return allocations
