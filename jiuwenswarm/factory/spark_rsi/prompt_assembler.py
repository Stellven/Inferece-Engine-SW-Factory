"""Compact 4-6K Token (16K-24K char hard ceiling) prompt context builder (PY_PROMPT_ASSEMBLER).

Priority order (M3_RSI_PLAN.md Sec 2.1.5):
  1. Parent node diff & measured tok/s (plus DGX Spark GB10 SM121 hardware & capsule whitelist)
  2. 1 cross-branch highest-scoring L3_PASS reference
  3. Latest 2 FailureDiagnosticRecord bound to parent_id
  4. Top 3-5 latest / high-confidence HardwareTacticEntry (DO / AVOID / CONSTRAINT)
"""
from __future__ import annotations

from typing import Any, Sequence

from .contracts import (
    BASELINE_COMMIT,
    BASELINE_NODE_ID,
    FailureDiagnosticRecord,
    HardwareTacticEntry,
    ISOLATED_JUDGE_ROOT,
    LineageNodeRecord,
    NodeVerdict,
    PROMPT_CHAR_BUDGET_MAX,
    PromptContextBundle,
    SlotAllocation,
)
from .selector import node_fitness


def _clip_chars(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 24:
        return text[:max_chars]
    return text[: max_chars - 18] + '\n...[TRUNCATED]...'


def assemble_prompt_context(
    slot: SlotAllocation,
    *,
    lineage_nodes: Sequence[LineageNodeRecord],
    failures: Sequence[FailureDiagnosticRecord],
    tactics: Sequence[HardwareTacticEntry],
    allowed_touches: Sequence[str],
    baseline_tok_s: float | None = None,
    char_budget_max: int = PROMPT_CHAR_BUDGET_MAX,
) -> PromptContextBundle:
    """Assemble a budget-enforced ``PromptContextBundle`` (<= ``PROMPT_CHAR_BUDGET_MAX`` chars)."""
    effective_max = min(int(char_budget_max), PROMPT_CHAR_BUDGET_MAX)
    if effective_max < 2048:
        raise ValueError('char_budget_max must be >= 2048 characters')

    nodes_by_id = {n.node_id: n for n in lineage_nodes}
    parent = nodes_by_id.get(slot.parent_id)
    parent_tok_s = parent.scores.get('tok_s') if parent else baseline_tok_s
    parent_fit = node_fitness(parent, baseline_tok_s=baseline_tok_s) if parent else 1.0
    parent_diff = _clip_chars((parent.diff_excerpt if parent else '') or '(clean stock baseline 9048bad8d)', 6500)

    # Priority 2: 1 cross-branch top-scoring L3_PASS reference
    cross_candidates = [
        n
        for n in lineage_nodes
        if n.verdict == NodeVerdict.L3_PASS.value
        and n.node_id != slot.parent_id
        and (parent is None or n.parent_id != slot.parent_id)
    ]
    if not cross_candidates:
        cross_candidates = [
            n
            for n in lineage_nodes
            if n.verdict == NodeVerdict.L3_PASS.value and n.node_id != slot.parent_id
        ]
    cross_ref: LineageNodeRecord | None = None
    if cross_candidates:
        cross_ref = max(
            cross_candidates,
            key=lambda n: (node_fitness(n, baseline_tok_s=baseline_tok_s), n.created_at, n.node_id),
        )
    cross_ref_id = cross_ref.node_id if cross_ref else None
    cross_excerpt = (
        _clip_chars(
            f"node={cross_ref.node_id} capsule={cross_ref.capsule_id} "
            f"speedup={node_fitness(cross_ref, baseline_tok_s=baseline_tok_s):.4f}x "
            f"tok_s={cross_ref.scores.get('tok_s', 'N/A')}\n{cross_ref.diff_excerpt}",
            3600,
        )
        if cross_ref
        else 'NONE'
    )

    # Priority 3: Latest 2 FailureDiagnosticRecord bound to parent_id
    parent_failures = sorted(
        (f for f in failures if f.parent_id == slot.parent_id),
        key=lambda f: f.created_at,
        reverse=True,
    )[:2]
    failure_dicts: list[dict[str, Any]] = []
    failure_lines: list[str] = []
    for f in parent_failures:
        failure_dicts.append(f.to_dict())
        failure_lines.append(
            f"- [{f.stage}] candidate={f.candidate_id} capsule={f.capsule_id}: {f.error_summary}\n"
            f"  stderr: {_clip_chars(f.stderr_excerpt, 900)}"
        )

    # Priority 4: Top 3-5 latest / high-confidence HardwareTacticEntry
    ranked_tactics = sorted(
        tactics,
        key=lambda t: (
            1 if (t.capsule_id == slot.capsule_id or t.capsule_id == 'general') else 0,
            t.confidence,
            t.created_at,
            t.tactic_id,
        ),
        reverse=True,
    )[:5]
    tactic_dicts: list[dict[str, Any]] = [t.to_dict() for t in ranked_tactics]
    tactic_lines: list[str] = [
        f"- [{t.polarity}] ({t.tactic_id} | cc={t.capsule_id} | ev={','.join(t.evidence_node_ids)}): "
        f"{_clip_chars(t.lesson, 600)}"
        for t in ranked_tactics
    ]

    touches = tuple(str(p) for p in allowed_touches if str(p).strip())
    mode_banner = (
        'STOP-LOSS FALLBACK ACTIVE: restrict edits strictly to intermediate .cpp/.h files listed below.'
        if slot.fallback_cpp_only
        else 'PRIMARY SM121 MODE: author substantive C++/CUDA optimization within the capsule whitelist.'
    )

    sections = [
        (
            '=== TARGET HARDWARE & ISOLATION CONTRACT ===\n'
            f'Host: DGX Spark (gx10-004d) | Single NVIDIA GB10 (SM121) | 118 GiB Unified Memory | 273 GB/s BW\n'
            f'Engine Baseline: llama.cpp @ {BASELINE_COMMIT} | Wave: {slot.wave_id} | Slot: {slot.slot_index}\n'
            f'Capsule: {slot.capsule_id} | {mode_banner}\n'
            f'FORBIDDEN PATHS: {ISOLATED_JUDGE_ROOT}/**, lab_quality*, tests/**, benchmarks/**\n'
            'Allowed Mutable Files:\n' + '\n'.join(f'  - {p}' for p in touches)
        ),
        (
            '=== [1] PARENT LINEAGE NODE & MEASURED PERFORMANCE ===\n'
            f'parent_id={slot.parent_id} (baseline={BASELINE_NODE_ID}) | '
            f'tok_s={parent_tok_s if parent_tok_s is not None else "--"} | '
            f'fitness={parent_fit:.4f}x | w_i={slot.selection_score.w_i:.4f} '
            f'(s_i={slot.selection_score.s_i:.4f}, h_i={slot.selection_score.h_i:.4f}, N={slot.selection_score.trial_count})\n'
            f'Parent Diff:\n{parent_diff}'
        ),
        f'=== [2] CROSS-BRANCH TOP L3_PASS REFERENCE ===\n{cross_excerpt}',
        (
            '=== [3] RECENT FAILURE DIAGNOSTICS ON THIS PARENT (AVOID REPEATING) ===\n'
            + ('\n'.join(failure_lines) if failure_lines else 'NONE')
        ),
        (
            '=== [4] DISTILLED GB10 SM121 HARDWARE TACTICS ===\n'
            + ('\n'.join(tactic_lines) if tactic_lines else 'NONE')
        ),
    ]

    # Assemble in strict priority order within effective_max characters
    assembled_parts: list[str] = []
    remaining = effective_max
    for idx, sec in enumerate(sections):
        sep_len = 2 if assembled_parts else 0
        if len(sec) + sep_len <= remaining:
            assembled_parts.append(sec)
            remaining -= len(sec) + sep_len
        elif remaining > 128 or idx == 0:
            clipped = _clip_chars(sec, max(64, remaining - sep_len))
            assembled_parts.append(clipped)
            remaining = max(0, remaining - len(clipped) - sep_len)
            break
        else:
            break

    rendered = '\n\n'.join(assembled_parts)[:effective_max]
    char_count = len(rendered)
    approx_tokens = max(1, (char_count + 3) // 4)

    return PromptContextBundle(
        wave_id=slot.wave_id,
        slot_index=slot.slot_index,
        parent_id=slot.parent_id,
        capsule_id=slot.capsule_id,
        parent_tok_s=parent_tok_s,
        parent_diff_excerpt=parent_diff,
        cross_branch_ref_id=cross_ref_id,
        cross_branch_ref_excerpt=cross_excerpt,
        recent_failures=tuple(failure_dicts),
        hardware_tactics=tuple(tactic_dicts),
        allowed_touches=touches,
        rendered_prompt=rendered,
        char_count=char_count,
        approx_tokens=approx_tokens,
    )
