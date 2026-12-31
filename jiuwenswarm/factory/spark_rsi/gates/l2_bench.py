"""L2 same-session paired fast benchmark gate (PY_BENCH_L2).

Enforces paired speedup ``candidate_tok_s / parent_tok_s >= 1.005`` (M3_RSI_PLAN.md
Sec 2.1.6 & Sec 5 F08). Crashes, timeouts, or < 1.005x speedups emit ``CASCADE_PRUNE``
and skip the 368-case L3 ``lab_quality.py`` oracle.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..contracts import (
    FailureDiagnosticRecord,
    L1_STDERR_MAX_BYTES,
    L2_MIN_SPEEDUP,
    OutboxCommandType,
    truncate_utf8_bytes,
)


@dataclass(frozen=True)
class L2BenchResult:
    passed: bool
    stage: str
    speedup_ratio: float | None
    candidate_tok_s: float | None
    parent_tok_s: float | None
    outbox_cmd_type: str | None = None
    diagnostic: FailureDiagnosticRecord | None = None


def evaluate_l2_benchmark(
    *,
    candidate_id: str,
    wave_id: str,
    slot_index: int,
    parent_id: str,
    capsule_id: str,
    parent_tok_s: float | None,
    candidate_tok_s: float | None,
    returncode: int = 0,
    timed_out: bool = False,
    stderr_text: str = '',
    min_speedup: float = L2_MIN_SPEEDUP,
) -> L2BenchResult:
    """Evaluate paired fast benchmark metrics and emit ``CASCADE_PRUNE`` on crash or < 1.005x."""
    valid_parent = (
        not isinstance(parent_tok_s, bool)
        and isinstance(parent_tok_s, (int, float))
        and math.isfinite(float(parent_tok_s))
        and float(parent_tok_s) > 0.0
    )
    valid_cand = (
        not isinstance(candidate_tok_s, bool)
        and isinstance(candidate_tok_s, (int, float))
        and math.isfinite(float(candidate_tok_s))
        and float(candidate_tok_s) > 0.0
    )

    if timed_out or returncode != 0 or not valid_parent or not valid_cand:
        reason = (
            'L2 benchmark timed out'
            if timed_out
            else (
                f'L2 benchmark crashed with exit code {returncode}'
                if returncode != 0
                else 'Missing or non-positive paired tok/s measurement'
            )
        )
        diag = FailureDiagnosticRecord(
            diag_id=f'diag-{wave_id}-s{slot_index}-l2-crash',
            wave_id=wave_id,
            slot_index=slot_index,
            parent_id=parent_id,
            capsule_id=capsule_id,
            candidate_id=candidate_id,
            stage='L2_CRASH',
            error_summary=reason,
            stderr_excerpt=truncate_utf8_bytes(stderr_text, L1_STDERR_MAX_BYTES),
            metrics={'returncode': float(returncode)},
        )
        return L2BenchResult(
            passed=False,
            stage='L2_CRASH',
            speedup_ratio=None,
            candidate_tok_s=float(candidate_tok_s) if valid_cand else None,
            parent_tok_s=float(parent_tok_s) if valid_parent else None,
            outbox_cmd_type=OutboxCommandType.CASCADE_PRUNE.value,
            diagnostic=diag,
        )

    p_tok = float(parent_tok_s)
    c_tok = float(candidate_tok_s)
    ratio = c_tok / p_tok

    if ratio < min_speedup:
        diag = FailureDiagnosticRecord(
            diag_id=f'diag-{wave_id}-s{slot_index}-l2-speed',
            wave_id=wave_id,
            slot_index=slot_index,
            parent_id=parent_id,
            capsule_id=capsule_id,
            candidate_id=candidate_id,
            stage='L2_SPEED_REJECT',
            error_summary=(
                f'Paired speedup {ratio:.5f}x ({c_tok:.2f} vs {p_tok:.2f} tok/s) '
                f'below L2 threshold {min_speedup:.3f}x'
            ),
            stderr_excerpt=truncate_utf8_bytes(stderr_text, L1_STDERR_MAX_BYTES),
            metrics={
                'candidate_tok_s': c_tok,
                'parent_tok_s': p_tok,
                'speedup_ratio': ratio,
            },
        )
        return L2BenchResult(
            passed=False,
            stage='L2_SPEED_REJECT',
            speedup_ratio=ratio,
            candidate_tok_s=c_tok,
            parent_tok_s=p_tok,
            outbox_cmd_type=OutboxCommandType.CASCADE_PRUNE.value,
            diagnostic=diag,
        )

    return L2BenchResult(
        passed=True,
        stage='L2_PASS',
        speedup_ratio=ratio,
        candidate_tok_s=c_tok,
        parent_tok_s=p_tok,
        outbox_cmd_type=None,
        diagnostic=None,
    )
