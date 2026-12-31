"""M3 Spark RSI cascade screening gates (L0 novelty/whitelist and L2 paired fast benchmark)."""
from .l0_novelty import (
    L0GateResult,
    evaluate_l0_gate,
    extract_touched_paths,
    normalize_diff_sha256,
    normalize_diff_text,
    token_3gram_jaccard,
)
from .l2_bench import L2BenchResult, evaluate_l2_benchmark

__all__ = [
    'L0GateResult',
    'L2BenchResult',
    'evaluate_l0_gate',
    'evaluate_l2_benchmark',
    'extract_touched_paths',
    'normalize_diff_sha256',
    'normalize_diff_text',
    'token_3gram_jaccard',
]
