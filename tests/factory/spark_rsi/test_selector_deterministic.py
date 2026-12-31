"""Unit tests for PY_PARENT_SELECTOR determinism, virtual N+1 re-weighting, and anti-stagnation."""
from __future__ import annotations

import math
from pathlib import Path
from statistics import median

from jiuwenswarm.factory.spark_rsi.contracts import (
    BASELINE_COMMIT,
    BASELINE_NODE_ID,
    DEFAULT_LAMBDA,
    LineageNodeRecord,
    NodeVerdict,
)
from jiuwenswarm.factory.spark_rsi.selector import (
    build_eligible_pool,
    score_eligible_pool,
    select_wave_slots,
)


def test_zero_random_reference_anywhere_in_spark_rsi_package():
    pkg_root = Path(__file__).resolve().parents[3] / 'jiuwenswarm' / 'factory' / 'spark_rsi'
    offenders: list[str] = []
    for py_file in sorted(pkg_root.rglob('*.py')):
        text = py_file.read_text(encoding='utf-8')
        for lineno, line in enumerate(text.splitlines(), 1):
            if 'random' in line.lower():
                offenders.append(f'{py_file.name}:{lineno}: {line.strip()}')
    assert offenders == [], f'Forbidden "random" token found in spark_rsi: {offenders}'


def test_eligible_pool_excludes_l3_fail_and_matches_exact_formula():
    nodes = [
        LineageNodeRecord(
            node_id=BASELINE_NODE_ID,
            parent_id=None,
            wave_id='wave_0',
            capsule_id='baseline',
            commit_or_tree=BASELINE_COMMIT,
            verdict=NodeVerdict.BASELINE.value,
            scores={'speedup_ratio': 1.0, 'tok_s': 40.0},
            trial_count=2,
        ),
        LineageNodeRecord(
            node_id='node_win_1',
            parent_id=BASELINE_NODE_ID,
            wave_id='wave_1',
            capsule_id='backend.build_quantized_matmul_kernel',
            commit_or_tree='tree_a',
            verdict=NodeVerdict.L3_PASS.value,
            scores={'speedup_ratio': 1.05, 'tok_s': 42.0},
            trial_count=0,
        ),
        LineageNodeRecord(
            node_id='node_win_2',
            parent_id=BASELINE_NODE_ID,
            wave_id='wave_1',
            capsule_id='backend.build_cuda_decode_optimizer',
            commit_or_tree='tree_b',
            verdict=NodeVerdict.L3_PASS.value,
            scores={'speedup_ratio': 1.02, 'tok_s': 40.8},
            trial_count=1,
        ),
        LineageNodeRecord(
            node_id='node_l3_fail_fast',
            parent_id=BASELINE_NODE_ID,
            wave_id='wave_1',
            capsule_id='backend.build_cuda_decode_optimizer',
            commit_or_tree='tree_bad',
            verdict=NodeVerdict.L3_FAIL.value,
            scores={'speedup_ratio': 1.30, 'tok_s': 52.0},
            trial_count=0,
        ),
    ]

    pool = build_eligible_pool(nodes)
    assert {n.node_id for n in pool} == {BASELINE_NODE_ID, 'node_win_1', 'node_win_2'}

    scored = score_eligible_pool(pool, lambda_gain=DEFAULT_LAMBDA)
    expected_alpha = median([1.0, 1.05, 1.02])
    assert math.isclose(scored[0].alpha_0, expected_alpha, rel_tol=1e-9)

    by_id = {d.node_id: d for d in scored}
    d1 = by_id['node_win_1']
    exp_s = 1.0 / (1.0 + math.exp(-20.0 * (1.05 - expected_alpha)))
    exp_h = 1.0 / (1.0 + 0.0)
    assert math.isclose(d1.s_i, exp_s, rel_tol=1e-9)
    assert math.isclose(d1.h_i, exp_h, rel_tol=1e-9)
    assert math.isclose(d1.w_i, exp_s * exp_h, rel_tol=1e-9)
    assert scored[0].node_id == 'node_win_1'


def test_in_wave_virtual_n_plus_1_and_pair_dedup_across_slots():
    nodes = [
        LineageNodeRecord(
            node_id=BASELINE_NODE_ID,
            parent_id=None,
            wave_id='wave_0',
            capsule_id='baseline',
            commit_or_tree=BASELINE_COMMIT,
            verdict=NodeVerdict.BASELINE.value,
            scores={'speedup_ratio': 1.0},
            trial_count=0,
        ),
        LineageNodeRecord(
            node_id='node_a',
            parent_id=BASELINE_NODE_ID,
            wave_id='wave_1',
            capsule_id='backend.build_quantized_matmul_kernel',
            commit_or_tree='tree_a',
            verdict=NodeVerdict.L3_PASS.value,
            scores={'speedup_ratio': 1.04},
            trial_count=0,
        ),
    ]

    slots_run1 = select_wave_slots(nodes, wave_id='wave_2', num_slots=4)
    slots_run2 = select_wave_slots(nodes, wave_id='wave_2', num_slots=4)
    assert slots_run1 == slots_run2
    assert len(slots_run1) == 4

    pairs = [(s.parent_id, s.capsule_id) for s in slots_run1]
    assert len(set(pairs)) == 4  # Strictly zero duplicate (parent_id, capsule_id) in same wave
    # Slot 0 picks node_a (trial_count=0 -> h=1.0), then virtual count becomes 1 (h=0.5)
    assert slots_run1[0].parent_id == 'node_a'
    assert slots_run1[0].selection_score.trial_count == 0
    node_a_second = next(s for s in slots_run1[1:] if s.parent_id == 'node_a')
    assert node_a_second.selection_score.trial_count == 1


def test_anti_stagnation_forces_slot_1_to_baseline_and_switches_capsule():
    nodes = [
        LineageNodeRecord(
            node_id=BASELINE_NODE_ID,
            parent_id=None,
            wave_id='wave_0',
            capsule_id='baseline',
            commit_or_tree=BASELINE_COMMIT,
            verdict=NodeVerdict.BASELINE.value,
            scores={'speedup_ratio': 1.0},
            trial_count=1,
        ),
        LineageNodeRecord(
            node_id='node_local_peak',
            parent_id=BASELINE_NODE_ID,
            wave_id='wave_1',
            capsule_id='backend.build_quantized_matmul_kernel',
            commit_or_tree='tree_peak',
            verdict=NodeVerdict.L3_PASS.value,
            scores={'speedup_ratio': 1.08},
            trial_count=0,
        ),
    ]
    slots = select_wave_slots(
        nodes,
        wave_id='wave_4',
        num_slots=3,
        consecutive_zero_l3_waves=2,
        last_wave_primary_capsule='backend.build_quantized_matmul_kernel',
    )
    assert len(slots) == 3
    assert slots[0].anti_stagnation_forced is True
    assert slots[0].parent_id == BASELINE_NODE_ID
    assert slots[0].capsule_id == 'backend.build_cuda_decode_optimizer'
    # Champion still stays in eligible pool for remaining slots!
    assert any(s.parent_id == 'node_local_peak' for s in slots[1:])
