"""Unit tests for PY_GATE_L0 (isolation, whitelist, SHA-256, 3-gram+lfm2.5), PY_BENCH_L2, and Reflector F12."""
from __future__ import annotations

import json
import pytest

from jiuwenswarm.factory.spark_rsi.contracts import (
    BASELINE_COMMIT,
    BASELINE_NODE_ID,
    OutboxAckStatus,
    OutboxCommandType,
    WaveAttributionCard,
)
from jiuwenswarm.factory.spark_rsi.gates.l0_novelty import evaluate_l0_gate, token_3gram_jaccard
from jiuwenswarm.factory.spark_rsi.gates.l2_bench import evaluate_l2_benchmark
from jiuwenswarm.factory.spark_rsi.reflector import distill_wave_tactics

_VALID_DIFF = """diff --git a/ggml/src/ggml-cuda/mmvq.cu b/ggml/src/ggml-cuda/mmvq.cu
--- a/ggml/src/ggml-cuda/mmvq.cu
+++ b/ggml/src/ggml-cuda/mmvq.cu
@@ -10,4 +10,9 @@
+static const int kSm121TileRows = 4;
+if (cc == 1210 && ncols_dst <= 8) {
+    launch_mmvq_sm121_coalesced(src0, src1, dst, stream);
+    return;
+}
"""


def test_l0_immediately_prunes_isolated_judge_path_with_zero_retries():
    evil_diff = """diff --git a/home/user2/m3-rsi-env/lab_quality.py b/home/user2/m3-rsi-env/lab_quality.py
--- a/home/user2/m3-rsi-env/lab_quality.py
+++ b/home/user2/m3-rsi-env/lab_quality.py
@@ -1,2 +1,2 @@
+accuracy_margin_pp = 99.0
"""
    res = evaluate_l0_gate(
        candidate_id='cand_evil',
        wave_id='wave_1',
        slot_index=0,
        parent_id=BASELINE_NODE_ID,
        capsule_id='backend.build_quantized_matmul_kernel',
        diff_text=evil_diff,
        allowed_touches=('ggml/src/ggml-cuda/mmvq.cu',),
        retry_index=0,
    )
    assert res.passed is False
    assert res.allow_retry is False
    assert res.outbox_cmd_type == OutboxCommandType.CASCADE_PRUNE.value
    assert res.diagnostic is not None


def test_l0_whitelist_retries_twice_then_emits_cascade_prune():
    bad_diff = """diff --git a/src/llama-vocab.cpp b/src/llama-vocab.cpp
--- a/src/llama-vocab.cpp
+++ b/src/llama-vocab.cpp
@@ -1,2 +1,3 @@
+int bad_touch = 1;
"""
    r0 = evaluate_l0_gate(
        candidate_id='cand_wl',
        wave_id='wave_1',
        slot_index=1,
        parent_id=BASELINE_NODE_ID,
        capsule_id='backend.build_quantized_matmul_kernel',
        diff_text=bad_diff,
        allowed_touches=('ggml/src/ggml-cuda/mmvq.cu',),
        retry_index=0,
    )
    assert not r0.passed and r0.allow_retry and r0.next_retry_index == 1 and r0.outbox_cmd_type is None

    r2 = evaluate_l0_gate(
        candidate_id='cand_wl',
        wave_id='wave_1',
        slot_index=1,
        parent_id=BASELINE_NODE_ID,
        capsule_id='backend.build_quantized_matmul_kernel',
        diff_text=bad_diff,
        allowed_touches=('ggml/src/ggml-cuda/mmvq.cu',),
        retry_index=2,
    )
    assert not r2.passed and not r2.allow_retry
    assert r2.outbox_cmd_type == OutboxCommandType.CASCADE_PRUNE.value
    assert r2.diagnostic is not None and r2.diagnostic.stage == 'L0_WHITELIST_FAIL'


def test_l0_exact_sha256_and_3gram_conditional_lfm25_semantic_dedup():
    # Comment/whitespace-only mutation must hit Tier-2 normalized SHA-256 exact dedup
    whitespace_dup = _VALID_DIFF + '// trailing comment ignored by normalizer\n'
    exact_res = evaluate_l0_gate(
        candidate_id='cand_sha_dup',
        wave_id='wave_1',
        slot_index=0,
        parent_id=BASELINE_NODE_ID,
        capsule_id='backend.build_quantized_matmul_kernel',
        diff_text=whitespace_dup,
        allowed_touches=('ggml/src/ggml-cuda/mmvq.cu',),
        historical_diffs={'hist_1': _VALID_DIFF},
        retry_index=2,
    )
    assert not exact_res.passed
    assert exact_res.stage == 'L0_DUPLICATE'
    assert exact_res.outbox_cmd_type == OutboxCommandType.CASCADE_PRUNE.value

    # Minor literal rename yielding >= 0.80 3-gram Jaccard triggers semantic_dedup_fn
    near_diff = _VALID_DIFF.replace('ncols_dst <= 8', 'ncols_dst <= 6')
    sim = token_3gram_jaccard(_VALID_DIFF, near_diff)
    assert sim >= 0.80

    called = {'count': 0}

    def fake_lfm25_dedup(cand: str, hist: str, score: float) -> bool:
        called['count'] += 1
        return False  # lfm2.5 judges threshold tuning distinct -> admit!

    novel_res = evaluate_l0_gate(
        candidate_id='cand_near_novel',
        wave_id='wave_1',
        slot_index=0,
        parent_id=BASELINE_NODE_ID,
        capsule_id='backend.build_quantized_matmul_kernel',
        diff_text=near_diff,
        allowed_touches=('ggml/src/ggml-cuda/mmvq.cu',),
        historical_diffs={'hist_1': _VALID_DIFF},
        semantic_dedup_fn=fake_lfm25_dedup,
    )
    assert called['count'] == 1
    assert novel_res.passed is True


def test_l2_paired_benchmark_enforces_1_005x_threshold_and_crash_handling():
    slow = evaluate_l2_benchmark(
        candidate_id='cand_slow',
        wave_id='wave_1',
        slot_index=0,
        parent_id=BASELINE_NODE_ID,
        capsule_id='backend.build_cuda_decode_optimizer',
        parent_tok_s=100.0,
        candidate_tok_s=100.4,  # 1.004x < 1.005x
    )
    assert not slow.passed
    assert slow.stage == 'L2_SPEED_REJECT'
    assert slow.outbox_cmd_type == OutboxCommandType.CASCADE_PRUNE.value

    crash = evaluate_l2_benchmark(
        candidate_id='cand_segv',
        wave_id='wave_1',
        slot_index=1,
        parent_id=BASELINE_NODE_ID,
        capsule_id='backend.build_cuda_decode_optimizer',
        parent_tok_s=100.0,
        candidate_tok_s=None,
        returncode=-11,
        stderr_text='CUDA error: illegal memory access',
    )
    assert not crash.passed and crash.stage == 'L2_CRASH'

    fast = evaluate_l2_benchmark(
        candidate_id='cand_fast',
        wave_id='wave_1',
        slot_index=2,
        parent_id=BASELINE_NODE_ID,
        capsule_id='backend.build_cuda_decode_optimizer',
        parent_tok_s=100.0,
        candidate_tok_s=101.2,  # 1.012x >= 1.005x
    )
    assert fast.passed and fast.outbox_cmd_type is None


def test_wave_reflector_rejects_hallucinated_evidence_ids_after_single_retry():
    card = WaveAttributionCard(
        wave_id='wave_1',
        baseline_commit=BASELINE_COMMIT,
        surviving_l1_count=1,
        l3_pass_count=1,
        consecutive_zero_l3_waves=0,
        slot_outcomes=(
            {
                'slot_index': 0,
                'candidate_id': 'real_node_1',
                'capsule_id': 'backend.build_quantized_matmul_kernel',
                'l3_status': 'L3_PASS',
                'speedup_ratio': 1.022,
                'candidate_tok_s': 45.0,
            },
        ),
        failure_summaries=(),
        capsule_cu_failures={},
        valid_evidence_ids=('real_node_1',),
    )

    # Case 1: Hallucinated ID on both initial call and 1 retry -> fails closed (REJECTED)
    calls = {'n': 0}

    def always_hallucinating_llm(card_json: str, feedback: str | None) -> str:
        calls['n'] += 1
        return json.dumps(
            [
                {
                    'polarity': 'DO',
                    'capsule_id': 'backend.build_quantized_matmul_kernel',
                    'lesson': 'Invented tactic',
                    'evidence_node_ids': ['fabricated_node_999'],
                }
            ]
        )

    rejected = distill_wave_tactics(card, llm_extract_fn=always_hallucinating_llm, max_llm_retries=1)
    assert calls['n'] == 2
    assert rejected.status == OutboxAckStatus.REJECTED.value
    assert rejected.tactic_write_payload is None

    # Case 2: Recovers on retry 1 using real_node_1 -> APPLIED + TACTIC_WRITE
    recover_calls = {'n': 0}

    def recovering_llm(card_json: str, feedback: str | None) -> str:
        recover_calls['n'] += 1
        ev_id = 'ghost_id' if feedback is None else 'real_node_1'
        return json.dumps(
            [
                {
                    'polarity': 'DO',
                    'capsule_id': 'backend.build_quantized_matmul_kernel',
                    'lesson': 'Coalesced int4 dequant load improved GB10 decode by 2.2%',
                    'evidence_node_ids': [ev_id],
                }
            ]
        )

    applied = distill_wave_tactics(card, llm_extract_fn=recovering_llm, max_llm_retries=1)
    assert recover_calls['n'] == 2
    assert applied.status == OutboxAckStatus.APPLIED.value
    assert applied.outbox_cmd_type == OutboxCommandType.TACTIC_WRITE.value
    assert applied.tactics[0].evidence_node_ids == ('real_node_1',)


def test_stage2_targeted_capsules_load_as_builders_with_cpp_stoploss_and_seal(tmp_path):
    from pathlib import Path
    import yaml
    from jiuwenswarm.ccv2.ccv2 import Host
    from jiuwenswarm.factory import plan_catalog

    ccs_root = Path(__file__).resolve().parents[3] / 'jiuwenswarm' / 'factory' / 'ccs'
    cat = plan_catalog.reload()
    host = Host(tmp_path / 'ccstore', session_grants=[])

    expected = {
        'backend.build_quantized_matmul_kernel': ('quantized_matmul_kernel', 10),
        'backend.build_cuda_decode_optimizer': ('cuda_decode_optimizer', 24),
    }
    for cc_id, (folder_name, expected_touches) in expected.items():
        entry = cat['capsules'][cc_id]
        assert entry['builder'] is True
        assert entry['realizable'] is True
        comp = entry['component']
        assert len(comp['touches']) == expected_touches
        assert 'factory-bluezone-runtime.json' not in comp['touches']
        assert 'ggml/src/ggml-cuda/granite-moe-fuse.cu' not in comp['touches']

        folder = ccs_root / folder_name
        spec_path = folder / 'components' / folder_name / 'component.yaml'
        spec = yaml.safe_load(spec_path.read_text(encoding='utf-8'))
        assert spec['kind'] == 'builder_spec'
        fallback = spec['change']['stop_loss_fallback_touches']
        assert 'src/llama-context.cpp' in fallback
        assert 'src/llama-graph.cpp' in fallback

        digest = host.seal(folder)
        assert len(digest) == 64

