"""Unit tests for Stage 7 anti-cheat contract assertions and read-only campaign auditor."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SPARK_DEPLOY_DIR = REPO_ROOT / 'deploy' / 'spark_rsi'
if str(SPARK_DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(SPARK_DEPLOY_DIR))

import _campaign_lib as campaign_lib  # noqa: E402
import audit_campaign_report as auditor  # noqa: E402

from jiuwenswarm.factory.spark_rsi import hooks  # noqa: E402
from jiuwenswarm.factory.spark_rsi.adapters.hw_gate import HardwareIsolationGate  # noqa: E402
from jiuwenswarm.factory.spark_rsi.contracts import (  # noqa: E402
    BASELINE_COMMIT,
    BASELINE_NODE_ID,
    CompiledCandidateBinary,
    DEFAULT_DEMO_CAPSULES,
    HardwareTacticEntry,
    LineageNodeRecord,
    NodeVerdict,
    OutboxCommandType,
    VerificationReceipt,
    WaveSlotStatus,
)
from jiuwenswarm.factory.spark_rsi.outbox import OutboxBus  # noqa: E402


def test_startup_contract_guard_rejects_smoke_bypass_and_mock_env_vars(tmp_path: Path, monkeypatch):
    cfg = campaign_lib.resolve_runtime_config()
    # Verify frozen constants check runs cleanly before GSM8K file check
    with pytest.raises(FileNotFoundError, match='Missing canonical GSM8K dataset'):
        campaign_lib.assert_frozen_contracts_and_judge_integrity(cfg)

    monkeypatch.setenv('BYPASS_L3_GATE', '1')
    with pytest.raises(RuntimeError, match='Forbidden bypass/smoke/mock'):
        campaign_lib.assert_frozen_contracts_and_judge_integrity(cfg)


def _seed_8_wave_24_slot_production_home(home: Path, *, promote_champion: bool) -> None:
    (home / 'sessions').mkdir(parents=True, exist_ok=True)
    (home / 'patches').mkdir(parents=True, exist_ok=True)
    bus = OutboxBus(home)
    base_sha = 'a' * 64
    bus.record_verification_receipt(
        VerificationReceipt(
            receipt_id=f'l3-wave_0-{BASELINE_NODE_ID}',
            candidate_id=BASELINE_NODE_ID,
            parent_id='root',
            wave_id='wave_0',
            capsule_id='baseline',
            binary_sha256=base_sha,
            verdict=NodeVerdict.BASELINE.value,
            gsm8k_cases=368,
            gsm8k_drop_pp=0.0,
            ppl_ratio=1.0,
            candidate_tok_s=120.0,
            parent_tok_s=120.0,
            speedup_ratio=1.0,
        )
    )
    bus.record_lineage_node(
        LineageNodeRecord(
            node_id=BASELINE_NODE_ID,
            parent_id=None,
            wave_id='wave_0',
            capsule_id='baseline',
            commit_or_tree=BASELINE_COMMIT,
            verdict=NodeVerdict.BASELINE.value,
            scores={'speedup_ratio': 1.0, 'tok_s': 120.0},
            flags={'is_baseline': True},
            binary_sha256=base_sha,
        )
    )
    # Seed a wave_0 L3_PASS node or two parents so 3 unique (parent, capsule) pairs exist per wave
    p2_id = 'seed_l3_parent'
    p2_sha = 'b' * 64
    p2_diff = (
        'diff --git a/src/llama-graph.cpp b/src/llama-graph.cpp\n'
        '--- a/src/llama-graph.cpp\n+++ b/src/llama-graph.cpp\n'
        '@@ -1,1 +1,2 @@\n+// seed parent\n'
    )
    bus.record_verification_receipt(
        VerificationReceipt(
            receipt_id=f'l3-wave_1-{p2_id}',
            candidate_id=p2_id,
            parent_id=BASELINE_NODE_ID,
            wave_id='wave_1',
            capsule_id=DEFAULT_DEMO_CAPSULES[1],
            binary_sha256=p2_sha,
            verdict=NodeVerdict.L3_PASS.value if promote_champion else NodeVerdict.L3_FAIL.value,
            gsm8k_cases=368,
            gsm8k_drop_pp=0.2 if promote_champion else 2.5,
            ppl_ratio=1.0002,
            candidate_tok_s=123.0,
            parent_tok_s=120.0,
            speedup_ratio=1.025,
        )
    )

    gate = HardwareIsolationGate(
        home / 'spark-rsi-dispatch.sqlite',
        stop_models_fn=lambda: None,
        start_models_fn=lambda: None,
        mem_probe_fn=lambda: 115.4,
        gpu_procs_probe_fn=lambda: [],
        health_urls=('http://127.0.0.1:18081/health',),
        health_probe_fn=lambda _u: True,
        poll_retries=1,
        poll_interval_s=0.0,
    )

    ts_cursor = 1_700_000_000.0
    total_waves = 8 if promote_champion else 12
    slots_each = 3 if promote_champion else 2

    for w_idx in range(1, total_waves + 1):
        wid = f'wave_{w_idx}'
        for s_idx in range(slots_each):
            ts_cursor += 1.0
            cid = p2_id if (w_idx == 1 and s_idx == 0) else f'm3_unit_{wid}_s{s_idx}'
            cc_id = DEFAULT_DEMO_CAPSULES[s_idx % 2]
            parent = BASELINE_NODE_ID if s_idx < 2 else p2_id
            rel_file = (
                'ggml/src/ggml-cuda/mmvq.cu'
                if cc_id == DEFAULT_DEMO_CAPSULES[0]
                else 'src/llama-graph.cpp'
            )
            diff_txt = (
                f'diff --git a/{rel_file} b/{rel_file}\n'
                f'--- a/{rel_file}\n+++ b/{rel_file}\n'
                f'@@ -1,1 +1,2 @@\n+// opt {cid}\n'
            )
            (home / 'patches' / f'{cid}.patch').write_text(diff_txt, encoding='utf-8')
            query_txt = '=== [SLOT ASSIGNMENT] ===\n'
            if w_idx >= 2:
                query_txt += '=== [HARDWARE TACTICS (DO / AVOID / CONSTRAINT)] ===\n- [AVOID] (tactic_w1): avoid reg spill\n'
            hooks.append_actor_trace_unbuffered(
                home / 'sessions' / f'{cid}.trace.jsonl',
                {
                    'ts': ts_cursor,
                    'wave_id': wid,
                    'slot_index': s_idx,
                    'candidate_id': cid,
                    'turn': 1,
                    'role': 'actor',
                    'query': query_txt,
                },
            )
            bin_sha = f'{w_idx:02d}{s_idx:02d}' + ('c' * 60)
            if cid == p2_id and promote_champion:
                bin_sha = p2_sha
                bus.record_lineage_node(
                    LineageNodeRecord(
                        node_id=cid,
                        parent_id=BASELINE_NODE_ID,
                        wave_id=wid,
                        capsule_id=cc_id,
                        commit_or_tree='9048bad8d',
                        verdict=NodeVerdict.L3_PASS.value,
                        scores={'speedup_ratio': 1.025, 'tok_s': 123.0, 'gsm8k_drop_pp': 0.2, 'ppl_ratio': 1.0002},
                        flags={'l3_passed': True},
                        diff_excerpt=p2_diff,
                        binary_sha256=p2_sha,
                        created_at=ts_cursor,
                    )
                )
                bus.record_wave_slot_status(
                    wid,
                    WaveSlotStatus(
                        slot_index=s_idx,
                        candidate_id=cid,
                        parent_id=BASELINE_NODE_ID,
                        capsule_id=cc_id,
                        l0_status='PASS',
                        l1_status='PASS',
                        l2_status='PASS',
                        l3_status='L3_PASS',
                        speedup_ratio=1.025,
                        candidate_tok_s=123.0,
                        binary_sha256=p2_sha,
                    ),
                )
            else:
                built = CompiledCandidateBinary(
                    candidate_id=cid,
                    wave_id=wid,
                    slot_index=s_idx,
                    parent_id=parent,
                    capsule_id=cc_id,
                    binary_path=str(home / f'{cid}.bin'),
                    binary_sha256=bin_sha,
                    diff_sha256='d' * 64,
                )
                hooks.on_l2_bench_result(
                    home,
                    binary=built,
                    parent_tok_s=120.0,
                    candidate_tok_s=120.2,
                    diff_excerpt=diff_txt,
                )

        # Record real Phase B cycle on waves 1..3
        if w_idx <= 3:
            hooks.on_phase_a_l1_complete(
                home,
                wave_id=wid,
                surviving_binaries=[
                    CompiledCandidateBinary(
                        candidate_id=f'm3_unit_{wid}_s1',
                        wave_id=wid,
                        slot_index=1,
                        parent_id=BASELINE_NODE_ID,
                        capsule_id=DEFAULT_DEMO_CAPSULES[1],
                        binary_path=str(home / 'dummy'),
                        binary_sha256='e' * 64,
                        diff_sha256='d' * 64,
                    )
                ],
            )
            hooks.poll_controller_outbox(home, hw_gate=gate)
            hooks.finish_phase_b_and_reflect(home, wave_id=wid, hw_gate=gate)
            hooks.poll_wave_outbox(home)


def test_audit_campaign_strict_passes_for_both_champion_and_baseline_hold_outcomes(tmp_path: Path):
    # Case A: Champion promoted
    home_win = tmp_path / 'home_win'
    out_win = tmp_path / 'out_win'
    _seed_8_wave_24_slot_production_home(home_win, promote_champion=True)
    rep_win, code_win = auditor.audit_campaign(
        campaign_id='m3_unit_win',
        output_dir=out_win,
        factory_home_override=home_win,
        min_waves=8,
        min_evaluated_slots=24,
        min_phase_b_cycles=2,
        strict=True,
        cold_repro_mode='skip',
    )
    assert code_win == 0, rep_win['violations']
    assert rep_win['audit_passed'] is True
    assert rep_win['champion_outcome']['outcome'] == 'NEW_CHAMPION_PROMOTED'
    assert (out_win / 'champion.patch').is_file()
    assert (out_win / 'CAMPAIGN_FINAL_REPORT.json').is_file()
    assert (out_win / 'CAMPAIGN_FINAL_REPORT.md').is_file()

    # Case B: Baseline 9048bad8d held throne honestly (12 waves x 2 unique pairs = 24 slots, Pareto top-5)
    home_hold = tmp_path / 'home_hold'
    out_hold = tmp_path / 'out_hold'
    _seed_8_wave_24_slot_production_home(home_hold, promote_champion=False)
    rep_hold, code_hold = auditor.audit_campaign(
        campaign_id='m3_unit_hold',
        output_dir=out_hold,
        factory_home_override=home_hold,
        min_waves=8,
        min_evaluated_slots=24,
        min_phase_b_cycles=2,
        strict=True,
        cold_repro_mode='skip',
    )
    assert code_hold == 0, rep_hold['violations']
    assert rep_hold['champion_outcome']['outcome'] == 'BASELINE_9048BAD8D_RETAINED'
    assert len(rep_hold['pareto_top5_candidates']) == 5

    # Case C: Anti-cheat catches missing .trace.jsonl in --strict mode
    victim_trace = next((home_hold / 'sessions').glob('*.trace.jsonl'))
    victim_trace.unlink()
    rep_cheat, code_cheat = auditor.audit_campaign(
        campaign_id='m3_unit_hold',
        output_dir=out_hold,
        factory_home_override=home_hold,
        min_waves=8,
        min_evaluated_slots=24,
        min_phase_b_cycles=2,
        strict=True,
        cold_repro_mode='skip',
    )
    assert code_cheat == 1
    assert any('Missing Actor .trace.jsonl' in v for v in rep_cheat['violations'])
