"""Step 1 regression suite: P0/P1 locks, leases, idempotent --resume, downstream feeds, and gain conservation."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import pytest

from jiuwenswarm.factory import cc_scorecard, scheduler, tactics_ledger, taskgraph
from jiuwenswarm.factory.store import ScopeDenied, ScopedStore, Store
from jiuwenswarm.factory.spark_rsi import hooks
from jiuwenswarm.factory.spark_rsi.adapters.hw_gate import HardwareIsolationGate, hard_stop_and_reclaim
from jiuwenswarm.factory.spark_rsi.adapters.m2_store import (
    persist_tactic_entries,
    record_capsule_wave_dispatch,
)
from jiuwenswarm.factory.spark_rsi.attribution import compute_gain_breakdown
from jiuwenswarm.factory.spark_rsi.blackboard import BlackboardProjector
from jiuwenswarm.factory.spark_rsi.contracts import (
    ALL_SPARK_RSI_OBS_KINDS,
    BASELINE_COMMIT,
    BASELINE_NODE_ID,
    DEFAULT_DEMO_CAPSULES,
    FailureDiagnosticRecord,
    HardwareTacticEntry,
    LineageNodeRecord,
    NodeVerdict,
    OutboxCommandType,
    TARGET_PROFILE_SPARK,
    TacticPolarity,
    VerificationReceipt,
)
from jiuwenswarm.factory.spark_rsi.outbox import OutboxBus


def test_p0_1_scheduler_next_work_inside_store_transaction_zero_deadlock(tmp_path: Path, monkeypatch):
    """P0-1: Calling scheduler.next_work(store, tid) inside with store._transaction() MUST NOT self-deadlock."""
    home = tmp_path / 'home_p0_1'
    monkeypatch.setenv('SPARK_RSI_ENABLED', '1')

    with Store(home) as store:
        tid = 'task-p0-1-no-deadlock'
        store.create_task({'task_id': tid, 'objective': 'Verify zero self-deadlock'})

    # Publish a pending PLAN_PATCH outbox command so poll_scheduler_outbox would write if invoked
    bus = OutboxBus(home)
    bus.publish(
        idem_key='plan-patch-during-tx',
        issuer='UI_COCKPIT_RSI_TAB',
        cmd_type=OutboxCommandType.PLAN_PATCH,
        payload={'active_capsules': [DEFAULT_DEMO_CAPSULES[0]], 'reason': 'tx check'},
    )

    with Store(home) as store:
        with store._transaction():
            # Both direct next_work and explicit maybe_on_scheduler_checkpoint inside active tx must return immediately
            hooks.maybe_on_scheduler_checkpoint(store, tid)
            work = scheduler.next_work(store, tid)
            assert work['task_id'] == tid

        # Outside transaction, checkpoint safely consumes the pending outbox command
        hooks.maybe_on_scheduler_checkpoint(store, tid)

    acks = bus.list_acks()
    assert len(acks) == 1
    assert acks[0].status == 'APPLIED'


def test_p0_2_hw_gate_idempotent_reacquire_fk_safe_and_preserves_non_rsi_jobs(tmp_path: Path):
    """P0-2: Re-acquiring the same job_id under PRAGMA foreign_keys=ON raises zero FK errors and filters rsi-phase-b-%."""
    dispatch_db = tmp_path / 'spark-rsi-dispatch.sqlite'
    gate = HardwareIsolationGate(
        dispatch_db,
        stop_models_fn=lambda: None,
        start_models_fn=lambda: None,
        mem_probe_fn=lambda: 115.0,
        gpu_procs_probe_fn=lambda: [],
        health_urls=('http://127.0.0.1:18081/health',),
        health_probe_fn=lambda _u: True,
        poll_retries=1,
        poll_interval_s=0.0,
    )

    # First acquisition inserts job + gpu_lease
    c1 = gate.enter_phase_b(campaign_id='camp_fk', wave_id='wave_1', eval_pgid=12345)
    assert c1.passed is True
    assert c1.lease is not None

    # Second idempotent re-acquisition of the EXACT SAME (campaign_id, wave_id) -> same job_id while gpu_lease exists!
    c2 = gate.enter_phase_b(campaign_id='camp_fk', wave_id='wave_1', eval_pgid=12346)
    assert c2.passed is True
    assert c2.lease is not None
    assert c2.lease.pgid == 12346

    # Seed a non-RSI job in the same SQLite DB to verify WHERE job_id LIKE 'rsi-phase-b-%' isolation
    with sqlite3.connect(dispatch_db) as conn:
        conn.execute('PRAGMA foreign_keys=ON')
        conn.execute(
            "INSERT INTO jobs (job_id, campaign_id, wave_id, target_profile, model_id, priority, payload, "
            "required_gpus, state, assigned_target, assigned_gpus, receipt, error, "
            "created_at, updated_at, leased_at, started_at, finished_at) "
            "VALUES ('lab-job-non-rsi-1', 'm2_camp', 'w1', 'spark-gb10', 'granite', 10, '{}', "
            "1, 'running', 'spark-gb10', '[\"1\"]', NULL, NULL, 'now', 'now', 'now', 'now', NULL)"
        )
        conn.execute("INSERT INTO gpu_leases (target_id, gpu_id, job_id) VALUES ('spark-gb10', '1', 'lab-job-non-rsi-1')")

    ok_restore, _ = gate.restore_phase_a()
    assert ok_restore is True

    # Non-RSI job and its lease MUST remain untouched!
    with sqlite3.connect(dispatch_db) as conn:
        non_rsi_state = conn.execute("SELECT state FROM jobs WHERE job_id='lab-job-non-rsi-1'").fetchone()[0]
        non_rsi_lease = conn.execute("SELECT COUNT(*) FROM gpu_leases WHERE job_id='lab-job-non-rsi-1'").fetchone()[0]
        assert non_rsi_state == 'running'
        assert non_rsi_lease == 1

    # Re-enter Phase B and run hard_stop_and_reclaim -> must also leave non-RSI job untouched
    gate.enter_phase_b(campaign_id='camp_fk', wave_id='wave_2', eval_pgid=None)
    reclaim = hard_stop_and_reclaim(dispatch_db)
    assert reclaim['released_jobs'] == ['rsi-phase-b-camp_fk-wave_2']
    with sqlite3.connect(dispatch_db) as conn:
        non_rsi_state_after = conn.execute("SELECT state FROM jobs WHERE job_id='lab-job-non-rsi-1'").fetchone()[0]
        assert non_rsi_state_after == 'running'


def test_p1_6_and_p2_8_midwave_resume_idempotency_and_scoped_store_security(tmp_path: Path):
    """P1-6 & P2-8: Mid-wave --resume duplicate diag/receipt/node writes never fail UNIQUE PK, and ScopedStore blocks rsi_*."""
    home = tmp_path / 'home_resume'
    with Store(home) as st:
        st.create_task({'task_id': 'spark_rsi_control', 'objective': 'Resume & security test'})
        scoped = ScopedStore(st, 'spark_rsi_control', readable=set())
        for reserved_kind in (*ALL_SPARK_RSI_OBS_KINDS, 'tactic_record'):
            with pytest.raises(ScopeDenied):
                scoped.append_observation(
                    'spark_rsi_control',
                    {
                        'obs_id': f'forged_{reserved_kind}',
                        'kind': reserved_kind,
                        'values': {'cmd_seq': 999},
                        'limitations': 'forged',
                    },
                )

    bus = OutboxBus(home)
    d1 = FailureDiagnosticRecord(
        diag_id='diag-wave_2-s0-l1-build',
        wave_id='wave_2',
        slot_index=0,
        parent_id=BASELINE_NODE_ID,
        capsule_id=DEFAULT_DEMO_CAPSULES[0],
        candidate_id='cand_w2_s0',
        stage='L1_BUILD_FAIL',
        error_summary='attempt 1 build error',
        created_at=1000.0,
    )
    # Exact replay -> idempotent no-op
    bus.record_failure_diagnostic(d1)
    bus.record_failure_diagnostic(d1)
    # Modified payload on mid-wave --resume -> monotonic :r2 suffix without IntegrityError
    d1_resumed = FailureDiagnosticRecord(
        diag_id='diag-wave_2-s0-l1-build',
        wave_id='wave_2',
        slot_index=0,
        parent_id=BASELINE_NODE_ID,
        capsule_id=DEFAULT_DEMO_CAPSULES[0],
        candidate_id='cand_w2_s0',
        stage='L1_BUILD_FAIL',
        error_summary='attempt 2 resumed build error',
        created_at=1010.0,
    )
    bus.record_failure_diagnostic(d1_resumed)

    r1 = VerificationReceipt(
        receipt_id='l3-wave_2-cand_w2_s0',
        candidate_id='cand_w2_s0',
        parent_id=BASELINE_NODE_ID,
        wave_id='wave_2',
        capsule_id=DEFAULT_DEMO_CAPSULES[0],
        binary_sha256='a' * 64,
        verdict=NodeVerdict.L3_PASS.value,
        gsm8k_cases=368,
        gsm8k_drop_pp=0.0,
        ppl_ratio=1.0,
        candidate_tok_s=140.0,
        parent_tok_s=135.0,
        speedup_ratio=140.0 / 135.0,
        gsm8k_accuracy=82.61,
        ppl=6.42,
        receipt_sha256='f' * 64,
        created_at=1020.0,
    )
    bus.record_verification_receipt(r1)
    bus.record_verification_receipt(r1)
    r1_resumed = VerificationReceipt(
        receipt_id='l3-wave_2-cand_w2_s0',
        candidate_id='cand_w2_s0',
        parent_id=BASELINE_NODE_ID,
        wave_id='wave_2',
        capsule_id=DEFAULT_DEMO_CAPSULES[0],
        binary_sha256='b' * 64,
        verdict=NodeVerdict.L3_PASS.value,
        gsm8k_cases=368,
        gsm8k_drop_pp=0.27,
        ppl_ratio=1.001,
        candidate_tok_s=141.5,
        parent_tok_s=135.0,
        speedup_ratio=141.5 / 135.0,
        gsm8k_accuracy=82.34,
        ppl=6.43,
        receipt_sha256='e' * 64,
        created_at=1030.0,
    )
    bus.record_verification_receipt(r1_resumed)

    snap = BlackboardProjector(home).project()
    assert len(snap.receipts) == 1
    assert snap.receipts[0]['candidate_tok_s'] == 141.5
    assert snap.receipts[0]['receipt_sha256'] == 'e' * 64


def test_p1_4_and_p1_5_downstream_tactics_ledger_and_cc_scorecard_certification(tmp_path: Path):
    """P1-4 & P1-5: tactics_ledger keeps polarity/capsule_id/evidence_node_ids and cc_scorecard verifies & certifies 100%."""
    home = tmp_path / 'home_feeds'
    bus = OutboxBus(home)
    bus.record_lineage_node(
        LineageNodeRecord(
            node_id=BASELINE_NODE_ID,
            parent_id=None,
            wave_id='wave_0',
            capsule_id='baseline',
            commit_or_tree=BASELINE_COMMIT,
            verdict=NodeVerdict.BASELINE.value,
            scores={'speedup_ratio': 1.0, 'tok_s': 135.0},
        )
    )

    saved = persist_tactic_entries(
        home,
        [
            HardwareTacticEntry(
                tactic_id='tactic-constraint-1',
                polarity=TacticPolarity.CONSTRAINT.value,
                capsule_id=DEFAULT_DEMO_CAPSULES[0],
                hypothesis='shared mem bank conflict bound',
                lesson='Keep smem tile <= 32KB per block on SM121',
                evidence_node_ids=(BASELINE_NODE_ID,),
                outcome='gate_failed',
                measured_tok_s=141.75,
            )
        ],
    )
    assert saved[0]['polarity'] == 'CONSTRAINT'
    assert saved[0]['capsule_id'] == DEFAULT_DEMO_CAPSULES[0]
    assert saved[0]['evidence_node_ids'] == [BASELINE_NODE_ID]
    assert saved[0]['model_id'] == 'granite-4.0-h-tiny-Q4_K_M'
    assert saved[0]['base_commit'] == BASELINE_COMMIT
    assert math.isclose(saved[0]['decode_gain_pct'], 5.0, rel_tol=1e-4)

    # Readback via BlackboardProjector must preserve CONSTRAINT instead of mis-inferring AVOID
    snap = BlackboardProjector(home).project()
    assert snap.block4_knowledge['tactics'][0]['polarity'] == 'CONSTRAINT'

    # Record CC wave dispatch and verify cc_scorecard.verified_receipts & certified_receipts return 100%
    record_capsule_wave_dispatch(
        home,
        dispatch_id='disp-cand_w1_s0',
        wave_id='wave_1',
        wave_number=1,
        capsule_id=DEFAULT_DEMO_CAPSULES[0],
        node_id='cand_w1_s0',
        build_passed=True,
        parity_passed=True,
        control_tok_s=135.0,
        candidate_tok_s=142.0,
        gpu_minutes=3.5,
    )
    with Store(home) as st:
        tactics_by_model = tactics_ledger.list_tactics(
            st,
            target_profile=TARGET_PROFILE_SPARK,
            model_id='granite-4.0-h-tiny-Q4_K_M',
            include_defaults=False,
        )
        assert len(tactics_by_model) == 1
        verified = cc_scorecard.verified_receipts(st, TARGET_PROFILE_SPARK, 'wave_1')
        certified = cc_scorecard.certified_receipts(st, TARGET_PROFILE_SPARK)
        assert len(verified) == 1
        assert len(certified) == 1
        assert certified[0]['candidate_tok_s'] == 142.0


def test_compute_gain_breakdown_strict_additive_and_multiplicative_conservation():
    """Step 1 Task 5 & 7: Verify additive & multiplicative conservation across all 3 scenarios."""
    base = LineageNodeRecord(
        node_id=BASELINE_NODE_ID,
        parent_id=None,
        wave_id='wave_0',
        capsule_id='baseline',
        commit_or_tree=BASELINE_COMMIT,
        verdict=NodeVerdict.BASELINE.value,
        scores={'tok_s': 134.94, 'speedup_ratio': 1.0, 'tpot_ms': 7.41},
        created_at=100.0,
    )

    # Scenario A: Multi-hop positive gains across both capsules
    hop1 = LineageNodeRecord(
        node_id='w1_s0',
        parent_id=BASELINE_NODE_ID,
        wave_id='wave_1',
        capsule_id=DEFAULT_DEMO_CAPSULES[0],
        commit_or_tree='1111111',
        verdict=NodeVerdict.L3_PASS.value,
        scores={'tok_s': 139.20, 'speedup_ratio': 139.20 / 134.94, 'tpot_ms': 7.18},
        created_at=200.0,
    )
    hop2 = LineageNodeRecord(
        node_id='w3_s1',
        parent_id='w1_s0',
        wave_id='wave_3',
        capsule_id=DEFAULT_DEMO_CAPSULES[1],
        commit_or_tree='2222222',
        verdict=NodeVerdict.L3_PASS.value,
        scores={'tok_s': 143.16, 'speedup_ratio': 143.16 / 134.94, 'tpot_ms': 6.98},
        created_at=300.0,
    )
    bd_pos = compute_gain_breakdown([base, hop1, hop2])
    assert bd_pos['conservation_ok'] is True
    assert bd_pos['is_baseline_hold'] is False
    assert len(bd_pos['steps']) == 2
    assert math.isclose(
        sum(s['delta_tok_s'] for s in bd_pos['steps']),
        143.16 - 134.94,
        rel_tol=1e-12,
    )
    assert math.isclose(
        math.prod(s['step_ratio'] for s in bd_pos['steps']),
        143.16 / 134.94,
        rel_tol=1e-12,
    )
    assert math.isclose(sum(s['share_pct'] for s in bd_pos['steps']), 100.0, rel_tol=1e-9)
    assert math.isclose(
        sum(c['winning_path_delta_tok_s'] for c in bd_pos['capsule_rollup']),
        143.16 - 134.94,
        rel_tol=1e-12,
    )

    # Scenario B: Exploratory regression dip (139.20 -> 137.50, Delta F_2 < 0) followed by reversal to 145.80
    dip_node = LineageNodeRecord(
        node_id='w2_dip',
        parent_id='w1_s0',
        wave_id='wave_2',
        capsule_id=DEFAULT_DEMO_CAPSULES[1],
        commit_or_tree='3333333',
        verdict=NodeVerdict.L3_PASS.value,
        scores={'tok_s': 137.50, 'speedup_ratio': 137.50 / 134.94},
        created_at=250.0,
    )
    rev_champ = LineageNodeRecord(
        node_id='w4_champ',
        parent_id='w2_dip',
        wave_id='wave_4',
        capsule_id=DEFAULT_DEMO_CAPSULES[0],
        commit_or_tree='4444444',
        verdict=NodeVerdict.L3_PASS.value,
        scores={'tok_s': 145.80, 'speedup_ratio': 145.80 / 134.94},
        created_at=400.0,
    )
    bd_dip = compute_gain_breakdown([base, hop1, dip_node, rev_champ])
    assert bd_dip['conservation_ok'] is True
    assert bd_dip['target_node_id'] == 'w4_champ'
    assert len(bd_dip['steps']) == 3
    assert bd_dip['steps'][1]['delta_tok_s'] < 0
    assert bd_dip['steps'][1]['is_regression_step'] is True
    assert bd_dip['steps'][1]['share_pct'] < 0  # Negative dip share NOT clamped or hidden!
    assert math.isclose(
        sum(s['delta_tok_s'] for s in bd_dip['steps']),
        145.80 - 134.94,
        rel_tol=1e-12,
    )
    assert math.isclose(
        math.prod(s['step_ratio'] for s in bd_dip['steps']),
        145.80 / 134.94,
        rel_tol=1e-12,
    )
    assert math.isclose(sum(s['share_pct'] for s in bd_dip['steps']), 100.0, rel_tol=1e-9)

    # Scenario C: Baseline hold (no L3_PASS beats baseline)
    pruned_cand = LineageNodeRecord(
        node_id='w1_pruned',
        parent_id=BASELINE_NODE_ID,
        wave_id='wave_1',
        capsule_id=DEFAULT_DEMO_CAPSULES[0],
        commit_or_tree='5555555',
        verdict=NodeVerdict.PRUNED.value,
        scores={'tok_s': 130.0, 'speedup_ratio': 130.0 / 134.94},
        flags={'l2_pruned': True},
        created_at=150.0,
    )
    bd_hold = compute_gain_breakdown([base, pruned_cand])
    assert bd_hold['conservation_ok'] is True
    assert bd_hold['is_baseline_hold'] is True
    assert bd_hold['target_node_id'] == BASELINE_NODE_ID
    assert bd_hold['steps'] == []
    assert bd_hold['total_delta_tok_s'] == 0.0
    assert bd_hold['total_speedup_ratio'] == 1.0
