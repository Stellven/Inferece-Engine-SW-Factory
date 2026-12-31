"""Unit tests for M3 Spark RSI contracts, strict score/flag type safety, and Outbox WAL bus."""
from __future__ import annotations

from pathlib import Path
import pytest

from jiuwenswarm.factory.store import Store
from jiuwenswarm.factory.spark_rsi.contracts import (
    ACTIVE_GPU_PROCS_REQUIRED,
    BASELINE_COMMIT,
    DEFAULT_LAMBDA,
    L0_MAX_RETRIES,
    L0_NGRAM_THRESHOLD,
    L1_CU_FAIL_STOPLOSS,
    L1_STDERR_MAX_BYTES,
    L2_MIN_SPEEDUP,
    L3_MAX_DROP_PP,
    L3_MIN_GSM8K,
    LineageNodeRecord,
    MEM_AVAILABLE_MIN_GIB,
    NodeVerdict,
    OutboxAckStatus,
    OutboxCommandType,
    STAGNATION_WAVES,
)
from jiuwenswarm.factory.spark_rsi.outbox import OutboxBus


def test_frozen_constants_and_command_enums_match_plan():
    assert BASELINE_COMMIT == '9048bad8d'
    assert MEM_AVAILABLE_MIN_GIB == 108.0
    assert ACTIVE_GPU_PROCS_REQUIRED == 0
    assert L0_NGRAM_THRESHOLD == 0.80
    assert L0_MAX_RETRIES == 2
    assert L1_STDERR_MAX_BYTES == 1536
    assert L1_CU_FAIL_STOPLOSS == 3
    assert L2_MIN_SPEEDUP == 1.005
    assert L3_MIN_GSM8K == 368
    assert L3_MAX_DROP_PP == 1.0
    assert STAGNATION_WAVES == 2
    assert DEFAULT_LAMBDA == 20.0
    assert {c.value for c in OutboxCommandType} == {
        'PHASE_SWITCH',
        'CASCADE_PRUNE',
        'STOP_LOSS_FALLBACK',
        'TACTIC_WRITE',
        'PLAN_PATCH',
        'HARD_STOP',
    }


@pytest.mark.parametrize('bad_bool', [True, False])
def test_lineage_node_record_rejects_booleans_in_scores(bad_bool: bool):
    with pytest.raises(TypeError, match='Boolean value'):
        LineageNodeRecord(
            node_id='node_bad',
            parent_id='baseline_9048bad8d',
            wave_id='wave_1',
            capsule_id='backend.build_cuda_decode_optimizer',
            commit_or_tree='9048bad8d',
            verdict=NodeVerdict.L3_PASS.value,
            scores={'speedup_ratio': 1.04, 'parity_ok': bad_bool},  # type: ignore[dict-item]
            flags={'parity_ok': True},
        )


def test_lineage_node_record_splits_scores_and_flags_cleanly():
    rec = LineageNodeRecord(
        node_id='node_good',
        parent_id='baseline_9048bad8d',
        wave_id='wave_1',
        capsule_id='backend.build_quantized_matmul_kernel',
        commit_or_tree='abc1234',
        verdict=NodeVerdict.L3_PASS.value,
        scores={'speedup_ratio': 1.032, 'tok_s': 48.5},
        flags={'l3_verified': True, 'fallback_cpp': False},
        trial_count=2,
    )
    assert rec.scores == {'speedup_ratio': 1.032, 'tok_s': 48.5}
    assert rec.flags == {'l3_verified': True, 'fallback_cpp': False}

    with pytest.raises(TypeError, match='Non-boolean value'):
        LineageNodeRecord(
            node_id='node_bad_flag',
            parent_id='baseline_9048bad8d',
            wave_id='wave_1',
            capsule_id='backend.build_quantized_matmul_kernel',
            commit_or_tree='abc1234',
            verdict=NodeVerdict.L3_PASS.value,
            scores={'speedup_ratio': 1.01},
            flags={'not_a_bool': 1},  # type: ignore[dict-item]
        )


def test_outbox_bus_coexists_with_m2_store_immutability_triggers(tmp_path: Path):
    # Initialize real M2 Store first so observations UPDATE/DELETE triggers are active
    with Store(tmp_path) as store:
        store.create_task({'task_id': 'spark_rsi_control', 'objective': 'M3 Spark RSI test'})

    bus = OutboxBus(tmp_path)

    # Unauthorized issuer rejected
    with pytest.raises(ValueError, match='Unauthorized Outbox issuer'):
        bus.publish(
            idem_key='bad-1',
            issuer='UNTRUSTED_CALLER',
            cmd_type=OutboxCommandType.HARD_STOP,
            payload={},
        )

    # Monotonic cmd_seq & idem_key idempotency
    c1 = bus.publish(
        idem_key='wave1-switch-b',
        issuer='PY_WAVE_EXECUTOR',
        cmd_type=OutboxCommandType.PHASE_SWITCH,
        payload={'to': 'PHASE_B', 'surviving_binaries': 2},
        ttl_s=120.0,
        issued_at=1000.0,
    )
    c1_dup = bus.publish(
        idem_key='wave1-switch-b',
        issuer='PY_WAVE_EXECUTOR',
        cmd_type=OutboxCommandType.PHASE_SWITCH,
        payload={'to': 'PHASE_B', 'surviving_binaries': 2},
        ttl_s=120.0,
        issued_at=1005.0,
    )
    assert c1.cmd_seq == 1
    assert c1_dup.cmd_seq == 1

    # Conflicting payload on same idem_key must fail
    with pytest.raises(ValueError, match='Conflicting OutboxCommand payload'):
        bus.publish(
            idem_key='wave1-switch-b',
            issuer='PY_WAVE_EXECUTOR',
            cmd_type=OutboxCommandType.PHASE_SWITCH,
            payload={'to': 'PHASE_A'},
        )

    # Second command with short TTL
    c2 = bus.publish(
        idem_key='stale-plan-patch',
        issuer='UI_COCKPIT_RSI_TAB',
        cmd_type=OutboxCommandType.PLAN_PATCH,
        payload={'capsule_id': 'backend.build_cuda_decode_optimizer'},
        ttl_s=10.0,
        issued_at=1000.0,
    )
    c3 = bus.publish(
        idem_key='live-stoploss',
        issuer='PY_BUILDER_L1',
        cmd_type=OutboxCommandType.STOP_LOSS_FALLBACK,
        payload={'capsule_id': 'backend.build_quantized_matmul_kernel', 'cu_failures': 3},
        ttl_s=300.0,
        issued_at=1000.0,
    )
    assert (c2.cmd_seq, c3.cmd_seq) == (2, 3)

    # Poll at t=1050: c2 (expires at 1010) auto-expires to EXPIRED; c1 and c3 remain live
    sched_pending = bus.poll_unacked(
        consumer='PY_SCHEDULER',
        cmd_types=[OutboxCommandType.PLAN_PATCH, OutboxCommandType.STOP_LOSS_FALLBACK],
        now_ts=1050.0,
    )
    assert [c.cmd_seq for c in sched_pending] == [3]

    acks = bus.list_acks()
    assert any(a.cmd_seq == 2 and a.status == OutboxAckStatus.EXPIRED.value for a in acks)

    # ACK c3 idempotently
    ack3 = bus.ack(c3, consumer='PY_SCHEDULER', status=OutboxAckStatus.APPLIED, detail='narrowed to .cpp')
    ack3_dup = bus.ack(c3, consumer='PY_SCHEDULER', status=OutboxAckStatus.APPLIED, detail='narrowed to .cpp')
    assert ack3.cmd_seq == 3
    assert ack3_dup.acked_at == ack3.acked_at
    assert bus.poll_unacked(
        consumer='PY_SCHEDULER',
        cmd_types=[OutboxCommandType.STOP_LOSS_FALLBACK],
        now_ts=1051.0,
    ) == []
