"""Unit tests for PY_BLACKBOARD_PROJECTOR read-only mode, cold-start F15, <=8KB card, and 4-6K prompt budget."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from jiuwenswarm.factory.spark_rsi.blackboard import BlackboardProjector
from jiuwenswarm.factory.spark_rsi.contracts import (
    BASELINE_COMMIT,
    BASELINE_NODE_ID,
    FailureDiagnosticRecord,
    HardwareTacticEntry,
    LineageNodeRecord,
    NodeVerdict,
    OutboxAckStatus,
    OutboxCommandType,
    PROMPT_CHAR_BUDGET_MAX,
    TacticPolarity,
    WAVE_ATTRIBUTION_MAX_BYTES,
    WORKER_LOG_TAIL_MAX_BYTES,
    WORKER_LOG_TAIL_MAX_LINES,
    WaveSlotStatus,
)
from jiuwenswarm.factory.spark_rsi.outbox import OutboxBus
from jiuwenswarm.factory.spark_rsi.prompt_assembler import assemble_prompt_context
from jiuwenswarm.factory.spark_rsi.selector import select_wave_slots


def test_cold_start_projection_creates_zero_sqlite_files_and_zero_mocks(tmp_path: Path):
    empty_home = tmp_path / 'cold_home'
    empty_home.mkdir()

    proj = BlackboardProjector(empty_home)
    snap = proj.project()

    assert not (empty_home / 'factory.sqlite').exists()
    assert not (empty_home / 'spark-rsi-dispatch.sqlite').exists()
    assert not (empty_home / 'lab-dispatch.sqlite').exists()
    assert snap.block1_hw_phase['mem_available_gib'] is None
    assert snap.block1_hw_phase['active_gpu_procs'] is None
    assert snap.block1_hw_phase['persisted_pgid'] is None
    assert snap.block2_lineage['nodes'] == []
    assert snap.block2_lineage['baseline_tok_s'] is None
    assert snap.block3_wave['wave_id'] is None
    assert snap.block3_wave['slots'] == []
    assert snap.block3_wave['worker_stream']['exists'] is False
    assert snap.block5_outbox['commands'] == []


def test_blackboard_projects_5_blocks_and_caps_worker_log_and_attribution_card(tmp_path: Path):
    bus = OutboxBus(tmp_path)
    base = LineageNodeRecord(
        node_id=BASELINE_NODE_ID,
        parent_id=None,
        wave_id='wave_0',
        capsule_id='baseline',
        commit_or_tree=BASELINE_COMMIT,
        verdict=NodeVerdict.BASELINE.value,
        scores={'speedup_ratio': 1.0, 'tok_s': 41.2},
    )
    win = LineageNodeRecord(
        node_id='cand_w1_s0',
        parent_id=BASELINE_NODE_ID,
        wave_id='wave_1',
        capsule_id='backend.build_quantized_matmul_kernel',
        commit_or_tree='deadbeef',
        verdict=NodeVerdict.L3_PASS.value,
        scores={'speedup_ratio': 1.035, 'tok_s': 42.64},
        diff_excerpt='+ // tuned mmvq tile load\n',
    )
    bus.record_lineage_node(base)
    bus.record_lineage_node(win)
    bus.record_wave_slot_status(
        'wave_1',
        WaveSlotStatus(
            slot_index=0,
            candidate_id='cand_w1_s0',
            parent_id=BASELINE_NODE_ID,
            capsule_id='backend.build_quantized_matmul_kernel',
            l0_status='PASS',
            l1_status='PASS',
            l2_status='PASS',
            l3_status='L3_PASS',
            speedup_ratio=1.035,
            candidate_tok_s=42.64,
        ),
    )

    # Record 10 verbose failure diagnostics to stress-test <= 8KB WaveAttributionCard cap
    for idx in range(10):
        bus.record_failure_diagnostic(
            FailureDiagnosticRecord(
                diag_id=f'diag-w1-{idx}',
                wave_id='wave_1',
                slot_index=1,
                parent_id=BASELINE_NODE_ID,
                capsule_id='backend.build_cuda_decode_optimizer',
                candidate_id=f'cand_fail_{idx}',
                stage='L1_BUILD_FAIL',
                error_summary='nvcc compile error on sm_121 ' + ('X' * 200),
                stderr_excerpt='error: identifier undefined\n' * 80,
            )
        )
    bus.record_capsule_runtime_state(
        'backend.build_cuda_decode_optimizer',
        consecutive_cu_failures=2,
        fallback_cpp_active=False,
    )

    # Simulate spark-rsi-dispatch.sqlite active GPU lease with persisted PGID
    dispatch_db = tmp_path / 'spark-rsi-dispatch.sqlite'
    with sqlite3.connect(dispatch_db) as conn:
        conn.executescript(
            """
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL,
                wave_id TEXT NOT NULL,
                target_profile TEXT NOT NULL,
                model_id TEXT NOT NULL,
                priority INTEGER NOT NULL,
                payload TEXT NOT NULL,
                required_gpus INTEGER NOT NULL,
                state TEXT NOT NULL,
                assigned_target TEXT,
                assigned_gpus TEXT NOT NULL,
                receipt TEXT,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                leased_at TEXT,
                started_at TEXT,
                finished_at TEXT
            );
            CREATE TABLE gpu_leases (
                target_id TEXT NOT NULL,
                gpu_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                PRIMARY KEY(target_id, gpu_id)
            );
            """
        )
        conn.execute(
            "INSERT INTO jobs VALUES ('job_1','camp_1','wave_1','spark-gb10','qwen3',0,?,1,'running','spark-gb10','[\"0\"]',NULL,NULL,'now','now','now','now',NULL)",
            (
                json.dumps(
                    {
                        'pgid': 42420,
                        'phase': 'PHASE_B',
                        'mem_available_gib': 111.4,
                        'active_gpu_procs': 0,
                        'clear_out_passed': True,
                    }
                ),
            ),
        )
        conn.execute("INSERT INTO gpu_leases VALUES ('spark-gb10', '0', 'job_1')")

    # Write oversized 64KB worker.log to verify <=200 lines & <=16KB tail cap
    worker_log = tmp_path / 'worker.log'
    worker_log.write_text(
        '\n'.join(f'line-{i:04d} ' + ('Z' * 120) for i in range(600)) + '\n',
        encoding='utf-8',
    )

    cmd = bus.publish(
        idem_key='switch-b',
        issuer='PY_WAVE_EXECUTOR',
        cmd_type=OutboxCommandType.PHASE_SWITCH,
        payload={'to': 'PHASE_B', 'pgid': 42420, 'mem_available_gib': 111.4, 'active_gpu_procs': 0},
    )
    bus.ack(cmd, consumer='PY_CONTROLLER', status=OutboxAckStatus.APPLIED)

    proj = BlackboardProjector(tmp_path)
    snap = proj.project(wave_id='wave_1')

    assert snap.block1_hw_phase['phase'] == 'PHASE_B'
    assert snap.block1_hw_phase['persisted_pgid'] == 42420
    assert snap.block1_hw_phase['mem_available_gib'] == 111.4
    assert snap.block2_lineage['champion_node_id'] == 'cand_w1_s0'
    assert len(snap.block2_lineage['score_details']) == 2
    assert len(snap.block3_wave['worker_stream']['lines']) <= WORKER_LOG_TAIL_MAX_LINES
    joined_tail = '\n'.join(snap.block3_wave['worker_stream']['lines']).encode('utf-8')
    assert len(joined_tail) <= WORKER_LOG_TAIL_MAX_BYTES
    cc_cards = {c['capsule_id']: c for c in snap.block4_knowledge['scorecards']}
    assert cc_cards['backend.build_cuda_decode_optimizer']['consecutive_cu_failures'] == 2
    assert snap.block5_outbox['unacked_count'] == 0

    card = proj.project_wave_attribution_card('wave_1')
    assert len(card.to_json().encode('utf-8')) <= WAVE_ATTRIBUTION_MAX_BYTES
    assert 'cand_w1_s0' in card.valid_evidence_ids


def test_prompt_assembler_enforces_24k_char_ceiling_and_priority_order():
    nodes = [
        LineageNodeRecord(
            node_id=BASELINE_NODE_ID,
            parent_id=None,
            wave_id='wave_0',
            capsule_id='baseline',
            commit_or_tree=BASELINE_COMMIT,
            verdict=NodeVerdict.BASELINE.value,
            scores={'speedup_ratio': 1.0, 'tok_s': 40.0},
            diff_excerpt='+' + ('A' * 12000),
        ),
        LineageNodeRecord(
            node_id='cross_win',
            parent_id='other_branch',
            wave_id='wave_1',
            capsule_id='backend.build_cuda_decode_optimizer',
            commit_or_tree='cafe123',
            verdict=NodeVerdict.L3_PASS.value,
            scores={'speedup_ratio': 1.06, 'tok_s': 42.4},
            diff_excerpt='+' + ('B' * 9000),
        ),
    ]
    slots = select_wave_slots(nodes, wave_id='wave_2', num_slots=2)
    slot_base = next(s for s in slots if s.parent_id == BASELINE_NODE_ID)
    failures = [
        FailureDiagnosticRecord(
            diag_id=f'd{i}',
            wave_id='wave_1',
            slot_index=i,
            parent_id=BASELINE_NODE_ID,
            capsule_id=slot_base.capsule_id,
            candidate_id=f'c{i}',
            stage='L1_BUILD_FAIL',
            error_summary='ptxas register spill',
            stderr_excerpt='error ' * 400,
            created_at=float(100 + i),
        )
        for i in range(4)
    ]
    tactics = [
        HardwareTacticEntry(
            tactic_id=f't{i}',
            polarity=TacticPolarity.DO.value,
            capsule_id=slot_base.capsule_id,
            hypothesis='coalesce loads',
            lesson='Use int4 vectorized loads on GB10 273 GB/s unified memory ' + ('T' * 500),
            evidence_node_ids=('cross_win',),
            created_at=float(200 + i),
        )
        for i in range(7)
    ]

    bundle = assemble_prompt_context(
        slot_base,
        lineage_nodes=nodes,
        failures=failures,
        tactics=tactics,
        allowed_touches=('ggml/src/ggml-cuda/mmvq.cu', 'ggml/src/ggml-cuda/mmq.cu'),
    )
    assert bundle.char_count <= PROMPT_CHAR_BUDGET_MAX
    assert bundle.cross_branch_ref_id == 'cross_win'
    assert len(bundle.recent_failures) == 2
    assert 3 <= len(bundle.hardware_tactics) <= 5
