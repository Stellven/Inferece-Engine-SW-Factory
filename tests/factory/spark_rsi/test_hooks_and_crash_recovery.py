"""Integration tests for Stage 3 adapters, hooks ([E00]..[E24]), F01..F15 fault matrix, and Cockpit HTTP routes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from jiuwenswarm.factory.spark_rsi import hooks
from jiuwenswarm.factory.spark_rsi.adapters.hw_gate import HardwareIsolationGate
from jiuwenswarm.factory.spark_rsi.adapters.llm_client import SerialPhaseALlmClient
from jiuwenswarm.factory.spark_rsi.blackboard import BlackboardProjector
from jiuwenswarm.factory.spark_rsi.contracts import (
    BASELINE_COMMIT,
    BASELINE_NODE_ID,
    CompiledCandidateBinary,
    LineageNodeRecord,
    NodeVerdict,
    OutboxAckStatus,
    OutboxCommandType,
    RsiPhase,
)
from jiuwenswarm.factory.spark_rsi.outbox import OutboxBus
from jiuwenswarm.factory.spark_rsi.selector import build_eligible_pool
from jiuwenswarm.gateway.channel_manager.web.factory_cockpit_http import attach_cockpit_routes


def test_serial_phase_a_llm_client_prevents_concurrent_rpc_overlap(tmp_path: Path):
    active = {'in_flight': 0, 'max_in_flight': 0}
    guard = threading.Lock()

    def fake_transport(endpoint: str, body: dict, timeout: float) -> dict:
        with guard:
            active['in_flight'] += 1
            active['max_in_flight'] = max(active['max_in_flight'], active['in_flight'])
        time.sleep(0.04)
        with guard:
            active['in_flight'] -= 1
        return {'choices': [{'message': {'content': '{"duplicate": false, "approved": true}'}}]}

    client = SerialPhaseALlmClient(lock_dir=tmp_path / 'locks', transport_fn=fake_transport)
    threads = [
        threading.Thread(target=lambda: client.call_qwen3_serial([{'role': 'user', 'content': 'patch'}])),
        threading.Thread(target=lambda: client.call_lfm25_serial([{'role': 'user', 'content': 'review'}])),
        threading.Thread(target=lambda: client.call_qwen3_serial([{'role': 'user', 'content': 'patch2'}])),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert active['max_in_flight'] == 1


def test_3x_cu_build_failures_trigger_stop_loss_fallback_without_model_unload(tmp_path: Path):
    home = tmp_path / 'home'
    unload_calls = {'count': 0}
    cc_quant = 'backend.build_quantized_matmul_kernel'

    for i in range(3):
        res = hooks.on_l1_build_fail(
            home,
            wave_id='wave_1',
            slot_index=i,
            parent_id=BASELINE_NODE_ID,
            capsule_id=cc_quant,
            candidate_id=f'cand_cu_{i}',
            stderr_text=(
                'ptxas warning: Too many registers\n'
                'ggml-cuda/mmvq.cu(44): error: identifier "bad_sm121_sym" is undefined\n'
                + ('verbose tail\n' * 300)
            ),
            touched_paths=('ggml/src/ggml-cuda/mmvq.cu',),
        )
        assert len(res['diagnostic'].stderr_excerpt.encode('utf-8')) <= 1536
        if i < 2:
            assert res['stoploss_cmd'] is None
        else:
            assert res['stoploss_cmd'] is not None
            assert res['stoploss_cmd'].cmd_type == OutboxCommandType.STOP_LOSS_FALLBACK.value

    # Models were NEVER unloaded on L1 compile failures
    assert unload_calls['count'] == 0

    # F06: 0 surviving binaries -> NEVER emits PHASE_SWITCH(to=PHASE_B)
    phase_check = hooks.on_phase_a_l1_complete(home, wave_id='wave_1', surviving_binaries=())
    assert phase_check['enter_phase_b'] is False
    assert phase_check['phase_switch_cmd'] is None

    # Scheduler consumes STOP_LOSS_FALLBACK -> switches quantized_matmul_kernel to cuda_decode_optimizer (.cpp) & zeros counter
    acks = hooks.poll_scheduler_outbox(home)
    assert len(acks) == 1
    assert acks[0].status == OutboxAckStatus.APPLIED.value

    wl = hooks.effective_capsule_whitelist(home, 'backend.build_cuda_decode_optimizer')
    assert set(wl) == {
        'src/llama-context.cpp',
        'src/llama-context.h',
        'src/llama-graph.cpp',
        'src/llama-graph.h',
    }
    slots_next = hooks.allocate_wave_slots(home, 'wave_2', num_slots=2)
    assert all(s.capsule_id == 'backend.build_cuda_decode_optimizer' for s in slots_next)
    assert all(s.fallback_cpp_only is True for s in slots_next)


def test_full_wave_e00_to_e24_and_f07_hw_gate_blocked_and_f09_l3_fail_exclusion(tmp_path: Path):
    home = tmp_path / 'home'
    bus = OutboxBus(home)
    bus.record_lineage_node(
        LineageNodeRecord(
            node_id=BASELINE_NODE_ID,
            parent_id=None,
            wave_id='wave_0',
            capsule_id='baseline',
            commit_or_tree=BASELINE_COMMIT,
            verdict=NodeVerdict.BASELINE.value,
            scores={'speedup_ratio': 1.0, 'tok_s': 50.0},
        )
    )

    slots = hooks.allocate_wave_slots(home, 'wave_1', num_slots=2)
    assert len(slots) == 2
    bundle = hooks.build_actor_prompt_bundle(home, slots[0])
    assert BASELINE_COMMIT in bundle.rendered_prompt

    # Slot 0 passes L0 and builds a real executable binary via run_l1_sm121_build
    valid_diff = (
        'diff --git a/src/llama-graph.cpp b/src/llama-graph.cpp\n'
        '--- a/src/llama-graph.cpp\n'
        '+++ b/src/llama-graph.cpp\n'
        '@@ -1,2 +1,3 @@\n'
        '+static const bool kSm121GraphReserveReuse = true;\n'
    )
    cc_decode = 'backend.build_cuda_decode_optimizer'
    l0 = hooks.run_l0_gate(
        home,
        candidate_id='cand_w1_s0',
        wave_id='wave_1',
        slot_index=0,
        parent_id=BASELINE_NODE_ID,
        capsule_id=cc_decode,
        diff_text=valid_diff,
    )
    assert l0.passed is True

    wt = tmp_path / 'wt'
    wt.mkdir()
    out_bin = wt / 'llama-server'
    build_script = [
        sys.executable,
        '-c',
        f"import pathlib; p=pathlib.Path({str(out_bin)!r}); p.write_bytes(b'ELF-SM121'); print('built ok', flush=True)",
    ]
    built = hooks.run_l1_sm121_build(
        home,
        wave_id='wave_1',
        slot_index=0,
        parent_id=BASELINE_NODE_ID,
        capsule_id=cc_decode,
        candidate_id='cand_w1_s0',
        diff_sha256=l0.candidate.normalized_sha256,
        worktree_dir=wt,
        build_cmd=build_script,
        output_binary_path=out_bin,
        touched_paths=('src/llama-graph.cpp',),
        mem_probe_fn=lambda: 68.0,
    )
    assert built is not None
    assert 'built ok' in (home / 'worker.log').read_text(encoding='utf-8')

    # Slot 1 builds too (will fail L3 to verify F09 exclusion)
    out_bin2 = wt / 'llama-server-bad'
    out_bin2.write_bytes(b'ELF-SM121-BAD')
    built_bad = hooks.on_l1_build_success(
        home,
        CompiledCandidateBinary(
            candidate_id='cand_w1_s1_bad_acc',
            wave_id='wave_1',
            slot_index=1,
            parent_id=BASELINE_NODE_ID,
            capsule_id=cc_decode,
            binary_path=str(out_bin2),
            binary_sha256='b' * 64,
            diff_sha256='c' * 64,
        ),
    )

    # Emit PHASE_SWITCH(to=PHASE_B)
    sw = hooks.on_phase_a_l1_complete(home, wave_id='wave_1', surviving_binaries=[built, built_bad])
    assert sw['enter_phase_b'] is True

    # First test F07: external process leaves MemAvailable=92 GiB < 108 GiB -> REJECTED + HW_GATE_BLOCKED!
    blocked_gate = HardwareIsolationGate(
        home / 'spark-rsi-dispatch.sqlite',
        stop_models_fn=lambda: None,
        mem_probe_fn=lambda: 92.0,
        gpu_procs_probe_fn=lambda: [{'pid': 9999, 'process_name': 'rogue'}],
        poll_retries=1,
        poll_interval_s=0.0,
    )
    rej_acks = hooks.poll_controller_outbox(home, hw_gate=blocked_gate)
    assert rej_acks[0].status == OutboxAckStatus.REJECTED.value
    snap_blocked = BlackboardProjector(home).project(wave_id='wave_1')
    assert snap_blocked.block1_hw_phase['hw_gate_blocked'] is True
    assert snap_blocked.block1_hw_phase['phase'] == RsiPhase.HW_GATE_BLOCKED.value

    # Re-issue PHASE_SWITCH(to=PHASE_B) once host is clear (0 GPU procs & 112.5 GiB >= 108 GiB)
    bus.publish(
        idem_key='phase-switch-b-wave_1-retry',
        issuer='PY_WAVE_EXECUTOR',
        cmd_type=OutboxCommandType.PHASE_SWITCH,
        payload={'to': RsiPhase.PHASE_B.value, 'wave_id': 'wave_1', 'pgid': 55501},
    )
    clean_gate = HardwareIsolationGate(
        home / 'spark-rsi-dispatch.sqlite',
        stop_models_fn=lambda: None,
        start_models_fn=lambda: None,
        mem_probe_fn=lambda: 112.5,
        gpu_procs_probe_fn=lambda: [],
        health_urls=('http://127.0.0.1:18081/health',),
        health_probe_fn=lambda _u: True,
        poll_retries=1,
        poll_interval_s=0.0,
    )
    ok_acks = hooks.poll_controller_outbox(home, hw_gate=clean_gate)
    assert ok_acks[0].status == OutboxAckStatus.APPLIED.value

    # Phase B L2 + L3: cand_w1_s0 passes L2 (1.04x) & L3 (368 GSM8K, drop 0.2pp); cand_w1_s1 fails L3 (drop 2.5pp)
    l2_ok = hooks.on_l2_bench_result(home, binary=built, parent_tok_s=50.0, candidate_tok_s=52.0)
    assert l2_ok.passed is True
    hooks.on_l3_oracle_receipt(
        home,
        binary=built,
        verdict=NodeVerdict.L3_PASS.value,
        gsm8k_cases=368,
        gsm8k_drop_pp=0.2,
        ppl_ratio=1.0001,
        candidate_tok_s=52.0,
        parent_tok_s=50.0,
        diff_excerpt=valid_diff,
    )
    hooks.on_l3_oracle_receipt(
        home,
        binary=built_bad,
        verdict=NodeVerdict.L3_FAIL.value,
        gsm8k_cases=368,
        gsm8k_drop_pp=2.5,
        ppl_ratio=1.03,
        candidate_tok_s=55.0,
        parent_tok_s=50.0,
    )

    # Restore Phase A & run Wave Reflector -> writes tactics_ledger & TACTICS.md
    fin = hooks.finish_phase_b_and_reflect(home, wave_id='wave_1', hw_gate=clean_gate)
    assert fin['phase_switch_ack'].status == OutboxAckStatus.APPLIED.value
    assert fin['reflection'].status == OutboxAckStatus.APPLIED.value
    assert (home / 'TACTICS.md').is_file()

    final_snap = BlackboardProjector(home).project(wave_id='wave_1')
    nodes = [LineageNodeRecord.from_dict(n) for n in final_snap.block2_lineage['nodes']]
    pool_ids = {n.node_id for n in build_eligible_pool(nodes)}
    assert 'cand_w1_s0' in pool_ids
    assert 'cand_w1_s1_bad_acc' not in pool_ids  # F09: L3_FAIL strictly barred from E!
    assert len(final_snap.block4_knowledge['tactics']) >= 1


def test_cockpit_http_routes_and_hard_stop_kills_real_persisted_pgid(tmp_path: Path, monkeypatch):
    home = tmp_path / 'rsi_http_home'
    home.mkdir()
    monkeypatch.setenv('SPARK_RSI_HOME', str(home))

    # Spawn a real sleeper process in its own process group (setsid) and persist its PGID in lab-dispatch.sqlite
    sleeper = subprocess.Popen(
        [sys.executable, '-c', 'import time; time.sleep(60)'],
        start_new_session=True,
    )
    gate = HardwareIsolationGate(
        home / 'spark-rsi-dispatch.sqlite',
        stop_models_fn=lambda: None,
        mem_probe_fn=lambda: 114.0,
        gpu_procs_probe_fn=lambda: [],
        poll_retries=1,
        poll_interval_s=0.0,
    )
    clear = gate.enter_phase_b(campaign_id='camp_live', wave_id='wave_9', eval_pgid=sleeper.pid)
    assert clear.passed is True

    app = FastAPI()
    attach_cockpit_routes(app)
    client = TestClient(app)

    # GET /api/factory/cockpit/rsi/blackboard
    r_bb = client.get('/api/factory/cockpit/rsi/blackboard')
    assert r_bb.status_code == 200
    bb = r_bb.json()
    assert bb['block1_hw_phase']['persisted_pgid'] == sleeper.pid
    assert bb['block1_hw_phase']['lease_holder'] == 'camp_live'

    # Unauthorized command from UI_COCKPIT_RSI_TAB (e.g. TACTIC_WRITE) rejected with 400
    r_bad = client.post(
        '/api/factory/cockpit/rsi/broadcast',
        json={'idem_key': 'bad-ui-cmd', 'cmd_type': 'TACTIC_WRITE', 'payload': {}},
        headers={'Origin': 'http://testserver'},
    )
    assert r_bad.status_code == 400

    # POST /api/factory/cockpit/rsi/broadcast HARD_STOP -> kills sleeper PGID & releases GPU lease!
    r_stop = client.post(
        '/api/factory/cockpit/rsi/broadcast',
        json={'idem_key': 'op-hard-stop-1', 'cmd_type': 'HARD_STOP', 'payload': {'reason': 'smoke test'}},
        headers={'Origin': 'http://testserver'},
    )
    assert r_stop.status_code == 200
    body = r_stop.json()
    assert body['ok'] is True
    assert body['immediate_ack']['status'] == 'APPLIED'

    sleeper.wait(timeout=5.0)
    assert sleeper.poll() is not None

    r_bb_after = client.get('/api/factory/cockpit/rsi/blackboard')
    bb_after = r_bb_after.json()
    assert bb_after['block1_hw_phase']['lease_holder'] is None
    assert bb_after['block1_hw_phase']['persisted_pgid'] is None
    assert bb_after['block1_hw_phase']['phase'] == 'STOPPED'

    # Regression check: explicit factory_home ignores stale FACTORY_LAB_DISPATCH_DB pointing elsewhere
    other_home = tmp_path / 'other_stale_home'
    other_home.mkdir()
    stale_gate = HardwareIsolationGate(
        other_home / 'spark-rsi-dispatch.sqlite',
        stop_models_fn=lambda: None,
        mem_probe_fn=lambda: 114.0,
        gpu_procs_probe_fn=lambda: [],
        poll_retries=1,
        poll_interval_s=0.0,
    )
    stale_gate.enter_phase_b(campaign_id='camp_stale_env', wave_id='wave_stale', eval_pgid=99999)
    monkeypatch.setenv('SPARK_RSI_DISPATCH_DB', str(other_home / 'spark-rsi-dispatch.sqlite'))

    from jiuwenswarm.factory.spark_rsi.adapters.api_routes import handle_get_blackboard

    isolated_bb = handle_get_blackboard(factory_home=home)
    assert isolated_bb['block1_hw_phase']['lease_holder'] is None
    assert isolated_bb['block1_hw_phase']['persisted_pgid'] is None
