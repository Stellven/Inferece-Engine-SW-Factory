#!/usr/bin/env python3
"""Stage 7.1-7.2: Production Clean WAL Initialization & Golden Baseline (9048bad8d) Hardware Truth Anchoring.

Executes the 4 canonical anchoring steps on DGX Spark (gx10-004d):
  1. Archive any prior Stage 5/6 smoke artifacts into backups/pre_stage7_smoke_<ts>/, init clean WAL DB,
     and reset /tmp/spark_rsi_worktrees/slot_{0..3} to detached 9048bad8d.
  2. Full SM121 Release build of unmodified llama.cpp@9048bad8d (CMAKE_BUILD_PARALLEL_LEVEL=6, ccache warmup)
     and immutable binary snapshot with SHA-256.
  3. Phase B physical GPU clear-out (manage_phase_a_models.sh stop -> 0 GPU compute procs & MemAvailable >= 108 GiB)
     with exclusive GpuLeaseRecord in lab-dispatch.sqlite, followed by live L2 throughput + L3 (368 GSM8K + PPL)
     truth measurement verified via untouched lab_quality.py, persisting baseline_9048bad8d as root LineageNodeRecord.
  4. Release GPU lease and restore Phase A dual-model resident pool (manage_phase_a_models.sh start -> /health == 200).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from _campaign_lib import (
    archive_smoke_and_init_clean_wal_home,
    assert_frozen_contracts_and_judge_integrity,
    detect_smoke_contamination,
    ensure_clean_worktree_slots,
    ensure_cmake_sm121_configured,
    ensure_repo_and_site_on_syspath,
    make_phase_a_model_callbacks,
    measure_l2_decode_tok_s,
    measure_l3_arm_368_gsm8k_and_ppl,
    prepare_l3_gsm8k_368_suite,
    resolve_runtime_config,
    sha256_file,
    snapshot_built_binaries,
)


def _existing_valid_baseline(factory_home: Path) -> dict[str, Any] | None:
    ensure_repo_and_site_on_syspath()
    from jiuwenswarm.factory.spark_rsi.blackboard import BlackboardProjector
    from jiuwenswarm.factory.spark_rsi.contracts import BASELINE_NODE_ID, NodeVerdict

    snap_dir = factory_home / 'binaries' / BASELINE_NODE_ID
    server_bin = snap_dir / 'llama-server'
    ppl_bin = snap_dir / 'llama-perplexity'
    ref_ev_file = snap_dir / 'l3_reference_evidence.json'
    if not (server_bin.is_file() and ppl_bin.is_file() and ref_ev_file.is_file()):
        return None
    if detect_smoke_contamination(factory_home):
        return None

    proj = BlackboardProjector(factory_home)
    bb = proj.project()
    nodes = bb.block2_lineage['nodes']
    base_row = next((n for n in nodes if n['node_id'] == BASELINE_NODE_ID), None)
    if base_row is None or base_row.get('verdict') != NodeVerdict.BASELINE.value:
        return None
    actual_sha = sha256_file(server_bin)
    if base_row.get('binary_sha256') != actual_sha:
        return None
    tok_s = (base_row.get('scores') or {}).get('tok_s')
    if not isinstance(tok_s, (int, float)) or isinstance(tok_s, bool) or tok_s <= 0:
        return None
    return {
        'reused_existing_baseline': True,
        'baseline_node': base_row,
        'baseline_binary_sha256': actual_sha,
        'reference_evidence_path': str(ref_ev_file),
    }


def anchor_golden_baseline(
    *,
    env_file: str | Path | None = None,
    archive_smoke: bool = False,
    force_rebuild: bool = False,
    num_worktrees: int = 4,
    restore_phase_a: bool = True,
) -> dict[str, Any]:
    cfg = resolve_runtime_config(env_file)
    contract_check = assert_frozen_contracts_and_judge_integrity(cfg)

    from jiuwenswarm.factory import lab_quality
    from jiuwenswarm.factory.spark_rsi.adapters.hw_gate import HardwareIsolationGate
    from jiuwenswarm.factory.spark_rsi.contracts import (
        BASELINE_COMMIT,
        BASELINE_NODE_ID,
        LineageNodeRecord,
        NodeVerdict,
        VerificationReceipt,
    )
    from jiuwenswarm.factory.spark_rsi.outbox import OutboxBus

    if not force_rebuild and not archive_smoke:
        existing = _existing_valid_baseline(cfg.factory_home)
        if existing is not None:
            ensure_clean_worktree_slots(cfg.llama_stock_repo, cfg.worktree_root, num_slots=num_worktrees)
            if restore_phase_a:
                _, start_fn, _ = make_phase_a_model_callbacks(cfg)
                start_fn()
            return {
                'ok': True,
                'contract_check': contract_check,
                **existing,
            }

    archive_dir = archive_smoke_and_init_clean_wal_home(cfg.factory_home, force_archive=archive_smoke)
    slots = ensure_clean_worktree_slots(
        cfg.llama_stock_repo,
        cfg.worktree_root,
        num_slots=num_worktrees,
        baseline_commit=BASELINE_COMMIT,
    )

    # Step 1: Full SM121 build on slot_0 (CMAKE_BUILD_PARALLEL_LEVEL=6) + warm per-slot build caches
    build_root = cfg.factory_home / 'build_slots'
    slot0_build = build_root / 'slot_0'
    build_cmd = ensure_cmake_sm121_configured(slots[0], slot0_build)
    build_env = {**__import__('os').environ, 'CMAKE_BUILD_PARALLEL_LEVEL': '6'}
    t_build0 = time.monotonic()
    with cfg.worker_log.open('a', encoding='utf-8') as wf:
        wf.write(f'[BASELINE_BUILD] Configuring & building llama.cpp@{BASELINE_COMMIT} for SM121 (-j 6)...\n')
        wf.flush()
        subprocess.run(build_cmd, env=build_env, stdout=wf, stderr=subprocess.STDOUT, check=True)
    build_elapsed_s = round(time.monotonic() - t_build0, 3)

    base_snap_dir = cfg.factory_home / 'binaries' / BASELINE_NODE_ID
    base_server_bin, base_ppl_bin, base_sha256 = snapshot_built_binaries(slot0_build, base_snap_dir)

    # Step 2: Phase B physical GPU clear-out & exclusive GpuLeaseRecord in lab-dispatch.sqlite
    stop_fn, start_fn, pgids_fn = make_phase_a_model_callbacks(cfg)
    hw_gate = HardwareIsolationGate(
        cfg.dispatch_db,
        stop_models_fn=stop_fn,
        start_models_fn=start_fn,
        managed_model_pgids_fn=pgids_fn,
        health_urls=(
            f'http://127.0.0.1:{cfg.qwen3_port}/health',
            f'http://127.0.0.1:{cfg.lfm25_port}/health',
        ),
        poll_retries=3,
        poll_interval_s=3.0,
    )
    job_id = f'rsi-phase-b-baseline_anchor-wave_0'
    clear = hw_gate.enter_phase_b(campaign_id='baseline_anchor', wave_id='wave_0')
    if not clear.passed:
        raise RuntimeError(
            f'Phase B clear-out failed during baseline anchoring: '
            f'mem={clear.mem_available_gib} GiB, gpu_procs={clear.active_gpu_procs}, alert={clear.alert}'
        )

    try:
        # Step 3a: Baseline L2 natural-unit throughput & latency measurement in clean Phase B
        from _campaign_lib import build_l3_quality_protocol, measure_l2_metrics

        base_l2_metrics = measure_l2_metrics(
            base_server_bin,
            base_snap_dir,
            cfg.eval_gguf,
            port=18985,
            worker_log=cfg.worker_log,
            on_server_pgid=lambda pgid: hw_gate.update_persisted_pgid(job_id, pgid),
        )
        base_tok_s = float(base_l2_metrics['tok_s'])

        # Step 3b: Baseline L3 368-case GSM8K + PPL truth measurement & lab_quality.py verification
        corpus_path = base_snap_dir / 'l3_ppl_corpus.txt'
        suite = prepare_l3_gsm8k_368_suite(cfg.gsm8k_jsonl, corpus_path, max_tokens=256)
        eval_model_sha = sha256_file(cfg.eval_gguf)

        ref_ev = measure_l3_arm_368_gsm8k_and_ppl(
            role='reference',
            candidate_id=BASELINE_NODE_ID,
            server_bin=base_server_bin,
            ppl_bin=base_ppl_bin,
            lib_dir=base_snap_dir,
            model_gguf=cfg.eval_gguf,
            model_sha256=eval_model_sha,
            suite=suite,
            port=18986,
            worker_log=cfg.worker_log,
            on_eval_pgid=lambda pgid: hw_gate.update_persisted_pgid(job_id, pgid),
        )

        # Verify self-paired receipt through untouched lab_quality.py (distinct launch role identity)
        from jiuwenswarm.factory.release import digest_of

        cand_self_ev = {
            **ref_ev,
            'identity': {
                **ref_ev['identity'],
                'candidate_id': f'{BASELINE_NODE_ID}_anchor_verify',
                'launch_sha256': digest_of({'role': 'baseline_anchor_verify', 'env': {}}),
            },
        }
        protocol_spec = build_l3_quality_protocol(
            ref_ppl_bin=base_ppl_bin,
            ref_lib_dir=base_snap_dir,
            cand_ppl_bin=base_ppl_bin,
            cand_lib_dir=base_snap_dir,
            ref_ev=ref_ev,
            cand_ev=cand_self_ev,
        )
        proto_sha = digest_of(protocol_spec)
        ref_ev_with_proto = {**ref_ev, 'protocol_sha256': proto_sha}
        cand_self_ev_with_proto = {**cand_self_ev, 'protocol_sha256': proto_sha}
        quality_plan = {
            'reference': ref_ev['identity'],
            'candidate': cand_self_ev['identity'],
            'case_ids': [f'gsm8k:{i}' for i in suite['indices_368']],
            'corpus_token_count': int(suite['corpus_tokens']),
            'dataset_sha256': suite['dataset_sha256'],
            'scorer_sha256': suite['scorer_sha256'],
            'corpus_sha256': suite['corpus_sha256'],
            'protocol': protocol_spec,
            'accuracy_margin_pp': 1.0,
            'perplexity_max_ratio': 1.01,
        }
        sealed = lab_quality.build_quality_receipt(
            quality_plan,
            reference=ref_ev_with_proto,
            candidate=cand_self_ev_with_proto,
        )
        verified = lab_quality.verify_quality_receipt(sealed, candidate=cand_self_ev['identity'])
        if verified['result']['verdict'] != 'pass':
            raise RuntimeError(f'Baseline self-paired lab_quality check did not pass: {verified}')

        acc_res = verified['result']['accuracy']
        ppl_res = verified['result']['perplexity']
        ref_acc = float(acc_res['reference_accuracy'])
        ref_ppl = float(ppl_res['reference'])
        n_pairs = int(acc_res['n_pairs'])

        ref_bundle_path = base_snap_dir / 'l3_reference_evidence.json'
        ref_bundle_path.write_text(
            json.dumps(
                {
                    'eval_gguf': str(cfg.eval_gguf),
                    'eval_model_sha256': eval_model_sha,
                    'corpus_path': str(corpus_path),
                    'corpus_sha256': suite['corpus_sha256'],
                    'corpus_tokens': int(suite['corpus_tokens']),
                    'dataset_sha256': suite['dataset_sha256'],
                    'scorer_sha256': suite['scorer_sha256'],
                    'max_tokens': int(suite['max_tokens']),
                    'reference_evidence': ref_ev,
                    'sealed_baseline_receipt': sealed,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding='utf-8',
        )

        # Persist root VerificationReceipt & LineageNodeRecord into factory.sqlite (symmetric scores keys)
        bus = OutboxBus(cfg.factory_home)
        base_receipt = VerificationReceipt(
            receipt_id=f'l3-wave_0-{BASELINE_NODE_ID}',
            candidate_id=BASELINE_NODE_ID,
            parent_id='root',
            wave_id='wave_0',
            capsule_id='baseline',
            binary_sha256=base_sha256,
            verdict=NodeVerdict.BASELINE.value,
            gsm8k_cases=n_pairs,
            gsm8k_drop_pp=0.0,
            ppl_ratio=1.0,
            candidate_tok_s=base_tok_s,
            parent_tok_s=base_tok_s,
            speedup_ratio=1.0,
            gsm8k_accuracy=round(ref_acc, 6),
            gsm8k_ref_accuracy=round(ref_acc, 6),
            ci_low_pp=float(acc_res.get('ci_low_pp', 0.0)),
            ci_high_pp=float(acc_res.get('ci_high_pp', 0.0)),
            ppl=round(ref_ppl, 6),
            ref_ppl=round(ref_ppl, 6),
            ppl_tokens=int(ppl_res.get('token_count', suite['corpus_tokens'])),
            receipt_sha256=str(verified.get('sha256') or ''),
            prefill_tok_s=base_l2_metrics.get('prefill_tok_s'),
            ttft_ms=base_l2_metrics.get('ttft_ms'),
            tpot_ms=base_l2_metrics.get('tpot_ms'),
            peak_mem_mib=base_l2_metrics.get('peak_mem_mib'),
        )
        bus.record_verification_receipt(base_receipt)

        base_scores: dict[str, float] = {
            'speedup_ratio': 1.0,
            'tok_s': float(base_tok_s),
            'parent_tok_s': float(base_tok_s),
            'gsm8k_accuracy': round(ref_acc, 6),
            'gsm8k_ref_accuracy': round(ref_acc, 6),
            'gsm8k_drop_pp': 0.0,
            'ci_low_pp': float(acc_res.get('ci_low_pp', 0.0)),
            'ci_high_pp': float(acc_res.get('ci_high_pp', 0.0)),
            'ppl': round(ref_ppl, 6),
            'ref_ppl': round(ref_ppl, 6),
            'ppl_ratio': 1.0,
        }
        for opt_k in ('prefill_tok_s', 'ttft_ms', 'tpot_ms', 'peak_mem_mib'):
            opt_v = base_l2_metrics.get(opt_k)
            if isinstance(opt_v, (int, float)) and not isinstance(opt_v, bool):
                base_scores[opt_k] = float(opt_v)

        base_node = LineageNodeRecord(
            node_id=BASELINE_NODE_ID,
            parent_id=None,
            wave_id='wave_0',
            capsule_id='baseline',
            commit_or_tree=BASELINE_COMMIT,
            verdict=NodeVerdict.BASELINE.value,
            scores=base_scores,
            flags={'is_baseline': True},
            diff_sha256='0' * 64,
            diff_excerpt=f'(clean stock llama.cpp@{BASELINE_COMMIT})',
            binary_sha256=base_sha256,
        )
        bus.record_lineage_node(base_node)
    finally:
        # Step 4: Release GPU lease & restore Phase A dual-model pool (unless skipped)
        if restore_phase_a:
            ok_restore, restore_note = hw_gate.restore_phase_a(job_id=job_id)
            if not ok_restore:
                raise RuntimeError(f'Failed to restore Phase A dual models after baseline anchoring: {restore_note}')
        else:
            from jiuwenswarm.factory.spark_rsi.adapters.hw_gate import hard_stop_and_reclaim

            hard_stop_and_reclaim(cfg.dispatch_db, grace_s=0.5)

    return {
        'ok': True,
        'reused_existing_baseline': False,
        'archived_smoke_dir': str(archive_dir) if archive_dir else None,
        'contract_check': contract_check,
        'worktree_slots': [str(p) for p in slots],
        'build_elapsed_s': build_elapsed_s,
        'clear_out_mem_available_gib': clear.mem_available_gib,
        'clear_out_active_gpu_procs': clear.active_gpu_procs,
        'baseline_binary_sha256': base_sha256,
        'baseline_tok_s': base_tok_s,
        'baseline_gsm8k_cases': n_pairs,
        'baseline_gsm8k_accuracy': round(ref_acc, 4),
        'baseline_ppl': round(ref_ppl, 4),
        'lab_quality_receipt_sha256': verified['sha256'],
        'reference_evidence_path': str(ref_bundle_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', default='', help='Path to spark_gx10_004d.env')
    parser.add_argument('--archive-smoke', action='store_true', default=False)
    parser.add_argument('--force-rebuild', action='store_true', default=False)
    parser.add_argument('--num-worktrees', type=int, default=4)
    parser.add_argument('--no-restore-phase-a', action='store_true', default=False)
    args = parser.parse_args(argv)

    result = anchor_golden_baseline(
        env_file=args.env or None,
        archive_smoke=args.archive_smoke,
        force_rebuild=args.force_rebuild,
        num_worktrees=args.num_worktrees,
        restore_phase_a=not args.no_restore_phase_a,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())
