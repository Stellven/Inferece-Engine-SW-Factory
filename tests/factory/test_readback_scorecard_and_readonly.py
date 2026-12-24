"""Focused negative-control tests for Slice C:
- Multi-receipt Lab custody collection and deduplication in gui_wave_executor._delivery_sources
- Upstream direct combine_cdr artifact/manifest matching and CDR filter-report reconciliation
- Closed-loop perf_predictor calibration wiring (_calibrate_wave_predictor) compatible with
  both standalone origin/M2 and Slice A target_profile signatures
- Read-only SQLite discipline across FactorySchedulerService HTTP inspection & preflight paths
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from jiuwenswarm.factory import (
    cdr_pipeline,
    gui_wave_executor as executor,
    lab_build,
    lab_manager,
    perf_predictor,
    scheduler,
    taskgraph,
)
from jiuwenswarm.factory.store import Store
from jiuwenswarm.gateway.channel_manager.web.factory_scheduler_http import FactorySchedulerService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ['git', '-C', str(cwd), *args],
        capture_output=True, text=True, check=True,
    )
    return res.stdout.strip()


def _make_source_bundle(tmp_path: Path, name: str, content: str) -> tuple[Path, str, str, str]:
    """Create a real source-only bundle tarball with base_bundle, base_commit, head_tree."""
    repo = tmp_path / f'repo-{name}'
    repo.mkdir()
    _git(repo, 'init', '-q')
    _git(repo, 'config', 'user.email', 'test@example.invalid')
    _git(repo, 'config', 'user.name', 'Test')
    (repo / 'kernel.cu').write_text('// stock\n', encoding='utf-8')
    _git(repo, 'add', 'kernel.cu')
    _git(repo, 'commit', '-qm', 'base')
    base_commit = _git(repo, 'rev-parse', 'HEAD')
    (repo / 'kernel.cu').write_text(content, encoding='utf-8')
    out_bundle = tmp_path / f'{name}.src.tar'
    made = lab_build.make_bundle(repo, base_commit, out_bundle, recipe='source-only', include_base=True, worktree=True)
    return out_bundle, made['base_commit'], made['head_tree'], made['sha256']


def _store_artifact_compat(store: Store, task_id: str, artifact_id: str, data: bytes | Path, media_type: str) -> dict:
    """Persist an artifact cleanly on Windows where os.O_DIRECTORY is unavailable in base Store._fsync_dir."""
    if hasattr(__import__('os'), 'O_DIRECTORY'):
        return store.put_artifact(task_id, artifact_id, data, media_type, None)
    with patch.object(Store, '_fsync_dir', staticmethod(lambda _path: None)):
        return store.put_artifact(task_id, artifact_id, data, media_type, None)


def _seed_source_package(
    store: Store,
    task_id: str,
    package_id: str,
    bundle_path: Path,
    base_commit: str,
    head_tree: str,
    *,
    arm: str = 'candidate',
    runtime: dict | None = None,
) -> dict:
    art_id = f'lab-source:{package_id}'
    _store_artifact_compat(store, task_id, art_id, bundle_path, lab_build.MEDIA_TYPE)
    arm_entry: dict = {'subject': 'cand_src'}
    if runtime:
        arm_entry.update(runtime)
    package = {
        'schema': 'factory.lab-package/1',
        'package_id': package_id,
        'origin': {'task_id': task_id, 'node_id': 'deliver'},
        'contract': {
            'id': 'bluezone-decode',
            'sha256': '1' * 64,
            'document': {
                'schema': 'factory.contract/2',
                'contract_id': 'bluezone-decode',
                'arms': [
                    {'id': 'stock', 'role': 'baseline'},
                    {'id': arm, 'role': 'candidate'},
                ],
                'target': {'profile': 'bluezone-sm89'},
            },
        },
        'lab_task': {
            'schema': 'factory.lab-task/1',
            'lab_task_id': f'lt-{package_id}',
            'arms': {arm: arm_entry},
            'tests': [],
        },
        'subjects': {
            'cand_src': {
                'kind': 'source',
                'identity': {
                    'artifact_id': art_id,
                    'base_commit': base_commit,
                    'head_tree': head_tree,
                },
            },
        },
    }
    _store_artifact_compat(
        store, task_id, f'lab-package:{package_id}',
        json.dumps(package, sort_keys=True).encode('utf-8'),
        'application/json',
    )
    return package


# ---------------------------------------------------------------------------
# 1. Multi-receipt delivery collection & deduplication
# ---------------------------------------------------------------------------

def test_delivery_sources_collects_all_fanout_custody_receipts_and_dedups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    home = tmp_path / 'factory'
    task_id = 'fanout-task'
    bundles = [
        _make_source_bundle(tmp_path, f'c{i}', f'// candidate {i}\n')
        for i in range(1, 4)
    ]
    with Store(home) as store:
        store.create_task({'task_id': task_id, 'objective': 'Fan-out source delivery'})
        obs_ids = []
        for idx, (bpath, base, tree, _sha) in enumerate(bundles, start=1):
            pkg_id = f'pkg-{idx}'
            _seed_source_package(
                store, task_id, pkg_id, bpath, base, tree,
                arm='candidate',
                runtime={'env': {'LLAMA_OPT_LEVEL': str(idx + 1)}},
            )
            obs_id = f'labreq-{idx}:request'
            store.append_observation(task_id, {
                'obs_id': obs_id,
                'kind': 'lab_request',
                'values': {'request_id': f'labreq-{idx}', 'package_id': pkg_id},
            })
            obs_ids.append(obs_id)

        # Duplicate receipt pointing at the same (pkg-2, candidate) must be deduplicated
        dup_obs_id = 'labreq-2-dup:request'
        store.append_observation(task_id, {
            'obs_id': dup_obs_id,
            'kind': 'lab_request',
            'values': {'request_id': 'labreq-2-dup', 'package_id': 'pkg-2'},
        })
        all_obs = [*obs_ids, dup_obs_id]

        nodes = [{
            'node_id': 'deliver',
            'kind': 'deliver',
            'state': 'done',
            'depends_on': [],
            'evidence_ids': all_obs,
        }]

        # custody_receipt returns only the first while custody_receipts returns all 4
        monkeypatch.setattr(lab_manager, 'custody_receipt', lambda s, t, n, eids=None: all_obs[0])
        monkeypatch.setattr(lab_manager, 'custody_receipts', lambda s, t, n, eids=None: list(all_obs), raising=False)
        rows = executor._delivery_sources(store, task_id, nodes=nodes)

    assert len(rows) == 3, f'Expected all 3 fan-out deliveries (deduplicated from 4 receipts), got {len(rows)}'
    assert [r['package_id'] for r in rows] == ['pkg-1', 'pkg-2', 'pkg-3']
    assert [r['source']['head_tree'] for r in rows] == [b[2] for b in bundles]
    assert [r['runtime']['env']['LLAMA_OPT_LEVEL'] for r in rows] == ['2', '3', '4']


def test_delivery_sources_standalone_fallback_when_custody_receipts_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    home = tmp_path / 'factory-single'
    task_id = 'single-task'
    bpath, base, tree, _ = _make_source_bundle(tmp_path, 'solo', '// solo\n')
    with Store(home) as store:
        store.create_task({'task_id': task_id, 'objective': 'Single delivery'})
        _seed_source_package(store, task_id, 'pkg-solo', bpath, base, tree)
        store.append_observation(task_id, {
            'obs_id': 'labreq-solo:request',
            'kind': 'lab_request',
            'values': {'request_id': 'labreq-solo', 'package_id': 'pkg-solo'},
        })
        nodes = [{
            'node_id': 'deliver',
            'kind': 'deliver',
            'state': 'done',
            'depends_on': [],
            'evidence_ids': ['labreq-solo:request'],
        }]
        if hasattr(lab_manager, 'custody_receipts'):
            monkeypatch.delattr(lab_manager, 'custody_receipts')
        monkeypatch.setattr(lab_manager, 'custody_receipt', lambda *args, **kw: 'labreq-solo:request')
        rows = executor._delivery_sources(store, task_id, nodes=nodes)

    assert len(rows) == 1
    assert rows[0]['package_id'] == 'pkg-solo'
    assert rows[0]['custody_id'] == 'labreq-solo:request'


# ---------------------------------------------------------------------------
# 2. Multi-receipt combine_cdr custody + PR #603 scorecard + CDR reconciliation
# ---------------------------------------------------------------------------

def test_delivery_sources_combine_cdr_end_to_end_scorecard_and_out_dir_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end: multi-receipt fan-out + combine_cdr manifest + PR #603 per-lane scorecard
    (stock, 1-lane, and 2-lane) + out_dir CDR report reconciliation.
    """
    from jiuwenswarm.factory import final_binding, node_check

    home = tmp_path / 'factory-e2e'
    wave_dir = tmp_path / 'gui-wave-crun-abcdef012345-iter1'
    wave_dir.mkdir()
    out_dir = home / 'cdr-waves' / 'task-e2e'
    out_dir.mkdir(parents=True)
    task_id = 'task-e2e'

    b_stock = _make_source_bundle(tmp_path, 'e2e-stock', '// stock\n')
    b_a = _make_source_bundle(tmp_path, 'e2e-a', '// opt a\n')
    b_b = _make_source_bundle(tmp_path, 'e2e-b', '// opt b\n')
    b_ab = _make_source_bundle(tmp_path, 'e2e-ab', '// opt a + b\n')

    manifest = {
        'sources': {
            'sk-stock': {'ok': True, 'tree': b_stock[2], 'base_commit': b_stock[1]},
            'sk-a': {'ok': True, 'tree': b_a[2], 'base_commit': b_a[1]},
            'sk-b': {'ok': True, 'tree': b_b[2], 'base_commit': b_b[1]},
            'sk-ab': {'ok': True, 'tree': b_ab[2], 'base_commit': b_ab[1]},
        },
        'deliveries': [
            {'combo_id': 'task-e2e-1', 'source_key': 'sk-stock', 'choices': {'C_integrate_a': 'stock', 'C_integrate_b': 'stock', 'R_runtime': 'stock'}},
            {'combo_id': 'task-e2e-2', 'source_key': 'sk-a', 'choices': {'C_integrate_a': 'integrate_a', 'C_integrate_b': 'stock', 'R_runtime': 'stock'}},
            {'combo_id': 'task-e2e-3', 'source_key': 'sk-b', 'choices': {'C_integrate_a': 'stock', 'C_integrate_b': 'integrate_b', 'R_runtime': 'stock'}},
            {'combo_id': 'task-e2e-4', 'source_key': 'sk-ab', 'choices': {'C_integrate_a': 'integrate_a', 'C_integrate_b': 'integrate_b', 'R_runtime': 'stock'}},
        ],
    }
    sched_report = {
        'schema': cdr_pipeline.CDR_REPORT_SCHEMA,
        'wave_id': 'task-e2e',
        'target_profile': 'bluezone-sm89',
        'status': 'filtered',
        'deliveries_budget': 4,
        'dimension_shape': {'C': 2, 'D': 1, 'R': 1},
        'slots': [{'name': 'C_integrate_a', 'dimension': 'C', 'option_count': 2, 'options': [{'name': 'stock'}, {'name': 'integrate_a'}]}],
        'funnel': {
            'patch_count': 2, 'raw_total': 8, 'rejected_traits': 2, 'after_traits': 6,
            'rejected_ledger': 1, 'rejected_memory': 0, 'after_ledger': 5,
            'rejected_scorer': 1, 'selected_top_k': 4, 'unique_source_builds': 4,
            'rejection_samples': [],
        },
        'matrix': [
            {'combo_id': 'task-e2e-1', 'choices': manifest['deliveries'][0]['choices'], 'source_key': 'sk-stock', 'build_reused': False, 'predicted_tok_s': 295.0, 'actual_tok_s': None, 'parity': None, 'status': 'planned', 'gate_policy': 'bit_exact'},
            {'combo_id': 'task-e2e-2', 'choices': manifest['deliveries'][1]['choices'], 'source_key': 'sk-a', 'build_reused': False, 'predicted_tok_s': 315.0, 'actual_tok_s': None, 'parity': None, 'status': 'planned', 'gate_policy': 'bit_exact'},
            {'combo_id': 'task-e2e-3', 'choices': manifest['deliveries'][2]['choices'], 'source_key': 'sk-b', 'build_reused': False, 'predicted_tok_s': 325.0, 'actual_tok_s': None, 'parity': None, 'status': 'planned', 'gate_policy': 'bit_exact'},
            {'combo_id': 'task-e2e-4', 'choices': manifest['deliveries'][3]['choices'], 'source_key': 'sk-ab', 'build_reused': False, 'predicted_tok_s': 340.0, 'actual_tok_s': None, 'parity': None, 'status': 'planned', 'gate_policy': 'bit_exact'},
        ],
        'effectiveness': {'unique_builds': 4, 'delivered_combos': 4, 'compile_dedup_ratio': 1.0, 'filtered_out_combos': 4},
    }
    report_file = out_dir / 'cdr-filter-report.json'
    report_file.write_text(json.dumps(sched_report), encoding='utf-8')
    manifest_file = out_dir / 'cdr-composed-manifest.json'
    manifest_file.write_text(json.dumps(manifest), encoding='utf-8')

    rel_a, rel_b, rel_wb = 'a' * 64, 'b' * 64, 'c' * 64
    with Store(home) as store:
        store.create_task({'task_id': task_id, 'objective': 'E2E combine_cdr readback'})
        scheduler.host_record(
            store, task_id, 'direct_combine_cdr',
            {'node_id': 'combine_cdr', 'report_path': str(report_file), 'manifest_path': str(manifest_file)},
            by='controller', module='jiuwenswarm.factory.scheduler_direct', limitations='test',
        )
        obs_ids = []
        for idx, bundle in enumerate((b_stock, b_a, b_b, b_ab), start=1):
            pkg_id = f'pkg-e2e-{idx}'
            _seed_source_package(store, task_id, pkg_id, bundle[0], bundle[1], bundle[2])
            obs_id = f'labreq-e2e-{idx}:request'
            store.append_observation(
                task_id,
                {'obs_id': obs_id, 'kind': 'lab_request', 'values': {'request_id': f'labreq-e2e-{idx}', 'package_id': pkg_id}},
            )
            obs_ids.append(obs_id)

        nodes = [
            {'node_id': 'integrate_a', 'kind': 'integrate', 'state': 'done', 'depends_on': [], 'evidence_ids': []},
            {'node_id': 'integrate_b', 'kind': 'integrate', 'state': 'done', 'depends_on': [], 'evidence_ids': []},
            {'node_id': 'combine_cdr', 'kind': 'merge', 'state': 'done', 'depends_on': ['integrate_a', 'integrate_b'], 'evidence_ids': []},
            {'node_id': 'deliver', 'kind': 'deliver', 'state': 'done', 'depends_on': ['combine_cdr'], 'evidence_ids': obs_ids},
        ]
        monkeypatch.setattr(taskgraph, 'plan_get', lambda s, tid: {'nodes': nodes})
        monkeypatch.setattr(lab_manager, 'custody_receipts', lambda s, t, n, eids=None: list(obs_ids), raising=False)
        specs = {
            'integrate_a': {'ccs': [{'cc': 'backend.lane_a', 'outputs': ['change']}, {'cc': 'factory.source_workbench', 'outputs': ['change']}]},
            'integrate_b': {'ccs': [{'cc': 'backend.lane_b', 'outputs': ['change']}, {'cc': 'factory.source_workbench', 'outputs': ['change']}]},
        }
        bindings = {
            'integrate_a': {'releases': {'backend.lane_a': {'release': rel_a}, 'factory.source_workbench': {'release': rel_wb}}},
            'integrate_b': {'releases': {'backend.lane_b': {'release': rel_b}, 'factory.source_workbench': {'release': rel_wb}}},
        }
        monkeypatch.setattr(node_check, 'accepted_groups', lambda s, tid, n, kind=None: [('change', [{'output': 'change'}])] if n['node_id'] in specs else [])
        monkeypatch.setattr(node_check, 'effective_spec', lambda t, n: specs.get(n['node_id'], {}))
        monkeypatch.setattr(final_binding, 'frozen_binding', lambda s, tid, nid: bindings.get(nid))

        deliveries = executor._delivery_sources(store, task_id, nodes=nodes, scorecard=True)

    assert len(deliveries) == 4
    assert [d['cdr_combo_id'] for d in deliveries] == ['task-e2e-1', 'task-e2e-2', 'task-e2e-3', 'task-e2e-4']
    # PR #603 multi-owner attribution is preserved alongside Slice C's multi-receipt collection
    assert [d['cc_scorecard_owner']['cc_id'] if d['cc_scorecard_owner'] else None for d in deliveries] == [
        None, 'backend.lane_a', 'backend.lane_b', None,
    ]
    assert [[o['cc_id'] for o in d['cc_scorecard_owners']] for d in deliveries] == [
        [], ['backend.lane_a'], ['backend.lane_b'], ['backend.lane_a', 'backend.lane_b'],
    ]

    # Rename deliveries just like execute_wave and reconcile from out_dir report
    for idx, row in enumerate(deliveries, start=1):
        row['id'] = f'{wave_dir.name}-{idx}'
    board = {
        'results': [
            {'id': 'stock', 'role': 'baseline', 'decode_tok_s': 297.0, 'parity': True},
            {'id': f'{wave_dir.name}-1', 'decode_tok_s': 296.0, 'parity': True},
            {'id': f'{wave_dir.name}-2', 'decode_tok_s': 312.0, 'parity': True},
            {'id': f'{wave_dir.name}-3', 'decode_tok_s': 321.0, 'parity': True},
            {'id': f'{wave_dir.name}-4', 'decode_tok_s': 338.0, 'parity': True},
        ],
    }
    reconciled = executor._ensure_wave_cdr_report(
        wave_dir, {'target_profile': 'bluezone-sm89', 'deliveries_per_run': 4, 'weight_quant': 'Q4_K_M'},
        {'C': 2, 'D': 1, 'R': 1}, deliveries, board,
    )
    assert reconciled['funnel']['raw_total'] == 8
    assert reconciled['funnel']['rejected_traits'] == 2
    assert reconciled['funnel']['rejected_ledger'] == 1
    assert [r['original_combo_id'] for r in reconciled['matrix']] == ['task-e2e-1', 'task-e2e-2', 'task-e2e-3', 'task-e2e-4']
    assert [r['actual_tok_s'] for r in reconciled['matrix']] == [296.0, 312.0, 321.0, 338.0]


def test_match_cdr_manifest_row_disambiguates_shared_tree_by_runtime_signature():
    tree = 'a' * 40
    manifest = {
        'sources': {'sk-shared': {'ok': True, 'tree': tree}},
        'deliveries': [
            {
                'combo_id': 'c-base',
                'source_key': 'sk-shared',
                'env_flags': {'GGML_CUDA_GRAPH_OPT': '0'},
                'launch_flags': {'--ubatch-size': '256'},
                'choices': {'C_lane': 'lane1', 'R_rt': 'ub256'},
            },
            {
                'combo_id': 'c-graph',
                'source_key': 'sk-shared',
                'env_flags': {'GGML_CUDA_GRAPH_OPT': '1'},
                'launch_flags': {'--ubatch-size': '512'},
                'choices': {'C_lane': 'lane1', 'R_rt': 'graph_ub512'},
            },
        ],
    }
    used: set[int] = set()
    idx1, row1 = executor._match_cdr_manifest_row(
        manifest,
        source_tree=tree,
        runtime={'switches': {'GGML_CUDA_GRAPH_OPT': True}, 'args': ['--ubatch-size', '512']},
        used_indices=used,
    )
    assert idx1 == 1 and row1 is not None and row1['combo_id'] == 'c-graph'
    used.add(idx1)

    idx0, row0 = executor._match_cdr_manifest_row(
        manifest,
        source_tree=tree,
        runtime={'env': {'GGML_CUDA_GRAPH_OPT': '0'}, 'launch': {'--ubatch-size': '256'}},
        used_indices=used,
    )
    assert idx0 == 0 and row0 is not None and row0['combo_id'] == 'c-base'


def test_ensure_wave_cdr_report_reconciles_scheduler_combo_ids_and_preserves_funnel(tmp_path: Path):
    directory = tmp_path / 'gui-wave-crun-abcdef012345-iter1'
    directory.mkdir()
    scheduler_report = {
        'schema': cdr_pipeline.CDR_REPORT_SCHEMA,
        'wave_id': 'sched-batch-1',
        'target_profile': 'bluezone-sm89',
        'status': 'filtered',
        'deliveries_budget': 2,
        'dimension_shape': {'C': 2, 'D': 1, 'R': 2},
        'slots': [
            {'name': 'C_lane1', 'dimension': 'C', 'option_count': 2, 'options': [{'name': 'stock'}, {'name': 'lane1'}]},
        ],
        'funnel': {
            'patch_count': 3,
            'raw_total': 12,
            'rejected_traits': 4,
            'after_traits': 8,
            'rejected_ledger': 2,
            'rejected_memory': 1,
            'after_ledger': 5,
            'rejected_scorer': 3,
            'selected_top_k': 2,
            'unique_source_builds': 2,
            'rejection_samples': [{'stage': 'traits', 'reason': 'conflict'}],
        },
        'matrix': [
            {
                'combo_id': 'sched-batch-1-1',
                'choices': {'C_lane1': 'lane1', 'D_data': 'stock', 'R_runtime': 'stock'},
                'source_key': 'src-aaa',
                'build_reused': False,
                'predicted_tok_s': 318.5,
                'actual_tok_s': None,
                'parity': None,
                'status': 'planned',
                'gate_policy': 'bit_exact',
            },
            {
                'combo_id': 'sched-batch-1-2',
                'choices': {'C_lane1': 'lane1', 'D_data': 'stock', 'R_runtime': 'cuda_graph'},
                'source_key': 'src-aaa',
                'build_reused': True,
                'predicted_tok_s': 345.0,
                'actual_tok_s': None,
                'parity': None,
                'status': 'planned',
                'gate_policy': 'bit_exact',
            },
        ],
        'effectiveness': {'unique_builds': 2, 'delivered_combos': 2, 'compile_dedup_ratio': 1.0, 'filtered_out_combos': 10},
    }
    (directory / 'cdr-filter-report.json').write_text(json.dumps(scheduler_report), encoding='utf-8')

    spec = {'target_profile': 'bluezone-sm89', 'deliveries_per_run': 2, 'weight_quant': 'Q4_K_M'}
    shape = {'C': 2, 'D': 1, 'R': 2}
    source = {'head_tree': 'a' * 40, 'patch': {'sha256': 'b' * 64, 'size': 120}}
    d1, d2 = f'{directory.name}-1', f'{directory.name}-2'
    deliveries = [
        {'id': d1, 'cdr_combo_id': 'sched-batch-1-1', 'source': source, 'runtime': {}},
        {'id': d2, 'cdr_combo_id': 'sched-batch-1-2', 'source': source, 'runtime': {'env': {'GGML_CUDA_GRAPH_OPT': '1'}}},
    ]
    board = {
        'results': [
            {'id': 'stock', 'role': 'baseline', 'decode_tok_s': 297.0, 'parity': True},
            {'id': d1, 'decode_tok_s': 315.0, 'parity': True},
            {'id': d2, 'decode_tok_s': 340.0, 'parity': True},
        ],
    }

    reconciled = executor._ensure_wave_cdr_report(directory, spec, shape, deliveries, board)
    assert reconciled['wave_id'] == directory.name
    assert reconciled['funnel']['raw_total'] == 12
    assert reconciled['funnel']['rejected_traits'] == 4
    assert reconciled['funnel']['rejected_ledger'] == 2
    assert reconciled['funnel']['rejected_scorer'] == 3
    assert reconciled['slots'] == scheduler_report['slots']
    assert [r['combo_id'] for r in reconciled['matrix']] == [d1, d2]
    assert [r['original_combo_id'] for r in reconciled['matrix']] == ['sched-batch-1-1', 'sched-batch-1-2']
    assert [r['predicted_tok_s'] for r in reconciled['matrix']] == [318.5, 345.0]
    assert [r['actual_tok_s'] for r in reconciled['matrix']] == [315.0, 340.0]
    assert reconciled['matrix'][0]['choices'] == {'C_lane1': 'lane1', 'D_data': 'stock', 'R_runtime': 'stock'}
    assert reconciled['effectiveness']['measured_count'] == 2


def test_upstream_cdr_artifacts_traverses_transitive_ancestors_and_loads_store_artifacts(tmp_path: Path):
    home = tmp_path / 'factory-trans'
    task_id = 'trans-task'
    manifest = {'sources': {'s1': {'tree': '1' * 40}}, 'deliveries': [{'combo_id': 'c1', 'source_key': 's1', 'choices': {'C_a': 'a'}}]}
    report = {
        'schema': cdr_pipeline.CDR_REPORT_SCHEMA,
        'wave_id': 'trans-wave',
        'funnel': {k: 1 for k in cdr_pipeline.FUNNEL_COUNTS},
        'matrix': [{'combo_id': 'c1', 'choices': {'C_a': 'a'}, 'predicted_tok_s': 310.0}],
    }
    with Store(home) as store:
        store.create_task({'task_id': task_id, 'objective': 'Transitive CDR artifact discovery'})
        _store_artifact_compat(store, task_id, 'cdr:manifest', json.dumps(manifest).encode('utf-8'), 'application/json')
        _store_artifact_compat(store, task_id, 'cdr:report', json.dumps(report).encode('utf-8'), 'application/json')
        scheduler.host_record(
            store, task_id, 'direct_combine_cdr',
            {
                'node_id': 'combine_cdr',
                'artifacts': {'manifest': {'id': 'cdr:manifest'}, 'report': {'id': 'cdr:report'}},
            },
            by='controller', module='jiuwenswarm.factory.scheduler_direct', limitations='test',
        )
        nodes = [
            {'node_id': 'combine_cdr', 'kind': 'merge', 'depends_on': []},
            {'node_id': 'build_wave', 'kind': 'build', 'depends_on': ['combine_cdr']},
            {'node_id': 'deliver_wave', 'kind': 'deliver', 'depends_on': ['build_wave']},
        ]
        got_manifest, got_report, got_record = executor._upstream_cdr_artifacts(store, task_id, nodes, nodes[2])

    assert got_manifest == manifest
    assert got_report == report
    assert got_record is not None and got_record['node_id'] == 'combine_cdr'


# ---------------------------------------------------------------------------
# 3. Closed-loop perf_predictor calibration wiring + Slice A compatibility
# ---------------------------------------------------------------------------

def test_calibrate_wave_predictor_persists_measured_calibration_idempotently(tmp_path: Path):
    home = tmp_path / 'campaign-cal'
    campaign_id = 'crun-123456abcdef'
    wave = f'gui-wave-{campaign_id}-iter1'
    spec = {
        'campaign_id': campaign_id,
        'iteration': 1,
        'target_profile': 'bluezone-sm89',
        'weight_quant': 'Q4_K_M',
        'prediction_pack': {'quant_family': 'Q4_K_M'},
    }
    board = {
        'results': [
            {'id': 'stock', 'role': 'baseline', 'decode_tok_s': 297.0, 'parity': True},
            {'id': f'{wave}-1', 'decode_tok_s': 312.0, 'parity': True},
            {'id': f'{wave}-2', 'decode_tok_s': 999.0, 'parity': False},  # failing parity must NOT calibrate
        ],
    }
    cdr_report = {
        'wave_id': wave,
        'matrix': [
            {'combo_id': f'{wave}-1', 'predicted_tok_s': 645.76, 'actual_tok_s': 312.0, 'parity': True},
            {'combo_id': f'{wave}-2', 'predicted_tok_s': 645.76, 'actual_tok_s': 999.0, 'parity': False},
        ],
    }

    with Store(home) as store:
        before = perf_predictor.latest_calibration(store, target_profile='bluezone-sm89')
        assert before['samples'] == 0

        after_first = executor._calibrate_wave_predictor(store, campaign_id, spec, cdr_report, board)
        assert after_first is not None
        assert after_first['samples'] == 2  # stock + passing candidate-1 (excluding parity=False candidate-2)
        assert after_first['gpu_bw_efficiency'] < before['gpu_bw_efficiency']

        # Idempotency: re-calling on the same wave does not double-update calibration
        after_second = executor._calibrate_wave_predictor(store, campaign_id, spec, cdr_report, board)
        assert after_second['samples'] == after_first['samples']
        assert after_second['gpu_bw_efficiency'] == after_first['gpu_bw_efficiency']


def test_calibrate_wave_predictor_compatible_with_legacy_signature_without_target_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Verify _calibrate_wave_predictor works even if perf_predictor omits _calibration_kind / target_profile."""
    home = tmp_path / 'campaign-cal-compat'
    campaign_id = 'crun-abcdef123456'
    wave = f'gui-wave-{campaign_id}-iter1'
    spec = {'campaign_id': campaign_id, 'iteration': 1, 'target_profile': 'bluezone-sm89', 'weight_quant': 'Q4_K_M'}
    board = {'results': [{'id': 'stock', 'role': 'baseline', 'decode_tok_s': 280.0, 'parity': True}]}
    cdr_report = {'wave_id': wave, 'matrix': [{'combo_id': f'{wave}-1', 'predicted_tok_s': 500.0, 'actual_tok_s': 300.0, 'parity': True}]}

    calls: list[tuple[str, float, float]] = []

    def legacy_latest(store=None):
        return {'gpu_bw_efficiency': 0.72, 'samples': len(calls)}

    def legacy_predict(pack, *, full_gpu=True):
        return {'predicted_decode_tok_s': 560.0}

    def legacy_calibrate(store, task_id, request_id, *, predicted_decode_tok_s, measured_decode_tok_s, full_gpu=True):
        calls.append((request_id, predicted_decode_tok_s, measured_decode_tok_s))
        val = {'gpu_bw_efficiency': 0.55, 'samples': len(calls), 'last_request_id': request_id}
        store.append_observation(task_id, {'kind': 'predictor_calibration', 'values': val})
        return val

    fake_predictor = SimpleNamespace(
        CALIBRATION_KIND='predictor_calibration',
        latest_calibration=legacy_latest,
        predict_candidate=legacy_predict,
        calibrate_predictor=legacy_calibrate,
    )
    monkeypatch.setattr('jiuwenswarm.factory.perf_predictor', fake_predictor)

    with Store(home) as store:
        res1 = executor._calibrate_wave_predictor(store, campaign_id, spec, cdr_report, board)
        assert res1['samples'] == 2
        assert [c[0] for c in calls] == [f'{wave}:stock', f'{wave}:{wave}-1']
        # Second call is still idempotent
        res2 = executor._calibrate_wave_predictor(store, campaign_id, spec, cdr_report, board)
        assert res2['samples'] == 2
        assert len(calls) == 2


# ---------------------------------------------------------------------------
# 4. factory_scheduler_http.py SQLite Read-Only Discipline
# ---------------------------------------------------------------------------

def test_scheduler_http_readonly_paths_never_open_writable_store_under_active_wal_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    sched_root = tmp_path / 'sched root'  # includes space to verify URI-safe readonly opens
    home = sched_root / 'sched-run-01'
    task_id = 'sched-task-1'
    req_id = 'labreq-ro-0001'
    pkg_id = 'pkg-ro-01'

    with Store(home) as writer:
        real_contract = Path(scheduler.__file__).resolve().parent / 'contracts' / 'star-deepseek-v2.json'
        contract_bytes = real_contract.read_bytes()
        contract_sha = hashlib.sha256(contract_bytes).hexdigest()
        writer.create_task({
            'task_id': task_id,
            'objective': 'Readonly HTTP test',
            'contract_id': 'star-deepseek-v2',
            'constraints': {'contract_sha256': contract_sha},
            'allowed_effects': ['workspace.read'],
        })
        _store_artifact_compat(writer, task_id, f'release-contract:{contract_sha}', contract_bytes, 'application/json')
        taskgraph.seed_plan(writer, writer.get_task(task_id))
        package = {
            'schema': 'factory.lab-package/1',
            'package_id': pkg_id,
            'origin': {'task_id': task_id, 'node_id': 'deliver'},
            'contract': {'id': 'c1', 'sha256': '1' * 64, 'document': {'schema': 'factory.contract/2', 'contract_id': 'c1', 'arms': [], 'target': {'profile': 'bluezone-sm89'}}},
            'lab_task': {'schema': 'factory.lab-task/1', 'lab_task_id': 'lt-1', 'arms': {}, 'tests': [], 'deliverables': {'files': [], 'sections': []}},
            'subjects': {},
        }
        _store_artifact_compat(writer, task_id, f'lab-package:{pkg_id}', json.dumps(package).encode('utf-8'), 'application/json')
        report_body = {
            'schema': 'factory.lab-report/1',
            'request_id': req_id,
            'package_id': pkg_id,
            'lab_task_id': 'lt-1',
            'contract': {'id': 'c1', 'sha256': '1' * 64},
            'outcome': 'completed',
            'checks': [],
            'results': [],
            'not_run': [],
            'files': [],
            'sections': {},
        }
        envelope = {'id': 'm-1', 'request_id': req_id, 'sender': 'lab', 'seq': 1, 'type': 'report', 'body': report_body, 'files': []}
        _store_artifact_compat(writer, task_id, f'{req_id}:report.json', json.dumps(envelope).encode('utf-8'), 'application/json')
        writer.append_observation(task_id, {
            'obs_id': f'{req_id}:request',
            'kind': 'lab_request',
            'values': {'request_id': req_id, 'package_id': pkg_id, 'state': 'requested'},
            'source_artifacts': [f'lab-package:{pkg_id}'],
        })
        writer.append_observation(task_id, {
            'obs_id': f'{req_id}:report',
            'kind': 'lab_report',
            'values': {
                'request_id': req_id,
                'package_id': pkg_id,
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'problems': [],
                'files': [],
            },
            'source_artifacts': [f'{req_id}:report.json'],
        })

        # Hold an active WAL write lock AND forbid any writable Store() / Controller() instantiation!
        writer._db.execute('BEGIN IMMEDIATE')
        try:
            def forbid_write_init(*args, **kwargs):
                raise AssertionError('Read-only inspection path opened a writable Store!')

            monkeypatch.setattr(Store, '__init__', forbid_write_init)

            svc = FactorySchedulerService(root=sched_root, planner_root=tmp_path / 'plans')
            homes = svc._homes()
            assert len(homes) == 1
            run_id = homes[0][0]

            listed = svc.listing()
            assert len(listed['runs']) == 1 and listed['runs'][0]['run_id'] == run_id

            detail = svc.detail(run_id)
            assert detail['task_id'] == task_id

            rr = svc.run_record(run_id)
            assert (rr['task'].get('id') or rr['task'].get('task_id')) == task_id

            first_node = detail['graph']['nodes'][0]['node_id']
            brief = svc.node_brief(run_id, first_node)
            assert (brief.get('node_id') or (brief.get('node') or {}).get('node_id')) == first_node

            # start_controller probe must also use Store.open_readonly (fails preflight 503 without writable Store)
            with pytest.raises(Exception) as start_exc:
                svc.start_controller(run_id)
            assert getattr(start_exc.value, 'status_code', None) == 503
        finally:
            writer._db.rollback()
