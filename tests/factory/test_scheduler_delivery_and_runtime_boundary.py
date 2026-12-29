"""Seeded negative-control and behavior tests for Scheduler->Lab delivery (#582),
runtime-flag idem_key collisions & multi-receipt crash idempotency (#600),
pre-seal Bluezone runtime JSON validation, node_check loop fixes, and P1-1
cross-CC candidate-hash mismatch warning.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import types
from types import SimpleNamespace

import pytest

from jiuwenswarm.factory import (
    cc_mimo_tools,
    final_binding,
    lab_manager,
    lab_source_models,
    node_check,
    node_finalize,
    perf_predictor,
    scheduler,
    scheduler_direct,
    taskgraph,
    telemetry,
)
from jiuwenswarm.factory.lab_mailbox import Mailbox
from jiuwenswarm.factory.store import Store
from jiuwenswarm.factory.variant_matrix import SlotOption, SlotSpec

REPO = Path(__file__).resolve().parents[2]
STAR_CONTRACT = REPO / 'jiuwenswarm' / 'factory' / 'contracts' / 'star-deepseek-v2.json'


@pytest.fixture(autouse=True)
def _win32_posix_compat(tmp_path, monkeypatch):
    """Store._fsync_dir and telemetry.fcntl are POSIX-only; shim on Windows only."""
    if os.name == 'nt':
        if not hasattr(os, 'O_DIRECTORY'):
            monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _path: None))
        if getattr(telemetry, 'fcntl', None) is None:
            fake_fcntl = types.SimpleNamespace(LOCK_EX=2, LOCK_SH=1, LOCK_NB=4, LOCK_UN=8, flock=lambda *_a: None)
            monkeypatch.setattr(telemetry, 'fcntl', fake_fcntl)
        monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path / 'xdg'))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(repo), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _init_repo(repo: Path, files: dict[str, str] | None = None) -> tuple[str, str]:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, 'init', '-q')
    for rel, content in (files or {'kernel.cu': 'int k() { return 0; }\n'}).items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-qm', 'base')
    return _git(repo, 'rev-parse', 'HEAD'), _git(repo, 'rev-parse', 'HEAD^{tree}')


def _make_worktree_variant(base_repo: Path, wt: Path, rel: str, content: str) -> tuple[str, str]:
    _git(base_repo, 'worktree', 'add', '--detach', str(wt), 'HEAD')
    path = wt / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')
    _git(wt, 'add', rel)
    _git(wt, 'commit', '-qm', f'edit-{rel}')
    return _git(wt, 'rev-parse', 'HEAD'), _git(wt, 'rev-parse', 'HEAD^{tree}')


def _single_arm_contract(contract_id: str = 'c-single', target_profile: str = 'bluezone-sm89') -> dict:
    return {
        'schema': 'factory.contract/2',
        'contract_id': contract_id,
        'version': 1,
        'title': 'Single-arm CDR delivery test',
        'purpose': 'Evaluate CDR candidates on a single candidate arm',
        'scope': {'covers': ['decode'], 'excludes': []},
        'subject': {'engine': {'name': 'llama.cpp'}},
        'target': {'profile': target_profile},
        'execution': {'by': 'lab_agent'},
        'arms': [
            {'id': 'stock', 'role': 'baseline', 'summary': 'Stock baseline'},
            {'id': 'candidate', 'role': 'candidate', 'summary': 'Candidate arm'},
        ],
        'measurement': {
            'primary': 'decode',
            'protocol': {'repeats': 1, 'order': 'sequential'},
            'metrics': {'decode': {'unit': 'tokens/s', 'better': 'higher', 'how': 'measure'}},
        },
        'workload': {'tool': 'llama-server', 'argv': [], 'requests': [{'id': 'prompt'}]},
        'correctness': {
            'equivalence': 'bit_exact_tokens',
            'reference': {'arm': 'stock'},
            'checks': [
                {'id': 'parity', 'does': 'Check parity.', 'applies_to': ['stock', 'candidate']},
            ],
        },
    }


def _multi_arm_contract(contract_id: str = 'c-multi', target_profile: str = 'bluezone-sm89', n_arms: int = 2) -> dict:
    doc = _single_arm_contract(contract_id=contract_id, target_profile=target_profile)
    cand_ids = [f'candidate-{i}' for i in range(1, n_arms + 1)]
    doc['arms'] = [
        {'id': 'stock', 'role': 'baseline', 'summary': 'Stock baseline'},
        *[{'id': cid, 'role': 'candidate', 'summary': f'Candidate {cid}'} for cid in cand_ids],
    ]
    doc['correctness']['checks'] = [
        {'id': 'parity', 'does': 'Check parity.', 'applies_to': ['stock', *cand_ids]},
    ]
    return doc


def _setup_cdr_delivery_env(
    tmp_path: Path,
    monkeypatch,
    *,
    contract: dict,
    manifest: dict,
    constraints: dict,
    task_id: str = 't-cdr-deliver',
    node_id: str = 'deliver',
    source_extra: dict | None = None,
):
    home = tmp_path / 'factory'
    mb = Mailbox(tmp_path / 'mailbox')
    store = Store(home)
    base_commit = next(iter(manifest['sources'].values()))['base_commit']
    store.create_task({
        'task_id': task_id,
        'objective': 'Deliver CDR wave',
        'contract_id': contract['contract_id'],
        'constraints': {'lab_delivery': 'custody', **constraints},
        'allowed_effects': ['workspace.read', 'workspace.write'],
        'target': contract['target']['profile'],
        'budget': {'max_steps': 16},
        'source': {'subpath': 'llama.cpp.git', 'pre_integration_commit': base_commit, **(source_extra or {})},
    })
    deliver_node = {
        'node_id': node_id,
        'kind': 'deliver',
        'title': 'Deliver CDR candidates',
        'state': 'ready',
        'depends_on': ['combine_cdr'],
        'final_contract': 'f' * 64,
        'check': {'outputs': [{'name': 'lab_request', 'kind': 'lab_request'}]},
        'objective': 'Deliver CDR candidates',
    }
    fake_binding = {'node_id': node_id, 'digest': 'd' * 64, 'final_digest': 'f' * 64}
    monkeypatch.setattr(scheduler_direct, '_upstream_cdr_manifest', lambda *_a, **_kw: manifest)
    monkeypatch.setattr(final_binding, 'frozen_binding', lambda _s, _t, nid: fake_binding if nid == node_id else None)
    monkeypatch.setattr(final_binding, 'require_binding_current', lambda *_a, **_kw: None)
    monkeypatch.setattr(scheduler, 'bind_dispatch', lambda *_a, **_kw: fake_binding)
    monkeypatch.setattr(taskgraph, 'plan_get', lambda *_a, **_kw: {'rev': 1, 'nodes': [deliver_node]})

    lm = lab_manager.LabManager(store, mailbox=mb, route='mailbox')
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    monkeypatch.setattr(lm, '_contract', lambda _task, _cid: (contract, digest))
    return store, mb, lm, deliver_node


def _prelim_node(
    node_id,
    *,
    kind='inspect',
    objective='Inspect pinned engine source',
    predecessors=(),
    output_name='engine_map',
    output_kind='evidence',
    criteria=('Record source hooks',),
    hands_to='lab_manager',
    ccs=None,
    review=True,
    effects=('process.exec', 'workspace.read'),
):
    slot = dict(id='bind', at='ccs', kind='ccs')
    slot['from'] = 'catalog'
    if ccs is None:
        ccs = [dict(cc='factory.engine_inspector', outputs=[output_name], checker=dict(tools=[]))]
    return dict(
        node_id=node_id,
        kind=kind,
        stage='preliminary',
        objective=objective,
        predecessors=list(predecessors),
        inputs=[],
        outputs=[dict(name=output_name, kind=output_kind, required=True, criteria=list(criteria))],
        ccs=ccs,
        verifier=dict(review=review),
        hands_to=hands_to,
        slots=[slot],
        authority_ceiling=dict(workspace='read', effects=list(effects)),
    )


def _write_format2_contract(path: Path, *, contract_id='seam-contract', version=1, nodes=None):
    if nodes is None:
        nodes = [_prelim_node('inspect', hands_to='deliver')]
    else:
        nodes = list(nodes)
    if not any(n['kind'] == 'deliver' for n in nodes):
        referenced = {dep for n in nodes for dep in n.get('predecessors', ())}
        leaves = [n['node_id'] for n in nodes if n['node_id'] not in referenced]
        for n in nodes:
            if n['node_id'] in leaves and n.get('hands_to') == 'lab_manager':
                n['hands_to'] = 'deliver'
        nodes.append(_prelim_node(
            'deliver',
            kind='deliver',
            objective='Deliver verified outputs',
            predecessors=leaves,
            output_name='lab_request',
            output_kind='lab_request',
            criteria=('Publish to lab manager',),
            ccs=[dict(cc='factory.lab_manager', outputs=['lab_request'], checker=dict(tools=[]))],
            review=False,
            hands_to='lab_manager',
            effects=('process.exec',),
        ))
    doc = json.loads(STAR_CONTRACT.read_text(encoding='utf-8'))
    doc['contract_id'] = contract_id
    doc['version'] = version
    doc['extensions']['factory.node-contracts'] = dict(format='factory.node-contracts/2', nodes=nodes)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(doc, indent=2).encode('utf-8')
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest(), doc


def _graph_node(store: Store, task_id: str, node_id: str) -> dict:
    return next(n for n in taskgraph.plan_get(store, task_id)['nodes'] if n['node_id'] == node_id)


# ---------------------------------------------------------------------------
# 1. #582 Single-arm CDR fan-out + compile-once dedup + lab_source_models:63
# ---------------------------------------------------------------------------
def test_582_single_arm_cdr_fans_out_all_8_rows_with_compile_once_dedup(tmp_path: Path, monkeypatch):
    base_repo = tmp_path / 'base'
    base_commit, _ = _init_repo(base_repo)
    wt1 = tmp_path / 'wt-a'
    wt2 = tmp_path / 'wt-b'
    c1, t1 = _make_worktree_variant(base_repo, wt1, 'kernel.cu', 'int k() { return 1; }\n')
    c2, t2 = _make_worktree_variant(base_repo, wt2, 'kernel.cu', 'int k() { return 2; }\n')

    runtimes = [
        ({}, {}),
        ({'GGML_CUDA_GRAPH_OPT': '1'}, {}),
        ({}, {'-fa': 'on'}),
        ({'GGML_CUDA_GRAPH_OPT': '1'}, {'-fa': 'on', '-ub': '512'}),
    ]
    deliveries = []
    idx = 0
    for skey in ('src-a', 'src-b'):
        for env_flags, launch_flags in runtimes:
            idx += 1
            deliveries.append({
                'combo_id': f'wave-{idx}',
                'source_key': skey,
                'choices': {'C': skey, 'R': f'r{idx}'},
                'env_flags': dict(env_flags),
                'launch_flags': dict(launch_flags),
            })
    manifest = {
        'unique_count': 2,
        'total_combos': 8,
        'sources': {
            'src-a': {'ok': True, 'worktree_dir': str(wt1), 'base_commit': base_commit, 'tree': t1, 'commit': c1},
            'src-b': {'ok': True, 'worktree_dir': str(wt2), 'base_commit': base_commit, 'tree': t2, 'commit': c2},
        },
        'deliveries': deliveries,
    }
    contract = _single_arm_contract()
    store, mb, lm, node = _setup_cdr_delivery_env(
        tmp_path, monkeypatch, contract=contract, manifest=manifest,
        constraints={
            'shared_stock_policy': {'mode': 'reuse_compatible_or_measure_once', 'owner': 'lab_manager'},
            'delivery': {'min_deliveries': 1, 'max_deliveries': 8, 'attempt_budget': 8},
        },
    )
    try:
        bundle_calls = []
        orig_bundle = lm.source_bundle

        def counting_bundle(*args, **kwargs):
            bundle_calls.append(kwargs.get('checkout'))
            return orig_bundle(*args, **kwargs)

        monkeypatch.setattr(lm, 'source_bundle', counting_bundle)
        res = scheduler_direct.try_direct_source_deliver(store, 't-cdr-deliver', node, manager=lm)
        assert res is not None and res['mode'] == 'direct_source_deliver'
        assert res['delivery_count'] == 8
        assert res['unique_bundles'] == 2
        assert len(bundle_calls) == 2  # Compile-once dedup!
        assert len(res['request_ids']) == 8
        assert len(set(res['request_ids'])) == 8
        assert len(mb.requests()) == 8

        # Every sealed package must satisfy lab_source_models.native_source_subject (len(arms) == 1).
        for req_id in res['request_ids']:
            pkg = mb.package(req_id)
            assert list(pkg['lab_task']['arms'].keys()) == ['candidate']
            assert lab_source_models.native_source_subject(pkg) == 'candidate'

        task = store.get_task('t-cdr-deliver')
        complete = scheduler_direct._custody_complete(store, task, node)
        assert len(complete) == 8
        assert lab_manager.custody_receipt(store, task, node) == complete[0]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Delivery budget (attempt_budget) + calibration + stock-tree runtime filter
# ---------------------------------------------------------------------------
def test_try_direct_combine_cdr_honors_attempt_budget_and_calibration(tmp_path: Path):
    base_repo = tmp_path / 'base'
    base_commit, _ = _init_repo(base_repo)
    store = Store(tmp_path / 'factory')
    try:
        store.create_task({
            'task_id': 't-budget',
            'objective': 'Honor attempt_budget and calibration',
            'constraints': {
                'target_profile': 'bluezone-sm89',
                'delivery': {'min_deliveries': 1, 'max_deliveries': 16, 'attempt_budget': 3},
            },
        })
        r_slot = SlotSpec(
            name='R_runtime',
            dimension='R',
            owned_paths=(),
            options=(
                SlotOption('stock'),
                SlotOption('r1', env_flags={'GGML_CUDA_GRAPH_OPT': '1'}),
                SlotOption('r2', launch_flags={'-fa': 'on'}),
                SlotOption('r3', env_flags={'GGML_CUDA_GRAPH_OPT': '1'}, launch_flags={'-fa': 'on'}),
            ),
        )
        node = {'node_id': 'combine_cdr', 'kind': 'merge', 'depends_on': [], 'capsules': ['scheduler.select_cdr_wave']}

        uncal = scheduler_direct.try_direct_combine_cdr(
            store, 't-budget', node, wave_dir=tmp_path / 'w-uncal',
            base_repo=base_repo, base_ref=base_commit, runtime_slot=r_slot,
        )
        assert uncal is not None
        assert uncal['selected_count'] == 3  # Honored constraints.delivery.attempt_budget=3 (not 16)
        uncal_rep = json.loads(Path(uncal['report_path']).read_text(encoding='utf-8'))
        uncal_scores = [row['predicted_tok_s'] for row in uncal_rep['matrix']]

        # Record real calibration shifting bluezone-sm89 efficiency significantly downward.
        perf_predictor.calibrate_predictor(
            store, 't-budget', 'req-cal-1',
            predicted_decode_tok_s=645.76, measured_decode_tok_s=280.0,
            target_profile='bluezone-sm89',
        )
        store.create_task({
            'task_id': 't-budget-cal',
            'objective': 'Use persisted calibration in next wave',
            'constraints': {
                'target_profile': 'bluezone-sm89',
                'delivery': {'min_deliveries': 1, 'max_deliveries': 16, 'attempt_budget': 3},
            },
        })
        cal = scheduler_direct.try_direct_combine_cdr(
            store, 't-budget-cal', node, wave_dir=tmp_path / 'w-cal',
            base_repo=base_repo, base_ref=base_commit, runtime_slot=r_slot,
        )
        cal_rep = json.loads(Path(cal['report_path']).read_text(encoding='utf-8'))
        cal_scores = [row['predicted_tok_s'] for row in cal_rep['matrix']]
        assert max(cal_scores) < min(uncal_scores)
    finally:
        store.close()


def test_deliver_cdr_manifest_keeps_pure_runtime_variants_and_drops_noop_stock(tmp_path: Path, monkeypatch):
    base_repo = tmp_path / 'base'
    base_commit, stock_tree = _init_repo(base_repo)
    baseline_subject = {
        'kind': 'source',
        'identity': {'base_commit': base_commit, 'head_tree': stock_tree, 'artifact_id': 'base-art'},
        'transfer': 'none',
    }
    contract = _single_arm_contract()

    # Case A: manifest with 1 stock-identical no-op + 2 pure-runtime variants on stock_tree.
    manifest_mixed = {
        'unique_count': 1,
        'total_combos': 3,
        'sources': {
            'stock-src': {'ok': True, 'worktree_dir': str(base_repo), 'base_commit': base_commit,
                          'tree': stock_tree, 'commit': base_commit},
        },
        'deliveries': [
            {'combo_id': 'noop', 'source_key': 'stock-src', 'choices': {'C': 'stock', 'R': 'stock'},
             'env_flags': {}, 'launch_flags': {}},
            {'combo_id': 'rt-env', 'source_key': 'stock-src', 'choices': {'C': 'stock', 'R': 'graph'},
             'env_flags': {'GGML_CUDA_GRAPH_OPT': '1'}, 'launch_flags': {}},
            {'combo_id': 'rt-launch', 'source_key': 'stock-src', 'choices': {'C': 'stock', 'R': 'fa'},
             'env_flags': {}, 'launch_flags': {'-fa': 'on'}},
        ],
    }
    store, mb, lm, node = _setup_cdr_delivery_env(
        tmp_path / 'mixed', monkeypatch, contract=contract, manifest=manifest_mixed,
        constraints={'delivery': {'attempt_budget': 8}},
        source_extra={'baseline_subject': baseline_subject},
    )
    try:
        res = scheduler_direct.try_direct_source_deliver(store, 't-cdr-deliver', node, manager=lm)
        assert res is not None
        assert res['delivery_count'] == 2  # Dropped no-op, kept both pure-runtime variants!
        assert len(mb.requests()) == 2
        from jiuwenswarm.factory.lab_source_models import native_source_subject
        for rid in res['request_ids']:
            pkg = mb.package(rid)
            assert native_source_subject(pkg) == 'candidate'
            assert list(pkg['lab_task']['arms']) == ['candidate']
            assert list(pkg['subjects']) == ['candidate']
            assert pkg['contract']['document']['correctness']['reference']['arm'] == 'stock'
        envs_and_args = [
            (mb.package(rid)['lab_task']['arms']['candidate'].get('env'),
             mb.package(rid)['lab_task']['arms']['candidate'].get('args'))
            for rid in res['request_ids']
        ]
        assert ({'GGML_CUDA_GRAPH_OPT': '1'}, None) in envs_and_args
        assert (None, ['--flash-attn', 'on']) in envs_and_args
    finally:
        store.close()

    # Case B: manifest with ONLY a stock-identical no-op row when baseline is required -> returns None!
    manifest_noop = {
        'unique_count': 1,
        'total_combos': 1,
        'sources': manifest_mixed['sources'],
        'deliveries': [manifest_mixed['deliveries'][0]],
    }
    store2, mb2, lm2, node2 = _setup_cdr_delivery_env(
        tmp_path / 'noop', monkeypatch, contract=contract, manifest=manifest_noop,
        constraints={'delivery': {'attempt_budget': 8}},
        source_extra={'baseline_subject': baseline_subject},
    )
    try:
        assert scheduler_direct.try_direct_source_deliver(store2, 't-cdr-deliver', node2, manager=lm2) is None
        assert mb2.requests() == []
    finally:
        store2.close()

    # Implicit stock must never silently substitute a different pinned tree.
    mismatch = dict(baseline_subject, identity=dict(baseline_subject['identity'], head_tree='f' * 40))
    store3, mb3, lm3, node3 = _setup_cdr_delivery_env(
        tmp_path / 'wrong-stock', monkeypatch, contract=contract, manifest=manifest_mixed,
        constraints={'delivery': {'attempt_budget': 8}}, source_extra={'baseline_subject': mismatch},
    )
    try:
        assert scheduler_direct.try_direct_source_deliver(store3, 't-cdr-deliver', node3, manager=lm3) is None
        assert mb3.requests() == []
    finally:
        store3.close()


# ---------------------------------------------------------------------------
# 3. #600 Runtime-flag idem_key collision under run_id (multi-arm + single-arm)
# ---------------------------------------------------------------------------
def test_600_multi_arm_idem_key_includes_runtime_flags_without_collision(tmp_path: Path, monkeypatch):
    base_repo = tmp_path / 'base'
    base_commit, _ = _init_repo(base_repo)
    wt1 = tmp_path / 'wt-a'
    c1, t1 = _make_worktree_variant(base_repo, wt1, 'kernel.cu', 'int k() { return 7; }\n')

    manifest = {
        'unique_count': 1,
        'total_combos': 4,
        'sources': {
            'src-a': {'ok': True, 'worktree_dir': str(wt1), 'base_commit': base_commit, 'tree': t1, 'commit': c1},
        },
        'deliveries': [
            {'combo_id': 'w1', 'source_key': 'src-a', 'env_flags': {'GGML_CUDA_GRAPH_OPT': '1'}, 'launch_flags': {}},
            {'combo_id': 'w2', 'source_key': 'src-a', 'env_flags': {}, 'launch_flags': {'-fa': 'on'}},
            {'combo_id': 'w3', 'source_key': 'src-a', 'env_flags': {'GGML_CUDA_GRAPH_OPT': '1'}, 'launch_flags': {'-fa': 'on'}},
            {'combo_id': 'w4', 'source_key': 'src-a', 'env_flags': {}, 'launch_flags': {'-fa': 'on', '-ub': '512'}},
        ],
    }
    contract = _multi_arm_contract(n_arms=2)
    store, mb, lm, node = _setup_cdr_delivery_env(
        tmp_path, monkeypatch, contract=contract, manifest=manifest,
        constraints={
            'shared_stock_policy': {'mode': 'reuse_compatible_or_measure_once', 'owner': 'lab_manager'},
            'delivery': {'attempt_budget': 4},
        },
    )
    try:
        # Contract slots repeat, but a native request must carry exactly one candidate.
        res = scheduler_direct.try_direct_source_deliver(store, 't-cdr-deliver', node, manager=lm)
        assert res is not None
        assert res['delivery_count'] == 4
        assert res['unique_bundles'] == 1
        assert res['expected_count'] == len(set(res['expected_idem_keys'])) == 4
        assert len(res['request_ids']) == len(set(res['request_ids'])) == len(mb.requests()) == 4
        from jiuwenswarm.factory.lab_source_models import native_source_subject
        packages = [mb.package(rid) for rid in res['request_ids']]
        assert [native_source_subject(pkg) for pkg in packages] == ['candidate'] * 4
        assert [list(pkg['lab_task']['arms']) for pkg in packages] == [['candidate-1'], ['candidate-2']] * 2
        for pkg in packages:
            assert all(test['arms'] == list(pkg['lab_task']['arms']) for test in pkg['lab_task']['tests'])
        arms = [next(iter(pkg['lab_task']['arms'].values())) for pkg in packages]
        assert [arm.get('env') for arm in arms] == [{'GGML_CUDA_GRAPH_OPT': '1'}, None] * 2
        assert [arm.get('args') for arm in arms] == [
            None, ['--flash-attn', 'on'], ['--flash-attn', 'on'],
            ['--flash-attn', 'on', '--ubatch-size', '512'],
        ]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. #600 Multi-receipt crash idempotency (crash after 3 of 8 -> no premature close -> clean resume)
# ---------------------------------------------------------------------------
def test_600_crash_after_3_of_8_prevents_premature_close_and_resumes_idempotently(tmp_path: Path, monkeypatch):
    base_repo = tmp_path / 'base'
    base_commit, _ = _init_repo(base_repo)
    wt1 = tmp_path / 'wt-a'
    wt2 = tmp_path / 'wt-b'
    c1, t1 = _make_worktree_variant(base_repo, wt1, 'kernel.cu', 'int k() { return 11; }\n')
    c2, t2 = _make_worktree_variant(base_repo, wt2, 'kernel.cu', 'int k() { return 22; }\n')

    runtimes = [
        ({}, {}),
        ({'GGML_CUDA_GRAPH_OPT': '1'}, {}),
        ({}, {'-fa': 'on'}),
        ({'GGML_CUDA_GRAPH_OPT': '1'}, {'-fa': 'on', '-ub': '512'}),
    ]
    deliveries = []
    idx = 0
    for skey in ('src-a', 'src-b'):
        for env_flags, launch_flags in runtimes:
            idx += 1
            deliveries.append({
                'combo_id': f'wave-{idx}',
                'source_key': skey,
                'env_flags': dict(env_flags),
                'launch_flags': dict(launch_flags),
            })
    manifest = {
        'unique_count': 2,
        'total_combos': 8,
        'sources': {
            'src-a': {'ok': True, 'worktree_dir': str(wt1), 'base_commit': base_commit, 'tree': t1, 'commit': c1},
            'src-b': {'ok': True, 'worktree_dir': str(wt2), 'base_commit': base_commit, 'tree': t2, 'commit': c2},
        },
        'deliveries': deliveries,
    }
    contract = _single_arm_contract()
    store, mb, lm, node = _setup_cdr_delivery_env(
        tmp_path, monkeypatch, contract=contract, manifest=manifest,
        constraints={
            'shared_stock_policy': {'mode': 'reuse_compatible_or_measure_once', 'owner': 'lab_manager'},
            'delivery': {'attempt_budget': 8},
        },
    )
    try:
        orig_send = lm.send
        orig_post = mb.post
        post_calls = []

        def counting_post(req_id, *args, **kwargs):
            post_calls.append(req_id)
            return orig_post(req_id, *args, **kwargs)

        monkeypatch.setattr(mb, 'post', counting_post)

        send_count = {'n': 0}

        def crash_on_4th(*args, **kwargs):
            send_count['n'] += 1
            if send_count['n'] == 4:
                raise OSError('simulated worker crash after 3 of 8 sends')
            return orig_send(*args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(lm, 'send', crash_on_4th)
            first = scheduler_direct.try_direct_source_deliver(store, 't-cdr-deliver', node, manager=lm)
            assert first is None  # Crashed mid-fanout

        task = store.get_task('t-cdr-deliver')
        partial_ids = [item['id'] for item in store.query('t-cdr-deliver', kinds=['lab_request'])['items']]
        assert len(partial_ids) == 3
        # Premature closure MUST be blocked while 5 of 8 remain unpublished!
        assert scheduler_direct._custody_complete(store, task, node) == []
        with pytest.raises(node_check.ClosureBlocked):
            node_check.gate(
                store, 't-cdr-deliver',
                {node['node_id']: dict(node, state='ready', evidence_ids=[])},
                {node['node_id']: dict(node, state='done', evidence_ids=partial_ids)},
            )

        # Resume after crash: must complete rows 4..8 and NOT re-post rows 1..3!
        resumed = scheduler_direct.try_direct_source_deliver(store, 't-cdr-deliver', node, manager=lm)
        assert resumed is not None
        assert len(resumed['request_ids']) == 8
        assert len(mb.requests()) == 8
        assert len(post_calls) == 8  # Zero duplicate POSTs for rows 1..3!

        complete_receipts = scheduler_direct._custody_complete(store, task, node)
        assert len(complete_receipts) == 8
        assert set(partial_ids).issubset(complete_receipts)
        # node_check.gate now accepts closure once all 8 receipts are cited.
        node_check.gate(
            store, 't-cdr-deliver',
            {node['node_id']: dict(node, state='ready', evidence_ids=[])},
            {node['node_id']: dict(node, state='done', evidence_ids=complete_receipts)},
        )

        # Calling direct delivery again after all 8 are complete is a clean no-op.
        assert scheduler_direct.try_direct_source_deliver(store, 't-cdr-deliver', node, manager=lm) is None
        assert len(post_calls) == 8
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. try_direct_reuse_inspect: honest fallback without swallowing errors
# ---------------------------------------------------------------------------
def test_try_direct_reuse_inspect_honest_on_finalized_node_and_no_silent_swallow(tmp_path: Path, monkeypatch):
    store = Store(tmp_path / 'factory')
    try:
        store.create_task({'task_id': 't-reuse', 'objective': 'inspect'})
        node = {
            'node_id': 'inspect_engine',
            'kind': 'inspect',
            'state': 'ready',
            'final_contract': 'a' * 64,
            'check': {'outputs': [{'name': 'engine_map', 'kind': 'evidence'}]},
        }
        monkeypatch.setattr(
            scheduler, 'check_cross_run_reuse',
            lambda _h, _t, _n: {'action': 'reuse_receipt', 'compat_key': 'c' * 64, 'record': {'task_id': 'old'}},
        )
        monkeypatch.setattr(node_check, 'pending', lambda *_a, **_kw: 'output engine_map needs a passing node check')
        monkeypatch.setattr(taskgraph, '_apply_patch', lambda *_a, **_kw: pytest.fail('Must not attempt doomed patch'))

        assert scheduler_direct.try_direct_reuse_inspect(store, 't-reuse', node) is None
        blocked = scheduler._host_records(store, 't-reuse', 'direct_reuse_blocked')
        assert len(blocked) == 1
        assert 'engine_map' in blocked[0][1]['reason']

        # Unexpected internal error when pending() passes must NOT be silently swallowed.
        monkeypatch.setattr(node_check, 'pending', lambda *_a, **_kw: None)
        monkeypatch.setattr(taskgraph, 'plan_get', lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError('db boom')))
        with pytest.raises(RuntimeError, match='db boom'):
            scheduler_direct.try_direct_reuse_inspect(store, 't-reuse', node)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 6. Pre-seal Bluezone runtime JSON guards (cc_mimo_tools & scheduler_direct)
# ---------------------------------------------------------------------------
def test_596_local_patch_check_rejects_bad_runtime_json_fast(tmp_path: Path):
    repo = tmp_path / 'repo'
    base_commit, _ = _init_repo(repo)
    (repo / 'factory-bluezone-runtime.json').write_text(
        json.dumps({'LLAMA_BLUEZONE_CUDA_DECODE': '1'}), encoding='utf-8',
    )
    bad_res = cc_mimo_tools.local_patch_check(repo, base_commit=base_commit)
    assert bad_res['passed'] is False
    assert any('factory-bluezone-runtime.json' in issue for issue in bad_res['issues']), bad_res['issues']

    (repo / 'factory-bluezone-runtime.json').write_text(
        json.dumps({
            'switches': {'LLAMA_BLUEZONE_CUDA_DECODE': True},
            'env': {'LLAMA_WORKSPACE_BUDGET_MIB': 2048},
        }),
        encoding='utf-8',
    )
    good_res = cc_mimo_tools.local_patch_check(repo, base_commit=base_commit)
    assert good_res['passed'] is True, good_res['issues']


def test_596_compose_candidate_rejects_bad_runtime_json_before_sealing(tmp_path: Path):
    base_repo = tmp_path / 'base'
    base_commit, _ = _init_repo(base_repo)
    wt_bad = tmp_path / 'wt-bad'
    _make_worktree_variant(
        base_repo, wt_bad, 'factory-bluezone-runtime.json',
        json.dumps({'LLAMA_BLUEZONE_CUDA_DECODE': '1'}) + '\n',
    )
    bad_patch, bad_sha, touched = scheduler_direct._extract_sealed_patch(wt_bad, base_commit)

    compute = SlotSpec('C_opt', touched, dimension='C', options=(
        SlotOption('stock'),
        SlotOption('bad_rt', patch=bad_patch, patch_sha256=bad_sha),
    ))
    runtime = SlotSpec('R_rt', (), dimension='R', options=(
        SlotOption('stock'),
        SlotOption('fa', launch_flags={'-fa': 'on'}),
    ))
    res = scheduler_direct.try_direct_combine_cdr(
        None, 't-rt-check', {'node_id': 'combine_cdr'}, wave_dir=tmp_path / 'wave',
        base_repo=base_repo, base_ref=base_commit, sealed_slots=(compute, runtime),
        deliveries_budget=2,
        predictor=lambda c: 999.0 if c.choices.get('C_opt') == 'bad_rt' else 100.0,
    )
    manifest = json.loads(Path(res['manifest_path']).read_text(encoding='utf-8'))
    report = json.loads(Path(res['report_path']).read_text(encoding='utf-8'))
    assert {row['choices']['C_opt'] for row in manifest['deliveries']} == {'stock'}
    assert any(
        rej['choices'].get('C_opt') == 'bad_rt' and rej['conflict'].get('stage') == 'runtime_json'
        for rej in report['composition_rejections']
    ), report['composition_rejections']


def test_w1_scheduler_contracts_delegation_when_present(monkeypatch):
    import sys

    seen = []

    def fake_budget(task, *, deliveries_budget=None, default=16):
        seen.append(('budget', deliveries_budget, default))
        return 7

    def fake_target(task, *, explicit=None, selection_options=None, default=None):
        seen.append(('target', explicit, selection_options))
        return 'spark-gb10'

    fake_mod = SimpleNamespace(delivery_budget=fake_budget, task_target_profile=fake_target)
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.scheduler_contracts', fake_mod)
    assert scheduler_direct._delivery_budget({'constraints': {'delivery': {'attempt_budget': 2}}}) == 7
    assert scheduler_direct._task_target_profile({'target': 'bluezone-sm89'}, explicit='spark-gb10') == 'spark-gb10'
    assert seen == [('budget', None, 16), ('target', 'spark-gb10', None)]


# ---------------------------------------------------------------------------
# 7. node_check loop fixes (fast-verify engine_map guard, local_patch_check, closure_checks)
# ---------------------------------------------------------------------------
def test_fast_verification_refuses_inspect_node_without_engine_map(tmp_path: Path, monkeypatch):
    contract_path = tmp_path / 'fast-inspect.json'
    sha, _ = _write_format2_contract(contract_path, contract_id='fast-inspect')
    monkeypatch.setenv('FACTORY_FAST_INSPECT_ENGINE', '1')
    with Store(tmp_path / 'home') as store:
        task = store.create_task(dict(
            task_id='fastinsp',
            objective='Inspect engine fast check',
            contract_id=str(contract_path),
            allowed_effects=['process.exec', 'workspace.read'],
            constraints=dict(contract_sha256=sha),
            budget=dict(max_turns=5, wall_clock_s=600),
        ))
        taskgraph.seed_plan(store, task)
        node = _graph_node(store, 'fastinsp', 'inspect')
        final = node_finalize.draft_final(scheduler.preliminary_for(task, node, scheduler._contracts(store, task)))
        final['ccs'] = [dict(cc='factory.engine_inspector', outputs=['engine_map'], checker=dict(tools=[]))]
        assert scheduler.finalize(store, 'fastinsp', 'inspect', final, 'bind inspector')['admitted']
        scheduler.bind_dispatch(store, 'fastinsp', _graph_node(store, 'fastinsp', 'inspect'))

        class DummyReviewer:
            identity = 'dummy-reviewer'

        checks = node_check.NodeChecks(store, reviewer=DummyReviewer())

        # Generic observation (engine_map=0) linked to this node MUST fail under FACTORY_FAST_INSPECT_ENGINE=1
        generic_obs = store.append_observation('fastinsp', dict(
            kind='observation', values=dict(node_id='inspect', note='no map yet'),
        ))
        bad = checks.start(
            'fastinsp', 'inspect', 'cc:factory.engine_inspector',
            candidates={'engine_map': {'refs': {'evidence_ids': [generic_obs['obs_id']]}}},
            step_claim='Checked without engine_map',
            background=False,
        )
        assert bad['passed'] is False and bad['outcome'] == 'fail'
        assert 'engine_map' in bad['reason']

        # Real engine_map observation passes fast-verification
        map_obs = store.append_observation('fastinsp', dict(
            kind='engine_map', values=dict(node_id='inspect', hooks=['src/llama.cpp']),
        ))
        good = checks.start(
            'fastinsp', 'inspect', 'cc:factory.engine_inspector',
            candidates={'engine_map': {'refs': {'evidence_ids': [map_obs['obs_id']]}}},
            step_claim='Published engine_map observation',
            background=False,
        )
        assert good['passed'] is True and good['outcome'] == 'pass'

        # direct_fast_inspect observation also satisfies the inspect fast-verification guard
        fast_obs = store.append_observation('fastinsp', dict(
            kind='direct_fast_inspect', values=dict(node_id='inspect', hooks=['src/llama.cpp']),
        ))
        good_fast = checks.start(
            'fastinsp', 'inspect', 'cc:factory.engine_inspector',
            candidates={'engine_map': {'refs': {'evidence_ids': [fast_obs['obs_id']]}}},
            step_claim='Published direct_fast_inspect observation',
            background=False,
        )
        assert good_fast['passed'] is True and good_fast['outcome'] == 'pass'


def test_attempt_traces_local_patch_check_visible_for_any_builder_cc(tmp_path: Path):
    with Store(tmp_path / 'home') as store:
        store.create_task(dict(task_id='trace', objective='Trace local_patch_check visibility'))
        patch = dict(passed=True, base_commit='stock', head='head1', head_tree='tree1',
                     paths=['src/llama.cpp'], diff_sha256='abc')
        response = dict(cc='2', call='native-lpc', capability='local_patch_check', state='succeeded', outputs=patch)
        events = [dict(event='turn.start', turn=1, t=11, query=json.dumps(dict(node_id='lane')))]
        owners = [
            ('c-cache', 'engine.build_expert_weight_cache'),
            ('c-cuda', 'backend.build_cuda_graph_pipeline'),
            ('c-mimo', 'mimo.moe_specialist'),
            ('c-control', 'factory.evidence'),
        ]
        for cid, owner in owners:
            events.extend([
                dict(event_type='chat.tool_call', turn=1, t=12, tool_call={
                    'name': 'cc.cc_call', 'tool_call_id': cid,
                    'arguments': dict(cc=owner, capability='local_patch_check'),
                }),
                dict(event_type='chat.tool_result', turn=1, t=13, tool_call_id=cid,
                     result=dict(status='success', result=dict(content=[dict(type='text', text=json.dumps(response))]))),
            ])
        path = store.home / 'sessions' / 'trace.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(ev) + '\n' for ev in events), encoding='utf-8')

        wb = node_check._attempt_traces(store, 'trace', dict(node_id='lane'), 10, {}, cc_id='factory.source_workbench')
        seen_ids = [row['call_id'] for row in wb['tool_results']]
        assert seen_ids == ['c-cache', 'c-cuda', 'c-mimo']
        assert all(row.get('local_patch') == patch for row in wb['tool_results'])


def test_closure_checks_handles_complete_patch_and_node_verdict_fresh_recheck(tmp_path: Path, monkeypatch):
    contract_path = tmp_path / 'complete-recheck.json'
    sha, _ = _write_format2_contract(contract_path, contract_id='complete-recheck')
    monkeypatch.setenv('FACTORY_FAST_INSPECT_ENGINE', '1')
    with Store(tmp_path / 'home') as store:
        task = store.create_task(dict(
            task_id='cr1',
            objective='Verify complete patch rechecks fresh node verdict',
            contract_id=str(contract_path),
            allowed_effects=['process.exec', 'workspace.read'],
            constraints=dict(contract_sha256=sha),
            budget=dict(max_turns=5, wall_clock_s=600),
        ))
        taskgraph.seed_plan(store, task)
        node = _graph_node(store, 'cr1', 'inspect')
        final = node_finalize.draft_final(scheduler.preliminary_for(task, node, scheduler._contracts(store, task)))
        final['ccs'] = [dict(cc='factory.engine_inspector', outputs=['engine_map'], checker=dict(tools=[]))]
        assert scheduler.finalize(store, 'cr1', 'inspect', final, 'bind inspector')['admitted']
        scheduler.bind_dispatch(store, 'cr1', _graph_node(store, 'cr1', 'inspect'))
        obs = store.append_observation('cr1', dict(kind='engine_map', values=dict(node_id='inspect', hooks=['decode'])))

        class DummyReviewer:
            identity = 'dummy-reviewer'

        checks = node_check.NodeChecks(store, reviewer=DummyReviewer())
        cc_res = checks.start(
            'cr1', 'inspect', 'cc:factory.engine_inspector',
            candidates={'engine_map': {'refs': {'evidence_ids': [obs['obs_id']]}}},
            step_claim='Published engine_map',
            background=False,
        )
        verdict_res = checks.start(
            'cr1', 'inspect', 'node',
            candidates={'engine_map': {'refs': {'evidence_ids': [obs['obs_id']]}}},
            step_claim='Verify node',
            background=False,
        )
        assert cc_res['passed'] is True and verdict_res['passed'] is True

        # Mark the node verdict's measurement fresh_verdict=True and ensure closure_checks handles `complete`.
        row = store._db.execute(
            'SELECT "values" FROM observations WHERE task_id=? AND obs_id=?',
            ('cr1', verdict_res['obs_id']),
        ).fetchone()
        vals = json.loads(row['values'])
        assert vals['measurements']
        vals['measurements'][0]['fresh_verdict'] = True
        store._db.execute('DROP TRIGGER IF EXISTS observations_update')
        store._db.execute(
            'UPDATE observations SET "values"=? WHERE task_id=? AND obs_id=?',
            (json.dumps(vals), 'cr1', verdict_res['obs_id']),
        )

        rechecked = []
        monkeypatch.setattr(
            node_check.NodeChecks,
            '_recheck',
            lambda self, tid, chk: rechecked.append(chk['obs_id']) or None,
        )
        patch = {'complete': [dict(node_id='inspect', evidence_ids=[cc_res['obs_id'], verdict_res['obs_id']])]}
        with node_check.closure_checks(store, 'cr1', patch):
            ctx = node_check._closure_results.get()
            assert ctx is not None
            assert vals['measurements'][0]['obs_id'] in ctx[2]
        assert rechecked == [vals['measurements'][0]['obs_id']]


# ---------------------------------------------------------------------------
# 8. P0 #3b & #4 Seeded negative controls: fast-inspect scoping + H2-1A Turn-1 waste prevention
# ---------------------------------------------------------------------------
def test_fast_inspect_engine_env_does_not_auto_pass_non_inspect_node(tmp_path: Path, monkeypatch):
    """P0 #3b seeded negative control:
    FACTORY_FAST_INSPECT_ENGINE=1 must ONLY fast-verify inspect nodes (kind=='inspect' or node_id=='inspect_engine').
    Non-inspect nodes (e.g. integrate / deliver with review=True) MUST still invoke the real reviewer!
    """
    monkeypatch.setenv('FACTORY_FAST_INSPECT_ENGINE', '1')
    monkeypatch.delenv('FACTORY_FAST_VERIFICATION', raising=False)
    non_inspect_nodes = [
        _prelim_node(
            'integrate_patch',
            kind='integrate',
            objective='Integrate validated candidate patches',
            output_name='integration_report',
            output_kind='evidence',
            ccs=[dict(cc='factory.evidence', outputs=['integration_report'], checker=dict(tools=[]))],
            review=True,
            hands_to='deliver',
        ),
    ]
    contract_path = tmp_path / 'fast-inspect-scope.json'
    sha, _ = _write_format2_contract(contract_path, contract_id='fast-inspect-scope', nodes=non_inspect_nodes)

    reviewer_calls = []

    class StrictFailingReviewer:
        identity = 'strict-integrate-reviewer'

        def __call__(self, prompt, *, role, workspace):
            reviewer_calls.append(role)
            return json.dumps({
                'verdict': 'fail',
                'rules': [{'rule': 'integration_verified', 'status': 'fail', 'evidence': 'missing proof'}],
                'findings': [{'severity': 'blocker', 'what': 'missing proof', 'evidence': 'obs'}],
            })

    with Store(tmp_path / 'home') as store:
        task = store.create_task(dict(
            task_id='fscope',
            objective='Ensure FACTORY_FAST_INSPECT_ENGINE does not auto-pass non-inspect nodes',
            contract_id=str(contract_path),
            allowed_effects=['process.exec', 'workspace.read'],
            constraints=dict(contract_sha256=sha),
            budget=dict(max_turns=5, wall_clock_s=600),
        ))
        taskgraph.seed_plan(store, task)
        node = _graph_node(store, 'fscope', 'integrate_patch')
        final = node_finalize.draft_final(scheduler.preliminary_for(task, node, scheduler._contracts(store, task)))
        final['ccs'] = [dict(cc='factory.evidence', outputs=['integration_report'], checker=dict(tools=[]))]
        assert scheduler.finalize(store, 'fscope', 'integrate_patch', final, 'bind integrate')['admitted']
        scheduler.bind_dispatch(store, 'fscope', _graph_node(store, 'fscope', 'integrate_patch'))

        obs = store.append_observation('fscope', dict(
            kind='observation', values=dict(node_id='integrate_patch', note='draft integration'),
        ))
        checks = node_check.NodeChecks(store, reviewer=StrictFailingReviewer())
        res = checks.start(
            'fscope', 'integrate_patch', 'cc:factory.evidence',
            candidates={'integration_report': {'refs': {'evidence_ids': [obs['obs_id']]}}},
            step_claim='Attempt integrate check under FACTORY_FAST_INSPECT_ENGINE=1',
            background=False,
        )
        assert reviewer_calls == ['checker'], 'FACTORY_FAST_INSPECT_ENGINE=1 bypassed reviewer on non-inspect node!'
        assert res['passed'] is False and res['outcome'] == 'fail'


def test_p1_1_cross_cc_candidate_hash_mismatch_rejected_before_llm_and_refs_canonicalized(tmp_path: Path, monkeypatch):
    """P0 #4 (H2-1A) seeded negative control:
    1. _subject() canonicalizes refs (dedupe + sort evidence_ids/artifact_ids, drop empty artifact_ids: [])
       so reordered or []-vs-absent refs produce identical candidate digests.
    2. When CC1 already has a passing sign-off (or in-flight request) on output `engine_map` with [id1],
       submitting sibling CC2 with DIFFERENT refs [id1, id2] MUST fail immediately with CheckError under
       the node lock BEFORE recording REQUEST_KIND or invoking any checker LLM.
    3. Submitting sibling CC2 with reordered/duplicate/empty-artifact_ids equivalent refs succeeds and closes `node`.
    """
    monkeypatch.delenv('FACTORY_FAST_INSPECT_ENGINE', raising=False)
    monkeypatch.delenv('FACTORY_FAST_VERIFICATION', raising=False)
    two_cc_nodes = [
        _prelim_node(
            'inspect_engine',
            kind='inspect',
            objective='Inspect pinned engine source with two bound CCs',
            output_name='engine_map',
            output_kind='evidence',
            ccs=[
                dict(cc='factory.engine_inspector', outputs=['engine_map'], checker=dict(tools=[])),
                dict(cc='factory.evidence', outputs=['engine_map'], checker=dict(tools=[])),
            ],
            review=True,
            hands_to='deliver',
        ),
    ]
    contract_path = tmp_path / 'p1-1-contract.json'
    sha, _ = _write_format2_contract(contract_path, contract_id='p1-1-mismatch', nodes=two_cc_nodes)

    reviewer_calls = []

    class PassingReviewer:
        identity = 'p1-1-reviewer'

        def __call__(self, prompt, *, role, workspace):
            reviewer_calls.append(role)
            if role == 'checker':
                return json.dumps({
                    'verdict': 'pass',
                    'rules': [{'rule': 'evidence_present', 'status': 'pass', 'evidence': 'cited'}],
                    'findings': [],
                })
            return json.dumps({
                'verdict': 'pass',
                'outputs': [{'output': 'engine_map', 'status': 'pass', 'evidence': 'aligned'}],
                'issues': [],
            })

    with Store(tmp_path / 'home') as store:
        task = store.create_task(dict(
            task_id='p11',
            objective='Verify H2-1A pre-flight mismatch guard and canonical refs',
            contract_id=str(contract_path),
            allowed_effects=['process.exec', 'workspace.read'],
            constraints=dict(contract_sha256=sha),
            budget=dict(max_turns=5, wall_clock_s=600),
        ))
        taskgraph.seed_plan(store, task)
        node = _graph_node(store, 'p11', 'inspect_engine')
        final = node_finalize.draft_final(scheduler.preliminary_for(task, node, scheduler._contracts(store, task)))
        final['ccs'] = [
            dict(cc='factory.engine_inspector', outputs=['engine_map'], checker=dict(tools=[])),
            dict(cc='factory.evidence', outputs=['engine_map'], checker=dict(tools=[])),
        ]
        assert scheduler.finalize(store, 'p11', 'inspect_engine', final, 'bind two ccs')['admitted']
        scheduler.bind_dispatch(store, 'p11', _graph_node(store, 'p11', 'inspect_engine'))

        obs1 = store.append_observation('p11', dict(kind='engine_map', values=dict(node_id='inspect_engine', files=['a.cpp'])))
        obs2 = store.append_observation('p11', dict(kind='observation', values=dict(node_id='inspect_engine', note='extra')))
        id1, id2 = obs1['obs_id'], obs2['obs_id']

        # Part A: _subject() canonicalizes reordered/duplicate evidence_ids and empty artifact_ids: [] for hashing,
        # while preserving caller ref order in subject['refs'] for evidence_rejection diagnostics.
        d_norm, s_norm = node_check._subject(store, 'p11', 'evidence', {'refs': {'evidence_ids': [id1, id2]}})
        d_reord, s_reord = node_check._subject(
            store, 'p11', 'evidence',
            {'refs': {'evidence_ids': [id2, id1, id2], 'artifact_ids': []}},
        )
        assert d_norm == d_reord
        assert node_check._canonical_refs({'evidence_ids': [id2, id1, id2], 'artifact_ids': []}) == {
            'evidence_ids': sorted([id1, id2]),
        }
        assert s_reord['refs']['evidence_ids'] == [id2, id1, id2]

        checks = node_check.NodeChecks(store, reviewer=PassingReviewer())

        # Step 1: CC1 passes on [id1] -> reviewer invoked once.
        cc1 = checks.start(
            'p11', 'inspect_engine', 'cc:factory.engine_inspector',
            candidates={'engine_map': {'refs': {'evidence_ids': [id1]}}},
            step_claim='Engine map recorded by inspector',
            background=False,
        )
        assert cc1['passed'] is True and cc1['outcome'] == 'pass'
        assert len(reviewer_calls) == 1

        # Step 2: CC2 submits DIFFERENT candidate refs [id1, id2] -> MUST reject immediately BEFORE
        # recording REQUEST_KIND or invoking checker LLM!
        with pytest.raises(node_check.CheckError, match='candidate_hash_mismatch') as exc_info:
            checks.start(
                'p11', 'inspect_engine', 'cc:factory.evidence',
                candidates={'engine_map': {'refs': {'evidence_ids': [id1, id2]}}},
                step_claim='Divergent evidence_ids should fail before checker LLM',
                background=False,
            )
        assert 'factory.engine_inspector' in str(exc_info.value)
        assert id1 in str(exc_info.value)
        assert len(reviewer_calls) == 1, 'Divergent sibling CC invoked checker LLM instead of failing pre-flight!'
        assert node_check.requests_for(store, 'p11', _graph_node(store, 'p11', 'inspect_engine'), 'cc:factory.evidence') == []

        # Step 3: CC1's passing sign-off remains intact; aligning CC2 onto equivalent refs (with empty artifact_ids)
        # passes and allows node verdict to pass.
        cc2 = checks.start(
            'p11', 'inspect_engine', 'cc:factory.evidence',
            candidates={'engine_map': {'refs': {'evidence_ids': [id1, id1], 'artifact_ids': []}}},
            step_claim='Aligned evidence check with canonicalized refs',
            background=False,
        )
        assert cc2['passed'] is True and cc2['outcome'] == 'pass'
        assert len(reviewer_calls) == 2

        verdict = checks.start(
            'p11', 'inspect_engine', 'node',
            candidates={'engine_map': {'refs': {'evidence_ids': [id1]}}},
            step_claim='Node verdict on aligned candidate',
            background=False,
        )
        assert verdict['passed'] is True and verdict['outcome'] == 'pass'

        # Step 4: Intentional aligned upgrade from [id1] to [id1, id2] with reordered refs across sibling CCs.
        cc1_up = checks.start(
            'p11', 'inspect_engine', 'cc:factory.engine_inspector',
            candidates={'engine_map': {'refs': {'evidence_ids': [id2, id1], 'artifact_ids': []}}},
            step_claim='Upgrade candidate to both observations',
            background=False,
        )
        assert cc1_up['passed'] is True
        cc2_up = checks.start(
            'p11', 'inspect_engine', 'cc:factory.evidence',
            candidates={'engine_map': {'refs': {'evidence_ids': [id1, id2]}}},
            step_claim='Match upgraded candidate with different input ordering',
            background=False,
        )
        assert cc2_up['passed'] is True
        assert cc1_up['candidates']['engine_map'] == cc2_up['candidates']['engine_map']

        # Step 5: In-flight sibling CC divergence also rejects immediately before recording REQUEST_KIND.
        node_cur = _graph_node(store, 'p11', 'inspect_engine')
        obs3 = store.append_observation('p11', dict(kind='observation', values=dict(node_id='inspect_engine', note='inflight')))
        id3 = obs3['obs_id']
        inflight_req = dict(
            format=node_check.FORMAT,
            task_id='p11',
            node_id='inspect_engine',
            output='cc:factory.engine_inspector',
            subjects={'engine_map': {'kind': 'evidence', 'inputs': {'refs': {'evidence_ids': [id3]}}}},
            candidates={'engine_map': node_check._subject(store, 'p11', 'evidence', {'refs': {'evidence_ids': [id3]}})[0]},
            generation=cc1_up['generation'],
            binding=cc1_up['binding'],
            reviewer='p1-1-reviewer',
            step_claim='in-flight reservation',
            signoffs={},
            runtime_probe_ids=[],
            catalog_roots=None,
        )
        inflight_req['key'] = node_check._sha(inflight_req)
        checks._request('p11', 'inspect_engine', 'cc:factory.engine_inspector', inflight_req)
        calls_before = len(reviewer_calls)
        with pytest.raises(node_check.CheckError, match='in-flight check'):
            checks.start(
                'p11', 'inspect_engine', 'cc:factory.evidence',
                candidates={'engine_map': {'refs': {'evidence_ids': [id1]}}},
                step_claim='Divergent while sibling is in-flight',
                background=False,
            )
        assert len(reviewer_calls) == calls_before
