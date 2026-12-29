"""Acceptance & regression tests for Issue #578:
Planner: emit revisable candidate work orders, preserve Lab-first execution, and isolate combinatorial failures.
"""
from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from jiuwenswarm.factory import (
    ai_planner,
    lab_build,
    lab_manager,
    node_contract,
    plan_catalog,
    plan_checks,
    plan_compile,
    plan_ir,
    plan_select,
    planner,
    requirements as req,
    scheduler,
    scheduler_direct,
)
from jiuwenswarm.factory.lab_submission import SubmissionError
from jiuwenswarm.factory.store import Store


def _init_repo_with_two_candidates(root: Path) -> tuple[str, Path, str, Path, str]:
    """Create a base repo plus one healthy worktree and one stock-identical worktree."""
    base_repo = root / 'base_repo'
    base_repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'init', '-q'], cwd=base_repo, check=True)
    subprocess.run(['git', 'config', 'user.email', 'test@example.invalid'], cwd=base_repo, check=True)
    subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=base_repo, check=True)
    (base_repo / 'kernel.cu').write_text('int f() { return 1; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'kernel.cu'], cwd=base_repo, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'base'], cwd=base_repo, check=True)
    base_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=base_repo, text=True).strip()
    base_tree = subprocess.check_output(['git', 'rev-parse', 'HEAD^{tree}'], cwd=base_repo, text=True).strip()

    good_wt = root / 'wt_good'
    subprocess.run(['git', 'worktree', 'add', '-q', '--detach', str(good_wt), base_commit], cwd=base_repo, check=True)
    (good_wt / 'kernel.cu').write_text('int f() { return 42; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'kernel.cu'], cwd=good_wt, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'good_opt'], cwd=good_wt, check=True)
    good_tree = subprocess.check_output(['git', 'rev-parse', 'HEAD^{tree}'], cwd=good_wt, text=True).strip()

    stock_wt = root / 'wt_stock'
    subprocess.run(['git', 'worktree', 'add', '-q', '--detach', str(stock_wt), base_commit], cwd=base_repo, check=True)
    return base_commit, good_wt, good_tree, stock_wt, base_tree


def _granite_lab_first_contract(*, attempt_budget: int = 4, desired_deliveries: int = 1) -> dict:
    """Minimal normalized #577/#578 contract with attempt_budget separated from desired_deliveries."""
    return {
        'schema': 'intent.contract/2',
        'id': 'granite-578-work-orders',
        'subject': {
            'model': {'name': 'IBM Granite-4.0-H-Tiny', 'id': 'model/granite-4.0-h-tiny'},
            'engine': {
                'name': 'llama.cpp',
                'repository': 'https://github.com/ggml-org/llama.cpp',
                'revision': 'cae06799b961661097ed3e254a68d39ad52f9f58',
            },
            'target': {'profile': 'bluezone-sm89'},
        },
        'objective': {
            'kind': 'improve',
            'summary': 'Speed up Granite-4.0-H-Tiny decode throughput on bluezone-sm89 with exact greedy parity.',
            'in_target_terms': {
                'changes': [
                    {'part': 'layer-compute', 'summary': 'Optimize CUDA decode kernel dispatch for Granite.'},
                ]
            },
        },
        'scope': {
            'parts': {
                'changed': ['layer-compute'],
                'stays': [
                    {'part': 'model-loading', 'summary': 'Keep Q4_K_M weights and f16 KV cache unchanged.'},
                ],
            }
        },
        'delivery': {
            'mode': 'source_only',
            'distinct': True,
            'attempt_budget': attempt_budget,
            'desired_deliveries': desired_deliveries,
        },
        'execution_constraints': {
            'dimension_shape': {'C': 2, 'D': 1, 'R': 4},
            'allowed_effects': ['process.exec', 'workspace.read', 'workspace.write'],
            'budget': {'max_steps': 16, 'max_turns': 120},
        },
        'measurement': {
            'arms': [
                {'id': 'stock', 'role': 'baseline'},
                {'id': 'candidate-1', 'role': 'candidate'},
                {'id': 'candidate-2', 'role': 'candidate'},
            ],
            'observed': {
                'M1': {'kind': 'throughput', 'quantity': 'decode tokens/s', 'polarity': 'higher'},
            },
        },
        'obligations': [
            {
                'id': 'O1',
                'form': 'invariant',
                'statement': 'Candidate preserves exact greedy token parity against stock on bluezone-sm89.',
                'judged_by': 'lab',
            },
            {
                'id': 'O18',
                'form': 'report',
                'statement': 'Reviewed opinion about loader rejection.',
                'judged_by': 'review',
                'from': {'origin': 'node_type_rule', 'item': 'MUST-DECLARED'},
            },
            {
                'id': 'O20',
                'form': 'opinion',
                'statement': 'Prove every must-rule of every named node type.',
                'judged_by': 'review',
                'from': {'origin': 'node_type_rule', 'item': 'MUST-DECLARED'},
            },
        ],
    }


def test_578_attempt_budget_separated_from_desired_deliveries_and_rejects_legacy_mix():
    doc = _granite_lab_first_contract(attempt_budget=4, desired_deliveries=1)
    assert req.delivery_problems(doc) == []
    dinfo = req.delivery_info(doc)
    assert dinfo['budget_mode'] == 'attempt_budget'
    assert dinfo['attempt_budget'] == 4
    assert dinfo['desired_deliveries'] == 1
    assert dinfo['min_deliveries'] == 0
    assert dinfo['max_deliveries'] == 4
    assert dinfo['matrix_wave'] is True

    # desired_deliveries defaults to 1 when omitted alongside explicit attempt_budget.
    default_k = copy.deepcopy(doc)
    default_k['delivery'].pop('desired_deliveries')
    assert req.delivery_problems(default_k) == []
    dinfo_k = req.delivery_info(default_k)
    assert dinfo_k['attempt_budget'] == 4
    assert dinfo_k['desired_deliveries'] == 1
    assert dinfo_k['min_deliveries'] == 0

    # desired_deliveries without explicit attempt_budget must be rejected.
    missing_n = copy.deepcopy(doc)
    missing_n['delivery'].pop('attempt_budget')
    probs_missing_n = req.delivery_problems(missing_n)
    assert any('requires attempt_budget' in p['reason'] for p in probs_missing_n)
    with pytest.raises(ValueError, match='requires attempt_budget'):
        req.delivery_info(missing_n)

    # Mixing legacy min_deliveries with attempt_budget must be rejected clearly.
    mixed = copy.deepcopy(doc)
    mixed['delivery']['min_deliveries'] = 4
    probs = req.delivery_problems(mixed)
    assert any('must not mix' in p['reason'] for p in probs)

    # desired_deliveries > attempt_budget must be rejected.
    bad = copy.deepcopy(doc)
    bad['delivery']['desired_deliveries'] = 5
    probs_bad = req.delivery_problems(bad)
    assert any('cannot exceed attempt_budget' in p['reason'] for p in probs_bad)

    # Even though internal min_deliveries == 0, a valid plan still requires >=1 deliver sink.
    cat = plan_catalog.load()
    sel = plan_select.context(doc, catalog=cat)
    no_deliver_ir = {
        'format': 'factory.plan-ir/1',
        'steps': [
            {
                'id': 'integrate_only',
                'kind': 'integrate',
                'parts': ['layer-compute'],
                'objective': 'Implement optimization without a delivery sink.',
                'depends_on': [],
            }
        ],
    }
    ir_probs = plan_ir.problems(no_deliver_ir, sel, catalog=cat)
    assert any('at least one deliver step' in p for p in ir_probs)


def test_578_acceptance_5_no_mandatory_inspect_no_cc_prose_and_no_prelab_review():
    """Acceptance #5 + required behaviors:
    - No mandatory inspect/inventory/opinion/pre-Lab review nodes (integrate starts directly from task:source).
    - Generic CC prose is NOT promoted into mandatory node acceptance criteria.
    - Generated pre-Lab opinion/MUST-DECLARED obligations (O18/O20) do NOT block candidate nodes.
    - No agent review (verifier.review=False) is required before Lab submission.
    - Independent alternatives vs composed changes + revisable work order + stock separation annotated.
    """
    doc = _granite_lab_first_contract(attempt_budget=4, desired_deliveries=1)
    cat = plan_catalog.load()
    sel = plan_select.context(doc, catalog=cat)

    # Direct candidate work orders with NO inspect_engine node at all (inspection inside implementation).
    ir = {
        'format': 'factory.plan-ir/1',
        'steps': [
            {
                'id': 'integrate_alt_a',
                'kind': 'integrate',
                'relation': 'independent_alternative',
                'branch': 'alt_a',
                'parts': ['layer-compute'],
                'objective': 'Implement guarded CUDA decode kernel variant A directly from pinned stock.',
                'depends_on': [],
            },
            {
                'id': 'deliver_alt_a',
                'kind': 'deliver',
                'relation': 'independent_alternative',
                'branch': 'alt_a',
                'arm': 'candidate-1',
                'objective': 'Deliver variant A source bundle directly to Lab Manager.',
                'depends_on': ['integrate_alt_a'],
            },
            {
                'id': 'integrate_alt_b',
                'kind': 'integrate',
                'relation': 'independent_alternative',
                'optional': True,
                'branch': 'alt_b',
                'parts': ['layer-compute'],
                'objective': 'Implement optional alternative CUDA decode variant B.',
                'depends_on': [],
            },
            {
                'id': 'deliver_alt_b',
                'kind': 'deliver',
                'relation': 'independent_alternative',
                'optional': True,
                'branch': 'alt_b',
                'arm': 'candidate-2',
                'objective': 'Deliver variant B source bundle directly to Lab Manager.',
                'depends_on': ['integrate_alt_b'],
            },
        ],
    }

    compiled_doc, plan, _ = plan_compile.compile_plan(ir, sel, doc, catalog=cat)
    assert node_contract.problems(compiled_doc) == []
    errs, _ = plan_checks.run(compiled_doc, plan, doc, cat)
    assert errs == []

    nodes = {n['node_id']: n for n in compiled_doc['nodes']}
    assert 'inspect_engine' not in nodes

    for nid in ('integrate_alt_a', 'integrate_alt_b'):
        n = nodes[nid]
        # Starts directly from task:source when inspect node is omitted.
        assert any(i['from'] == 'task:source' for i in n['inputs'])
        # Acceptance #5: NO agent review required before Lab submission.
        assert n['verifier']['review'] is False
        assert 'semantic_assessment' not in n['evidence_obligations']
        # Pre-Lab opinion / MUST-DECLARED obligations O18/O20 excluded.
        assert 'O18' not in n.get('requirement_ids', [])
        assert 'O20' not in n.get('requirement_ids', [])
        crit_blob = ' '.join(n['outputs'][0]['criteria'])
        assert 'O18' not in crit_blob and 'O20' not in crit_blob
        # Generic CC correctness_obligations prose NOT promoted into node criteria.
        for bound_cc in n['ccs']:
            cc_entry = (cat['capsules'].get(bound_cc['cc']) or {}).get('component') or {}
            for prose in (cc_entry.get('correctness_obligations') or []):
                assert prose[:40] not in crit_blob
        facts = n['briefing']['facts']
        assert 'work_order=revisable' in facts
        assert 'relation=independent_alternative' in facts

    assert 'optional_work=true' in nodes['integrate_alt_b']['briefing']['facts']
    for did in ('deliver_alt_a', 'deliver_alt_b'):
        dn = nodes[did]
        assert dn['verifier']['review'] is False
        assert dn['hands_to'] == 'lab_manager'
        facts = dn['briefing']['facts']
        assert 'stock_control=separate' in facts
        assert 'attempt_budget=4' in facts
        assert 'desired_deliveries=1' in facts
        crit_blob = ' '.join(dn['outputs'][0]['criteria'])
        assert 'O18' not in crit_blob and 'O20' not in crit_blob


def test_578_acceptance_1_2_3_4_direct_delivery_isolation_build_reuse_and_stock_separation(tmp_path: Path, monkeypatch):
    """Acceptance #1, #2, #3, #4:
    1. One bad combination and one good combination still deliver the good engine.
    2. All combinations failing completes the search honestly (`no_qualified_candidate`) without fabricating a winner.
    3. Two isolated runtime deliveries share the same source artifact.
    4. A single candidate remains distinct from its stock control (stock-identical combo without flags rejected).
    """
    base_commit, good_wt, good_tree, stock_wt, base_tree = _init_repo_with_two_candidates(tmp_path)
    home = tmp_path / 'home'
    store = Store(home)
    try:
        contract = {
            'schema': 'factory.contract/2',
            'contract_id': 'c-578',
            'subject': {'engine': {'name': 'llama.cpp'}},
            'target': {'profile': 'bluezone-sm89'},
            'arms': [
                {'id': 'stock', 'role': 'baseline'},
                {'id': 'candidate-1', 'role': 'candidate'},
                {'id': 'candidate-2', 'role': 'candidate'},
            ],
            'measurement': {'metrics': {'decode': {'unit': 'tokens/s'}}},
            'workload': {'requests': [{'id': 'prompt'}]},
            'correctness': {
                'checks': [
                    {'id': 'parity', 'does': 'Check candidate parity.',
                     'applies_to': ['stock', 'candidate-1', 'candidate-2']},
                ]
            },
        }
        baseline_subject = {
            'kind': 'stock',
            'identity': {'base_commit': base_commit, 'head_tree': base_tree, 'artifact_id': 'stock-base-art'},
        }
        store.create_task({
            'task_id': 't-578',
            'objective': 'Issue 578 direct delivery isolation & build reuse test.',
            'contract_id': 'c-578',
            'constraints': {'lab_delivery': 'custody'},
            'allowed_effects': ['workspace.read', 'workspace.write'],
            'target': 'bluezone-sm89',
            'budget': {'max_steps': 16},
            'source': {'subpath': 'llama.cpp.git', 'pre_integration_commit': base_commit, 'baseline_subject': baseline_subject},
        })
        store.put_artifact('t-578', 'contract:c-578', json.dumps(contract).encode('utf-8'), 'application/json', None)
        node = {
            'node_id': 'deliver_wave',
            'kind': 'deliver',
            'state': 'ready',
            'final_contract': 'final-wave',
            'check': {'outputs': [{'name': 'lab_request', 'kind': 'lab_request'}]},
            'objective': 'Deliver healthy combinations to Lab',
        }
        from jiuwenswarm.factory import scheduler as _sched
        monkeypatch.setattr(_sched, 'bind_dispatch', lambda *_: {'node_id': 'deliver_wave', 'digest': 'd' * 64, 'final_digest': 'f' * 64})
        lm = lab_manager.LabManager(store)
        monkeypatch.setattr(lm, '_contract', lambda task, cid: (contract, '0' * 64))
        monkeypatch.setattr(lm, '_delivery_dispatch', lambda tid, nid, ret, actor_node=None: {
            'node_id': nid, 'dispatch': 'd' * 64, 'final_digest': 'f' * 64,
        })

        # Acceptance #1 + #3: 1 failed combo + 2 healthy runtime combos sharing 1 single source build.
        manifest_mixed = {
            'sources': {
                'src-good': {'ok': True, 'worktree_dir': str(good_wt), 'base_commit': base_commit, 'tree': good_tree},
                'src-bad': {'ok': False, 'worktree_dir': '', 'base_commit': base_commit, 'tree': ''},
            },
            'deliveries': [
                {'combo_id': 'c-bad', 'source_key': 'src-bad', 'composition_error': {'stage': 'merge', 'reason': 'conflict'}},
                {'combo_id': 'c-good-rt1', 'source_key': 'src-good', 'env_flags': {'GGML_CUDA_GRAPH_OPT': '1'}, 'launch_flags': {'-fa': 'on'}},
                {'combo_id': 'c-good-rt2', 'source_key': 'src-good', 'env_flags': {'GGML_CUDA_GRAPH_OPT': '1'}, 'launch_flags': {'-fa': 'on', '-ub': '512'}},
            ],
        }
        # The planner can group the source once, but a native Lab request cannot
        # execute stock and two candidates together. Reject it before publication.
        with patch.object(lm, 'source_bundle', wraps=lm.source_bundle) as bundle:
            with pytest.raises(SubmissionError) as rejected:
                scheduler_direct._deliver_cdr_manifest(
                    store, 't-578', node, manifest_mixed,
                    lm=lm, loaded_contract=contract, cand_arms=['candidate-1', 'candidate-2'],
                    required_baselines={'stock'}, baseline_subject=baseline_subject,
                    shared_stock=False, recipe='source-only',
                )
            assert rejected.value.code == 'invalid_arm_count'
            bundle.assert_called_once()
        assert not lm.mailbox.requests()

        # Exercise the two supported single-candidate deliveries explicitly.
        # Automatic fan-out of a multi-row manifest belongs to #582.
        bad, first, second = manifest_mixed['deliveries']
        packages, launch_args = [], []
        for arm, rows in [('candidate-1', [bad, first]), ('candidate-2', [second])]:
            res = scheduler_direct._deliver_cdr_manifest(
                store, 't-578', node, dict(manifest_mixed, deliveries=rows),
                lm=lm, loaded_contract=contract, cand_arms=[arm],
                required_baselines={'stock'}, baseline_subject=baseline_subject,
                shared_stock=True, recipe='source-only',
            )
            assert res['delivery_count'] == res['unique_bundles'] == 1
            assert res['failed_combinations'] == len(rows) - 1
            assert res['search_outcome']['outcome'] == 'completed'
            assert res['search_outcome']['qualified_winners'] == 1
            pkg = lm.mailbox.package(res['request_id'])
            assert pkg['package_id'] == res['package_id']
            assert set(pkg['lab_task']['arms']) == {arm}
            candidate = pkg['lab_task']['arms'][arm]
            assert set(pkg['subjects']) == {candidate['subject']}
            subject = pkg['subjects'][candidate['subject']]
            assert subject['identity']['head_tree'] == good_tree
            assert good_tree != base_tree
            launch_args.append(candidate['args'])
            packages.append(pkg)
        assert len(lm.mailbox.requests()) == 2
        assert packages[0]['package_id'] != packages[1]['package_id']
        assert packages[0]['subjects'] == packages[1]['subjects']
        assert launch_args[0] != launch_args[1]

        # Acceptance #4: Stock-identical candidate with no runtime/env flags MUST NOT be delivered as a candidate.
        manifest_stock_only = {
            'sources': {
                'src-stock': {'ok': True, 'worktree_dir': str(stock_wt), 'base_commit': base_commit, 'tree': base_tree},
            },
            'deliveries': [
                {'combo_id': 'c-same-as-stock', 'source_key': 'src-stock', 'env_flags': {}, 'launch_flags': {}},
            ],
        }
        res_stock = scheduler_direct._deliver_cdr_manifest(
            store, 't-578', node, manifest_stock_only,
            lm=lm, loaded_contract=contract, cand_arms=['candidate-1'],
            required_baselines={'stock'}, baseline_subject=baseline_subject,
            shared_stock=False, recipe='source-only',
        )
        assert res_stock is None

        # Acceptance #2: All combinations failing returns None (no fabricated delivery) and records honest search outcome.
        manifest_all_bad = {
            'sources': {'src-bad': {'ok': False, 'worktree_dir': '', 'base_commit': base_commit, 'tree': ''}},
            'deliveries': [{'combo_id': 'c-bad-1', 'source_key': 'src-bad', 'composition_error': {'stage': 'merge'}}],
        }
        assert scheduler_direct._deliver_cdr_manifest(
            store, 't-578', node, manifest_all_bad,
            lm=lm, loaded_contract=contract, cand_arms=['candidate-1'],
            required_baselines={'stock'}, baseline_subject=baseline_subject,
            shared_stock=False, recipe='source-only',
        ) is None
        recorded_outcomes = [
            rec for _, rec, _ in _sched._host_records(store, 't-578', 'cdr_search_outcome')
        ]
        assert recorded_outcomes
        assert recorded_outcomes[-1]['outcome'] == 'no_qualified_candidate'
        assert recorded_outcomes[-1]['completed'] is True
        assert recorded_outcomes[-1]['usable_engines_valid'] is False

        zero = scheduler_direct.classify_search_outcome(
            qualified_winners=0, desired_deliveries=2, attempt_budget=4, attempts_used=4,
        )
        assert zero['outcome'] == 'no_qualified_candidate' and zero['completed'] is True and zero['usable_engines_valid'] is False

        partial = scheduler_direct.classify_search_outcome(
            qualified_winners=1, desired_deliveries=2, attempt_budget=4, attempts_used=4,
        )
        assert partial['outcome'] == 'partial_winners' and partial['shortfall'] == 1 and partial['usable_engines_valid'] is True

        pending = scheduler_direct.classify_search_outcome(
            qualified_winners=0, desired_deliveries=1, attempt_budget=4, attempts_used=2, unresolved_running=2,
        )
        assert pending['outcome'] == 'pending' and pending['completed'] is False

        infra = scheduler_direct.classify_search_outcome(
            qualified_winners=0, desired_deliveries=1, attempt_budget=4, attempts_used=0,
            infrastructure_error='lab mailbox unreachable',
        )
        assert infra['outcome'] == 'infrastructure_failure' and infra['completed'] is False
    finally:
        store.close()


def test_578_acceptance_6_contract_gate_optional_work_orders(tmp_path: Path):
    """Acceptance #6 + #593: planner.contract_gate is the single authoritative runtime boundary.
    - Dropping an optional non-deliver node (e.g. optional inspect, or optional integrate_b when
      deliver_b is explicitly rewired to an active diff producer) succeeds.
    - Dropping an optional producer while leaving a downstream consumer dangling or without an
      artifact producer is rejected.
    - Dropping any non-optional node or any deliver sink is strictly rejected.
    """
    doc = _granite_lab_first_contract(attempt_budget=4, desired_deliveries=1)
    cat = plan_catalog.load()
    sel = plan_select.context(doc, catalog=cat)
    ir = {
        'format': 'factory.plan-ir/1',
        'steps': [
            {
                'id': 'inspect_opt',
                'kind': 'inspect',
                'optional': True,
                'parts': ['layer-compute'],
                'objective': 'Optional inspection of target files.',
                'depends_on': [],
            },
            {
                'id': 'integrate_a',
                'kind': 'integrate',
                'relation': 'independent_alternative',
                'branch': 'alt_a',
                'parts': ['layer-compute'],
                'objective': 'Implement CUDA decode optimization A.',
                'depends_on': ['inspect_opt'],
            },
            {
                'id': 'deliver_a',
                'kind': 'deliver',
                'relation': 'independent_alternative',
                'branch': 'alt_a',
                'arm': 'candidate-1',
                'objective': 'Deliver variant A.',
                'depends_on': ['integrate_a'],
            },
            {
                'id': 'integrate_b',
                'kind': 'integrate',
                'relation': 'independent_alternative',
                'optional': True,
                'branch': 'alt_b',
                'parts': ['layer-compute'],
                'objective': 'Implement optional alternative B.',
                'depends_on': [],
            },
            {
                'id': 'deliver_b',
                'kind': 'deliver',
                'relation': 'independent_alternative',
                'optional': True,
                'branch': 'alt_b',
                'arm': 'candidate-2',
                'objective': 'Deliver variant B.',
                'depends_on': ['integrate_b'],
            },
        ],
    }
    compiled_doc, _, _ = plan_compile.compile_plan(ir, sel, doc, catalog=cat)
    contract_file = tmp_path / 'contract-593.json'
    contract_file.write_text(json.dumps({
        'contract_id': 'c-593',
        'version': 1,
        'tolerance': 'byte-identical stdout',
        'extensions': {node_contract.EXTENSION: compiled_doc},
    }), encoding='utf-8')

    store = Store(tmp_path / 'home')
    try:
        task = {
            'task_id': 't-593-gate',
            'objective': 'contract_gate optional work order test',
            'contract_id': str(contract_file),
            'constraints': {'local_commits': True},
            'allowed_effects': ['workspace.read', 'workspace.write'],
            'target': 'bluezone-sm89',
            'budget': {'max_steps': 16},
        }
        store.create_task(task)

        def _graph_state():
            return {
                c['node_id']: {
                    'node_id': c['node_id'],
                    'node_contract': c['node_id'],
                    'kind': c['kind'],
                    'state': 'ready',
                    'check': node_contract.check_spec(c),
                    'depends_on': list(c.get('predecessors') or ()),
                }
                for c in compiled_doc['nodes']
            }

        # Baseline full graph passes contract_gate.
        planner.contract_gate(store, 't-593-gate', _graph_state(), task=task)

        # 1. Dropping optional inspect_opt and removing it from downstream depends_on PASSES.
        after_drop_inspect = _graph_state()
        after_drop_inspect['inspect_opt']['state'] = 'cancelled'
        for n in after_drop_inspect.values():
            n['depends_on'] = [d for d in n['depends_on'] if d != 'inspect_opt']
        planner.contract_gate(store, 't-593-gate', after_drop_inspect, task=task)

        # 2. Dropping optional integrate_b while leaving deliver_b pointing at cancelled integrate_b FAILS.
        after_dangling = _graph_state()
        after_dangling['integrate_b']['state'] = 'cancelled'
        with pytest.raises(ValueError, match='still depends on dropped optional contract integrate_b'):
            planner.contract_gate(store, 't-593-gate', after_dangling, task=task)

        # 3. Dropping optional integrate_b and clearing deliver_b.depends_on (no artifact producer) FAILS.
        after_orphaned_deliver = _graph_state()
        after_orphaned_deliver['integrate_b']['state'] = 'cancelled'
        after_orphaned_deliver['deliver_b']['depends_on'] = []
        with pytest.raises(ValueError, match='without an upstream artifact producer'):
            planner.contract_gate(store, 't-593-gate', after_orphaned_deliver, task=task)

        # 4. Dropping optional integrate_b AND explicitly rewiring deliver_b to active integrate_a PASSES.
        after_rewired = _graph_state()
        after_rewired['integrate_b']['state'] = 'cancelled'
        after_rewired['deliver_b']['depends_on'] = ['integrate_a']
        planner.contract_gate(store, 't-593-gate', after_rewired, task=task)

        # 5. Dropping non-optional integrate_a FAILS.
        after_drop_required = _graph_state()
        after_drop_required['integrate_a']['state'] = 'cancelled'
        with pytest.raises(ValueError, match='Uncovered: integrate_a'):
            planner.contract_gate(store, 't-593-gate', after_drop_required, task=task)

        # 6. Dropping any deliver sink (even one marked optional_work=true) FAILS.
        after_drop_deliver = _graph_state()
        after_drop_deliver['deliver_b']['state'] = 'cancelled'
        with pytest.raises(ValueError, match='Uncovered: deliver_b'):
            planner.contract_gate(store, 't-593-gate', after_drop_deliver, task=task)
    finally:
        store.close()


def test_593_system_prompt_has_no_inspect_engine_code_change_templates():
    """#593 negative control: ai_planner.SYSTEM_PROMPT must not teach inspect_engine -> integrate/merge
    templates for code-changing plans (inspect_engine is only allowed for no_code_change plans).
    """
    prompt = ai_planner.SYSTEM_PROMPT
    assert 'inspect_engine -> integrate' not in prompt
    assert 'inspect_engine -> {integrate' not in prompt
    assert 'inspect_engine` ->' not in prompt
    assert 'branch orthogonally off inspect_engine' not in prompt
    assert not hasattr(ai_planner, 'revise_work_order_plan')


def test_593_attempt_budget_propagates_from_task_bundle_to_scheduler_and_direct_cdr(tmp_path: Path):
    """#593 negative control: real ai_planner._task_bundle() output with attempt_budget=8,
    desired_deliveries=2, mode='source_only', dimension_shape='auto' must propagate 8 (never
    defaulting to 16 or None) into _infer_auto_deliveries, matrix_wave_options, plan_matrix_batch,
    and try_direct_combine_cdr.
    """
    from jiuwenswarm.factory.variant_matrix import SlotOption, SlotSpec

    doc = _granite_lab_first_contract(attempt_budget=8, desired_deliveries=2)
    doc['execution_constraints']['dimension_shape'] = 'auto'
    cat = plan_catalog.load()
    sel = plan_select.context(doc, catalog=cat)
    ir = {
        'format': 'factory.plan-ir/1',
        'steps': [
            {
                'id': 'integrate_a',
                'kind': 'integrate',
                'parts': ['layer-compute'],
                'objective': 'Implement CUDA decode optimization.',
                'depends_on': [],
            },
            {
                'id': 'deliver_a',
                'kind': 'deliver',
                'arm': 'candidate-1',
                'objective': 'Deliver candidate to Lab.',
                'depends_on': ['integrate_a'],
            },
        ],
    }
    compiled_doc, plan, _ = plan_compile.compile_plan(ir, sel, doc, catalog=cat)
    cpath = tmp_path / 'contract.json'
    ppath = tmp_path / 'plan.json'
    cpath.write_text(json.dumps(doc), encoding='utf-8')
    ppath.write_text(json.dumps(plan), encoding='utf-8')

    bundle = ai_planner._task_bundle(doc, {'node_contracts': compiled_doc}, cpath, ppath)
    constraints = bundle['constraints']
    assert constraints['delivery']['attempt_budget'] == 8
    assert constraints['delivery']['desired_deliveries'] == 2
    assert 'max_deliveries' not in constraints['delivery']
    assert 'min_deliveries' not in constraints['delivery']

    # 1. _infer_auto_deliveries reads attempt_budget=8 from _task_bundle constraints.
    assert scheduler._infer_auto_deliveries(constraints) == 8
    assert scheduler._infer_auto_deliveries({'delivery': constraints['delivery']}) == 8

    # 2. matrix_wave_options resolves auto dimension_shape to product <= 8 (not 16).
    auto_constraints = dict(constraints, dimension_shape='auto')
    wave_opts = scheduler.matrix_wave_options(auto_constraints)
    shape = wave_opts['dimension_shape']
    assert shape['C'] * shape['D'] * shape['R'] == 8

    # 3. plan_matrix_batch with auto shape and max_combos=None caps selected combos to 8 (not 16).
    slots = [
        SlotSpec(name='C_a', dimension='C', owned_paths=(), options=(SlotOption('stock'), SlotOption('opt_a'))),
        SlotSpec(name='C_b', dimension='C', owned_paths=(), options=(SlotOption('stock'), SlotOption('opt_b'))),
        SlotSpec(name='D_data', dimension='D', owned_paths=(), options=(SlotOption('stock'), SlotOption('q8'))),
        SlotSpec(name='R_rt', dimension='R', owned_paths=(), options=(
            SlotOption('stock'), SlotOption('fa'), SlotOption('cg'), SlotOption('ub512'),
        )),
    ]
    batch = scheduler.plan_matrix_batch(
        slots,
        task={'constraints': auto_constraints},
        target_profile='bluezone-sm89',
    )
    assert len(batch) == 8

    # 4. try_direct_combine_cdr reads attempt_budget=8 (not fallback 16) when deliveries_budget is omitted.
    base_commit, _, _, _, _ = _init_repo_with_two_candidates(tmp_path)
    store = Store(tmp_path / 'home')
    try:
        store.create_task({
            'task_id': 't-593-cdr',
            'objective': 'attempt_budget propagation into try_direct_combine_cdr',
            'constraints': auto_constraints,
            'allowed_effects': ['workspace.read', 'workspace.write'],
            'target': 'bluezone-sm89',
            'budget': {'max_steps': 16},
        })
        cdr_res = scheduler_direct.try_direct_combine_cdr(
            store,
            't-593-cdr',
            {'node_id': 'combine_cdr', 'kind': 'merge', 'state': 'ready', 'depends_on': []},
            wave_dir=tmp_path / 'wave',
            base_repo=tmp_path / 'base_repo',
            base_ref=base_commit,
            sealed_slots=slots,
            target_profile='bluezone-sm89',
        )
        assert cdr_res is not None
        assert cdr_res['selected_count'] == 8
    finally:
        store.close()


def test_593_legacy_dimension_shape_below_min_deliveries_sets_matrix_wave_and_effective_cap():
    """#586 / #593 negative control: legacy dimension_shape='2x1x4' (total=8) with min_deliveries=16
    must still mark matrix_wave=True and expose effective_cap=8 rather than silently omitting it.
    """
    doc = _granite_lab_first_contract()
    doc['delivery'] = {'mode': 'source_only', 'distinct': True, 'min_deliveries': 16, 'max_deliveries': 16}
    doc['execution_constraints']['dimension_shape'] = '2x1x4'
    dinfo = req.delivery_info(doc)
    assert dinfo['matrix_wave'] is True
    assert dinfo['effective_cap'] == 8


def test_579_review_optional_drop_and_rewire_dispatch_binding_e2e(tmp_path: Path, monkeypatch):
    """PR #579 Finding 1 E2E test:
    plan_compile -> seed_plan -> plan_patch (cancel optional inspect_opt + cancel optional
    integrate_b & rewire deliver_b -> integrate_a) -> scheduler.finalize -> final_binding.dispatch_binding
    + scheduler._resolve must succeed cleanly without crashing at dispatch_binding.
    """
    from jiuwenswarm.factory import final_binding, node_check, taskgraph

    home = tmp_path / 'home'
    monkeypatch.setenv('FACTORY_HOME', str(home))
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[2]))
    base_repo = home / 'agent-workspace' / 'llama.cpp.git'
    base_repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'init', '-q'], cwd=base_repo, check=True)
    subprocess.run(['git', 'config', 'user.email', 'test@example.invalid'], cwd=base_repo, check=True)
    subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=base_repo, check=True)
    (base_repo / 'ggml' / 'src' / 'ggml-cuda').mkdir(parents=True, exist_ok=True)
    cu_file = base_repo / 'ggml' / 'src' / 'ggml-cuda' / 'mmq.cu'
    cu_file.write_text('int ggml_cuda_op_mul_mat_vec_q() { return 1; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', '.'], cwd=base_repo, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'base'], cwd=base_repo, check=True)
    base_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=base_repo, text=True).strip()

    doc = _granite_lab_first_contract(attempt_budget=4, desired_deliveries=1)
    doc['subject']['engine']['revision'] = base_commit
    cat = plan_catalog.load()
    sel = plan_select.context(doc, catalog=cat)
    ir = {
        'format': 'factory.plan-ir/1',
        'steps': [
            {
                'id': 'inspect_opt',
                'kind': 'inspect',
                'optional': True,
                'parts': ['layer-compute'],
                'objective': 'Optional inspection of target files.',
                'depends_on': [],
            },
            {
                'id': 'integrate_a',
                'kind': 'integrate',
                'relation': 'independent_alternative',
                'branch': 'alt_a',
                'parts': ['layer-compute'],
                'objective': 'Implement CUDA decode optimization A.',
                'depends_on': ['inspect_opt'],
            },
            {
                'id': 'deliver_a',
                'kind': 'deliver',
                'relation': 'independent_alternative',
                'branch': 'alt_a',
                'arm': 'candidate-1',
                'objective': 'Deliver variant A.',
                'depends_on': ['integrate_a'],
            },
            {
                'id': 'integrate_b',
                'kind': 'integrate',
                'relation': 'independent_alternative',
                'optional': True,
                'branch': 'alt_b',
                'parts': ['layer-compute'],
                'objective': 'Implement optional alternative B.',
                'depends_on': [],
            },
            {
                'id': 'deliver_b',
                'kind': 'deliver',
                'relation': 'independent_alternative',
                'optional': True,
                'branch': 'alt_b',
                'arm': 'candidate-2',
                'objective': 'Deliver variant B.',
                'depends_on': ['integrate_b'],
            },
        ],
    }
    compiled_doc, _, _ = plan_compile.compile_plan(ir, sel, doc, catalog=cat)
    contract_file = tmp_path / 'contract-e2e.json'
    contract_file.write_text(json.dumps({
        'contract_id': 'c-579-e2e',
        'version': 1,
        'tolerance': 'byte-identical stdout',
        'extensions': {node_contract.EXTENSION: compiled_doc},
    }), encoding='utf-8')

    store = Store(home)
    try:
        task = {
            'task_id': 't-579-e2e',
            'objective': 'E2E optional drop and rewire dispatch_binding',
            'contract_id': str(contract_file),
            'constraints': {'local_commits': True},
            'allowed_effects': ['workspace.read', 'workspace.write', 'process.exec'],
            'target': 'bluezone-sm89',
            'budget': {'max_steps': 16},
            'source': {'subpath': 'llama.cpp.git', 'pre_integration_commit': base_commit},
        }
        store.create_task(task)
        seeded = taskgraph.seed_plan(store, task)
        assert seeded is not None
        store.advance_decision('t-579-e2e', 0, {'hypothesis': 'revise_optional_work'})
        store.advance_decision('t-579-e2e', 1, {'hypothesis': 'complete_integrate_a'})

        # Cancel optional inspect_opt and optional integrate_b; rewire deliver_b to integrate_a.
        graph = taskgraph.plan_get(store, 't-579-e2e')
        patch = {
            'cancel': [
                {'node_id': 'inspect_opt', 'reason': 'Drop optional inspect'},
                {'node_id': 'integrate_b', 'reason': 'Drop optional producer integrate_b'},
            ],
            'update': [
                {'node_id': 'integrate_a', 'depends_on': [], 'reason': 'Start directly from task:source'},
                {'node_id': 'deliver_a', 'depends_on': ['integrate_a'], 'reason': 'Remove dropped inspect_opt'},
                {'node_id': 'deliver_b', 'depends_on': ['integrate_a'], 'reason': 'Rewire deliver_b to integrate_a'},
            ],
        }
        patched = taskgraph.plan_patch(store, 't-579-e2e', patch, graph['rev'], 1)
        by_id = {n['node_id']: n for n in patched['nodes']}
        assert by_id['inspect_opt']['state'] == 'cancelled'
        assert by_id['integrate_b']['state'] == 'cancelled'
        assert by_id['deliver_b']['depends_on'] == ['integrate_a']

        # Finalize integrate_a and verify BOTH scheduler._resolve and final_binding.dispatch_binding succeed!
        final_a = scheduler.finalize_brief(store, 't-579-e2e', 'integrate_a')['draft_final']
        fin_a = scheduler.finalize(store, 't-579-e2e', 'integrate_a', final_a, 'Finalize integrate_a after dropping inspect_opt')
        assert fin_a['admitted'], fin_a

        graph_after_a = taskgraph.plan_get(store, 't-579-e2e')
        node_a = next(n for n in graph_after_a['nodes'] if n['node_id'] == 'integrate_a')
        resolved_a = scheduler._resolve(store, store.get_task('t-579-e2e'), final_a, graph_after_a['nodes'], node_a)
        assert resolved_a['engine_map'].get('dropped_optional') is True
        assert 'pending' not in resolved_a['engine_map']

        binding_a = final_binding.dispatch_binding(store, 't-579-e2e', 'integrate_a')
        assert binding_a['inputs']['engine_map']['dropped_optional'] is True

        # Produce real accepted diff check on integrate_a via NodeChecks + judge_candidate and mark done.
        from test_node_kit_fixtures import RoleReviewer, judge_candidate

        cu_file.write_text(
            '#include <cstdlib>\n'
            'int ggml_cuda_op_mul_mat_vec_q() {\n'
            '    if (const char * v = std::getenv("LLAMA_BLUEZONE_CUDA_DECODE")) {\n'
            '        // bluezone_cuda_decode opt-in fast path\n'
            '        if (v[0] == \'1\') return 42;\n'
            '    }\n'
            '    return 1;\n'
            '}\n',
            encoding='utf-8',
        )
        int_a_diff_port = next(o['name'] for o in final_a['outputs'] if o['kind'] == 'diff')
        checks = node_check.NodeChecks(store, reviewer=RoleReviewer())
        ev_ids, _ = judge_candidate(checks, 't-579-e2e', 'integrate_a', {int_a_diff_port: {'checkout': str(base_repo)}})
        taskgraph.plan_patch(
            store, 't-579-e2e',
            {'update': [{'node_id': 'integrate_a', 'state': 'done', 'evidence_ids': ev_ids}]},
            graph_after_a['rev'], 2,
        )

        # Finalize rewired deliver_b and verify BOTH scheduler._resolve and final_binding.dispatch_binding bind integrate_a!
        final_b = scheduler.finalize_brief(store, 't-579-e2e', 'deliver_b')['draft_final']
        if not final_b.get('ccs'):
            final_b['ccs'] = [{'cc': 'factory.lab_manager', 'outputs': [final_b['outputs'][0]['name']], 'checker': {'tools': []}}]
        fin_b = scheduler.finalize(store, 't-579-e2e', 'deliver_b', final_b, 'Finalize rewired deliver_b')
        assert fin_b['admitted'], fin_b

        graph_after_b = taskgraph.plan_get(store, 't-579-e2e')
        node_b = next(n for n in graph_after_b['nodes'] if n['node_id'] == 'deliver_b')
        resolved_b = scheduler._resolve(store, store.get_task('t-579-e2e'), final_b, graph_after_b['nodes'], node_b)
        rewired_input = next(v for k, v in resolved_b.items() if v.get('rewired_from'))
        assert rewired_input['from'] == f'integrate_a.{int_a_diff_port}'
        assert rewired_input['value'] is not None
        assert 'pending' not in rewired_input

        binding_b = final_binding.dispatch_binding(store, 't-579-e2e', 'deliver_b')
        bound_rewired = next(v for v in binding_b['inputs'].values() if v.get('rewired_from'))
        assert bound_rewired['node_id'] == 'integrate_a'
        assert bound_rewired['source'] == f'integrate_a.{int_a_diff_port}'
    finally:
        store.close()


def test_579_review_contract_gate_subset_coverage_and_uncontracted_kind_rejection(tmp_path: Path):
    """PR #579 Finding 2 negative controls:
    - Dropping an optional producer emitting BOTH image+diff while rewiring to a diff-only node
      must be rejected (requires full subset coverage, not set intersection).
    - An uncontracted kind='integrate' node must be rejected as a replacement for an image port.
    """
    wb_cc = [{
        'cc': 'factory.source_workbench',
        'outputs': ['change'],
        'checker': {'tools': [{'tool': 'factory.source_workbench.verify_change', 'outputs': ['change'], 'stage': 'native CC execution'}]},
    }]
    lm_cc = [{
        'cc': 'factory.lab_manager',
        'outputs': ['lab_request'],
        'checker': {'tools': []},
    }]
    compiled_doc = {
        'format': 'factory.node-contracts/2',
        'nodes': [
            {
                'node_id': 'opt_combo',
                'stage': 'final',
                'kind': 'build',
                'objective': 'Optional combined builder emitting diff and image.',
                'predecessors': [],
                'inputs': [{'name': 'source', 'from': 'task:source'}],
                'outputs': [
                    {'name': 'change', 'kind': 'diff', 'criteria': ['Produces a clean diff.']},
                    {'name': 'engine_image', 'kind': 'image', 'criteria': ['Produces a runnable image.']},
                ],
                'verifier': {'review': False},
                'ccs': wb_cc,
                'requirement_ids': ['O1'],
                'evidence_obligations': [],
                'hands_to': 'deliver_main',
                'briefing': {'facts': ['work_order=revisable', 'optional_work=true']},
            },
            {
                'node_id': 'diff_only',
                'stage': 'final',
                'kind': 'integrate',
                'objective': 'Produces diff only.',
                'predecessors': [],
                'inputs': [{'name': 'source', 'from': 'task:source'}],
                'outputs': [
                    {'name': 'change', 'kind': 'diff', 'criteria': ['Produces a clean diff.']},
                ],
                'verifier': {'review': False},
                'ccs': wb_cc,
                'requirement_ids': ['O1'],
                'evidence_obligations': [],
                'hands_to': 'deliver_main',
                'briefing': {'facts': ['work_order=revisable']},
            },
            {
                'node_id': 'deliver_main',
                'stage': 'final',
                'kind': 'deliver',
                'objective': 'Deliver diff and image to Lab.',
                'predecessors': ['opt_combo', 'diff_only'],
                'inputs': [
                    {'name': 'change', 'from': 'opt_combo.change'},
                    {'name': 'engine_image', 'from': 'opt_combo.engine_image'},
                    {'name': 'alt_change', 'from': 'diff_only.change'},
                ],
                'outputs': [
                    {'name': 'lab_request', 'kind': 'lab_request', 'criteria': ['Submits candidate to Lab.']},
                ],
                'verifier': {'review': False},
                'ccs': lm_cc,
                'requirement_ids': ['O1'],
                'evidence_obligations': [],
                'hands_to': 'lab_manager',
                'briefing': {'facts': ['work_order=revisable']},
            },
        ],
    }
    contract_file = tmp_path / 'contract-multi-artifact.json'
    contract_file.write_text(json.dumps({
        'contract_id': 'c-multi',
        'version': 1,
        'tolerance': 'byte-identical stdout',
        'extensions': {node_contract.EXTENSION: compiled_doc},
    }), encoding='utf-8')
    store = Store(tmp_path / 'home')
    try:
        task = {
            'task_id': 't-multi',
            'objective': 'Multi-artifact subset coverage test',
            'contract_id': str(contract_file),
            'constraints': {'local_commits': True},
            'allowed_effects': ['workspace.read', 'workspace.write'],
            'target': 'bluezone-sm89',
            'budget': {'max_steps': 16},
        }
        store.create_task(task)
        by_id = {c['node_id']: c for c in compiled_doc['nodes']}

        def _state():
            return {
                nid: {
                    'node_id': nid,
                    'node_contract': nid,
                    'kind': c['kind'],
                    'state': 'ready',
                    'check': node_contract.check_spec(c),
                    'depends_on': list(c['predecessors']),
                }
                for nid, c in by_id.items()
            }

        # (a) Dropping opt_combo (image+diff) and rewiring ONLY to diff_only MUST fail (missing ['image']).
        partial = _state()
        partial['opt_combo']['state'] = 'cancelled'
        partial['deliver_main']['depends_on'] = ['diff_only']
        with pytest.raises(ValueError, match="\\['image'\\]"):
            planner.contract_gate(store, 't-multi', partial, task=task)

        # (b) Adding an uncontracted kind='integrate' node still cannot satisfy missing 'image' port.
        uncontracted = _state()
        uncontracted['opt_combo']['state'] = 'cancelled'
        uncontracted['helper_int'] = {
            'node_id': 'helper_int',
            'node_contract': None,
            'kind': 'integrate',
            'state': 'ready',
            'check': {'outputs': []},
            'depends_on': [],
        }
        uncontracted['deliver_main']['depends_on'] = ['diff_only', 'helper_int']
        with pytest.raises(ValueError, match="\\['image'\\]"):
            planner.contract_gate(store, 't-multi', uncontracted, task=task)
    finally:
        store.close()


def test_579_review_budget_validation_parity_grounding_and_requested_delivery_count(tmp_path: Path):
    """PR #579 Finding 3 negative controls:
    (a) Top-level attempt_budget=0 alongside delivery={'attempt_budget': 8} resolves 8 in BOTH
        scheduler._infer_auto_deliveries and scheduler_direct.try_direct_combine_cdr.
    (b) Invalid budget keys under objective.delivery return structured grounding_problems() without
        raising an uncaught ValueError.
    (c) plan_compile.requested_delivery_count() respects attempt_budget=8.
    """
    from jiuwenswarm.factory.variant_matrix import SlotOption, SlotSpec

    bad_top_constraints = {
        'attempt_budget': 0,
        'delivery': {'attempt_budget': 8, 'desired_deliveries': 2, 'mode': 'source_only'},
        'dimension_shape': 'auto',
    }
    assert scheduler._infer_auto_deliveries(bad_top_constraints) == 8

    slots = [
        SlotSpec(name='C_a', dimension='C', owned_paths=(), options=(SlotOption('stock'), SlotOption('opt_a'))),
        SlotSpec(name='C_b', dimension='C', owned_paths=(), options=(SlotOption('stock'), SlotOption('opt_b'))),
        SlotSpec(name='D_data', dimension='D', owned_paths=(), options=(SlotOption('stock'), SlotOption('q8'))),
        SlotSpec(name='R_rt', dimension='R', owned_paths=(), options=(
            SlotOption('stock'), SlotOption('fa'), SlotOption('cg'), SlotOption('ub512'),
        )),
    ]
    base_commit, _, _, _, _ = _init_repo_with_two_candidates(tmp_path)
    store = Store(tmp_path / 'home')
    try:
        store.create_task({
            'task_id': 't-budget-parity',
            'objective': 'Budget validation parity test',
            'constraints': bad_top_constraints,
            'allowed_effects': ['workspace.read', 'workspace.write'],
            'target': 'bluezone-sm89',
            'budget': {'max_steps': 16},
        })
        cdr_res = scheduler_direct.try_direct_combine_cdr(
            store,
            't-budget-parity',
            {'node_id': 'combine_cdr', 'kind': 'merge', 'state': 'ready', 'depends_on': []},
            wave_dir=tmp_path / 'wave',
            base_repo=tmp_path / 'base_repo',
            base_ref=base_commit,
            sealed_slots=slots,
            target_profile='bluezone-sm89',
        )
        assert cdr_res is not None
        assert cdr_res['selected_count'] == 8
    finally:
        store.close()

    # (b) Invalid budget under objective.delivery returns structured grounding_problems() without crashing.
    nested_doc = _granite_lab_first_contract(attempt_budget=4, desired_deliveries=1)
    nested_doc.pop('delivery')
    nested_doc['objective']['delivery'] = {'desired_deliveries': 2}  # missing attempt_budget
    gprobs = req.grounding_problems(nested_doc)
    assert any('requires attempt_budget' in str(p.get('reason', '')) for p in gprobs)

    # (c) plan_compile.requested_delivery_count returns 8 for attempt_budget=8 (top-level or nested).
    doc8 = _granite_lab_first_contract(attempt_budget=8, desired_deliveries=2)
    assert plan_compile.requested_delivery_count(doc8) == 8


def test_578_correction_2_preserves_outputs_review_and_explicit_reviews_across_all_kinds():
    """Correction #2: outputs[].review, step.review, step.verifier.review, and task review obligations
    must be preserved even on step kinds whose default review is False (deliver, build, tune).
    """
    doc = _granite_lab_first_contract(attempt_budget=4, desired_deliveries=1)
    cat = plan_catalog.load()
    sel = plan_select.context(doc, catalog=cat)

    ir = {
        'format': 'factory.plan-ir/1',
        'steps': [
            {
                'id': 'integrate_reviewed',
                'kind': 'integrate',
                'parts': ['layer-compute'],
                'objective': 'Implement optimization with explicit output review request.',
                'depends_on': [],
                'outputs': [{'name': 'change', 'kind': 'diff', 'review': True}],
            },
            {
                'id': 'deliver_reviewed',
                'kind': 'deliver',
                'arm': 'candidate-1',
                'objective': 'Deliver candidate with explicit outputs[].review on deliver (default review=False).',
                'depends_on': ['integrate_reviewed'],
                'outputs': [{'name': 'lab_request', 'kind': 'lab_request', 'review': True}],
            },
        ],
    }
    assert plan_ir.problems(ir, sel, catalog=cat) == []
    compiled_doc, _, _ = plan_compile.compile_plan(ir, sel, doc, catalog=cat)
    assert node_contract.problems(compiled_doc) == []
    by_id = {n['node_id']: n for n in compiled_doc['nodes']}

    for nid in ('integrate_reviewed', 'deliver_reviewed'):
        assert by_id[nid]['verifier']['review'] is True
        assert 'semantic_assessment' in by_id[nid]['evidence_obligations']


@pytest.mark.parametrize('delivery_block', [
    {'mode': 'source_only', 'attempt_budget': 4, 'desired_deliveries': 1, 'distinct': True},
    {'mode': 'source_only', 'distinct': True},
])
def test_578_correction_3_composed_source_only_integrate_and_merge_strip_generated_proof_gates(delivery_block):
    """Correction #3: Composed source_only integrate/merge plans consistently remove generated
    pre-Lab proof gates (verifier.review=False, no semantic_assessment, no O18/O20) and bind
    native workbench checks on both integrate and merge so work_order=revisable is normalized.
    """
    from test_combine_cdr_generalization import _make_matrix_contract

    doc = _make_matrix_contract('Granite-4.0-H-Tiny', 'bluezone-sm89', matrix_wave=False)
    doc['delivery'] = dict(delivery_block)
    doc.setdefault('obligations', []).extend([
        {
            'id': 'O18',
            'form': 'report',
            'statement': 'Reviewed opinion about loader rejection.',
            'judged_by': 'review',
            'from': {'origin': 'node_type_rule', 'item': 'MUST-DECLARED'},
        },
        {
            'id': 'O20',
            'form': 'opinion',
            'statement': 'Prove every must-rule of every named node type.',
            'judged_by': 'review',
            'from': {'origin': 'node_type_rule', 'item': 'MUST-DECLARED'},
        },
    ])
    cat = plan_catalog.load()
    sel = plan_select.context(doc, catalog=cat)

    ir = {
        'format': 'factory.plan-ir/1',
        'merge': {'option': 'M1', 'why': 'Compose two independent source diffs before Lab submission.'},
        'steps': [
            {
                'id': 'integrate_a',
                'kind': 'integrate',
                'relation': 'independent_alternative',
                'branch': 'alt_a',
                'parts': ['prefix-reuse'],
                'objective': 'Implement prefix state cache optimization A.',
                'depends_on': [],
            },
            {
                'id': 'integrate_b',
                'kind': 'integrate',
                'relation': 'independent_alternative',
                'branch': 'alt_b',
                'parts': ['expert-source'],
                'objective': 'Implement host-RAM expert store optimization B.',
                'depends_on': [],
            },
            {
                'id': 'combine_diffs',
                'kind': 'merge',
                'relation': 'composed',
                'objective': 'Compose diffs A and B cleanly for Lab verification.',
                'depends_on': ['integrate_a', 'integrate_b'],
            },
            {
                'id': 'deliver_composed',
                'kind': 'deliver',
                'relation': 'composed',
                'objective': 'Deliver composed source candidate to Lab Manager.',
                'depends_on': ['combine_diffs'],
            },
        ],
    }
    assert plan_ir.problems(ir, sel, catalog=cat) == []
    compiled_doc, _, _ = plan_compile.compile_plan(ir, sel, doc, catalog=cat)
    assert node_contract.problems(compiled_doc) == []
    by_id = {n['node_id']: n for n in compiled_doc['nodes']}

    for nid in ('integrate_a', 'integrate_b', 'combine_diffs'):
        node = by_id[nid]
        assert node['verifier']['review'] is False, f'{nid} must not force pre-Lab review'
        assert 'semantic_assessment' not in node['evidence_obligations'], f'{nid} must strip semantic_assessment'
        assert 'O18' not in (node.get('requirement_ids') or ())
        assert 'O20' not in (node.get('requirement_ids') or ())
        assert 'work_order=revisable' in (node.get('briefing') or {}).get('facts', ())
        assert any(
            t['tool'] == 'factory.source_workbench.verify_change'
            for cc in node['ccs'] for t in cc['checker']['tools']
        ), f'{nid} must bind native source_workbench.verify_change'
    assert 'relation=composed' in by_id['combine_diffs']['briefing']['facts']
    assert 'work_order=revisable' in by_id['deliver_composed']['briefing']['facts']
