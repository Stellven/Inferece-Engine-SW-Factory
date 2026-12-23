"""Acceptance & regression tests for Issue #578:
Planner: emit revisable candidate work orders, preserve Lab-first execution, and isolate combinatorial failures.
"""
from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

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
    requirements as req,
    scheduler_direct,
)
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
    3. One source build serves multiple runtime combinations (`unique_bundles == 1`, `delivery_count == 2`).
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
        res = scheduler_direct._deliver_cdr_manifest(
            store, 't-578', node, manifest_mixed,
            lm=lm, loaded_contract=contract, cand_arms=['candidate-1', 'candidate-2'],
            required_baselines={'stock'}, baseline_subject=baseline_subject,
            shared_stock=False, recipe='source-only',
        )
        assert res is not None
        assert res['delivery_count'] == 2
        assert res['unique_bundles'] == 1  # Acceptance #3: 1 source build serves both runtime combos!
        assert res['failed_combinations'] == 1  # Acceptance #1: bad combo isolated, healthy delivered!
        pkg = json.loads(store.artifact_bytes('t-578', f"lab-package:{res['package_id']}"))
        assert set(pkg['lab_task']['arms']) == {'stock', 'candidate-1', 'candidate-2'}
        assert pkg['lab_task']['arms']['candidate-1']['subject'] == pkg['lab_task']['arms']['candidate-2']['subject']
        assert pkg['lab_task']['arms']['candidate-1']['args'] != pkg['lab_task']['arms']['candidate-2']['args']
        assert pkg['lab_task']['arms']['candidate-1']['subject'] != pkg['lab_task']['arms']['stock']['subject']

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

        # Acceptance #2: All combinations failing returns None (no fabricated delivery) and honest search outcome.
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


def test_578_acceptance_6_scheduler_revises_work_orders_preserving_immutable_constraints():
    """Acceptance #6: Scheduler can revise decomposition, ordering, capability hints, and optional work
    without altering model identity, target profile, or final Lab correctness requirements.
    """
    doc = _granite_lab_first_contract(attempt_budget=4, desired_deliveries=1)
    cat = plan_catalog.load()
    sel = plan_select.context(doc, catalog=cat)
    ir = {
        'format': 'factory.plan-ir/1',
        'steps': [
            {
                'id': 'integrate_a',
                'kind': 'integrate',
                'relation': 'independent_alternative',
                'branch': 'alt_a',
                'parts': ['layer-compute'],
                'objective': 'Implement CUDA decode optimization A.',
                'depends_on': [],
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
                'objective': 'Deliver optional variant B.',
                'depends_on': ['integrate_b'],
            },
        ],
    }
    compiled_doc, plan, _ = plan_compile.compile_plan(ir, sel, doc, catalog=cat)

    # Valid Scheduler revision: drop optional alternative B and add a capability hint on integrate_a.
    revised = ai_planner.revise_work_order_plan(
        compiled_doc,
        task_input=doc,
        drop_optional_nodes=['integrate_b', 'deliver_b'],
        capability_hints={'integrate_a': ['factory.source_workbench']},
        reorder=['integrate_a', 'deliver_a'],
    )
    assert [n['node_id'] for n in revised['nodes']] == ['integrate_a', 'deliver_a']
    assert 'factory.source_workbench' in revised['nodes'][0]['work']['helpful_ccs']
    # Final Lab correctness requirement O1 stays intact on deliver_a!
    assert 'O1' in revised['nodes'][1]['requirement_ids']
    assert revised['nodes'][0]['hands_to'] == 'deliver_a'
    assert revised['nodes'][1]['hands_to'] == 'lab_manager'

    # Correction #1a: dropping an optional producer without dropping or rewiring its delivery MUST be rejected!
    with pytest.raises(ValueError, match='dangling'):
        ai_planner.revise_work_order_plan(
            compiled_doc,
            task_input=doc,
            drop_optional_nodes=['integrate_b'],
        )

    # Correction #1b: dropping optional producer with explicit rewiring recomputes hands_to & validates routes!
    int_a_node = next(n for n in compiled_doc['nodes'] if n['node_id'] == 'integrate_a')
    int_a_port = next(o['name'] for o in int_a_node['outputs'] if o['kind'] == 'diff')
    rewired = ai_planner.revise_work_order_plan(
        compiled_doc,
        task_input=doc,
        drop_optional_nodes=['integrate_b'],
        rewire_inputs={'deliver_b': [{'name': int_a_port, 'from': f'integrate_a.{int_a_port}'}]},
    )
    rewired_by_id = {n['node_id']: n for n in rewired['nodes']}
    assert set(rewired_by_id) == {'integrate_a', 'deliver_a', 'deliver_b'}
    assert rewired_by_id['deliver_b']['predecessors'] == ['integrate_a']
    assert rewired_by_id['deliver_b']['inputs'] == [{'name': int_a_port, 'from': f'integrate_a.{int_a_port}'}]
    assert rewired_by_id['integrate_a']['hands_to'] in {'deliver_a', 'deliver_b'}
    assert rewired_by_id['deliver_b']['hands_to'] == 'lab_manager'
    assert node_contract.problems(rewired) == []

    # Correction #1c: dropping optional consumer while leaving a dead-end producer MUST be rejected!
    with pytest.raises(ValueError, match='dead-end'):
        ai_planner.revise_work_order_plan(
            compiled_doc,
            task_input=doc,
            drop_optional_nodes=['deliver_b'],
        )

    # Correction #1d: rewiring to an unknown port MUST be rejected!
    with pytest.raises(ValueError, match='unknown output port'):
        ai_planner.revise_work_order_plan(
            compiled_doc,
            task_input=doc,
            drop_optional_nodes=['integrate_b'],
            rewire_inputs={'deliver_b': [{'name': 'change', 'from': 'integrate_a.nonexistent'}]},
        )

    # Invalid revision: attempting to mutate model identity or drop final correctness requirement is rejected!
    with pytest.raises(ValueError, match='immutable'):
        ai_planner.revise_work_order_plan(
            compiled_doc,
            task_input=doc,
            override_model_id='model/other-model',
        )
    with pytest.raises(ValueError, match='immutable'):
        ai_planner.revise_work_order_plan(
            compiled_doc,
            task_input=doc,
            drop_requirement_ids=['O1'],
        )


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
