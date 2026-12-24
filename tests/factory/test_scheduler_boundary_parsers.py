"""Seeded negative-control tests for Scheduler upstream boundary parsers (#600), #586, and sibling integrate lanes."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest

from jiuwenswarm.factory import (
    ai_planner,
    node_contract,
    parallel,
    plan_catalog,
    plan_checks,
    plan_compile,
    plan_ir,
    plan_select,
    planner,
    requirements as req,
    scheduler,
    scheduler_handoff,
    taskgraph,
    tla_check,
    tla_graph,
)
from jiuwenswarm.factory.store import Store
from jiuwenswarm.factory.variant_matrix import SlotOption, SlotSpec

from test_combine_cdr_generalization import _make_matrix_contract, _matrix_merge_ir
from test_plan_ir_cdr_and_ci_gate import _cdr_contract


@pytest.fixture(autouse=True)
def _win32_fsync_dir_compat(monkeypatch):
    """Store._fsync_dir uses POSIX os.O_DIRECTORY; no-op on Windows only."""
    if not hasattr(os, 'O_DIRECTORY'):
        monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _path: None))


def _slots() -> tuple[SlotSpec, ...]:
    return (
        SlotSpec(
            'C_kernel',
            (),
            (SlotOption('stock'), SlotOption('c1'), SlotOption('c2'), SlotOption('c3')),
            dimension='C',
            cc_id='engine.test_c',
            cc_release='a' * 64,
        ),
        SlotSpec(
            'D_pack',
            (),
            (SlotOption('stock'), SlotOption('d1')),
            dimension='D',
            cc_id='weights.test_d',
            cc_release='b' * 64,
        ),
        SlotSpec(
            'R_runtime',
            (),
            (SlotOption('stock'), SlotOption('r1'), SlotOption('r2')),
            dimension='R',
            cc_id='runtime.test_r',
            cc_release='c' * 64,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Shared boundary parsers: scheduler_contracts.py
# ---------------------------------------------------------------------------


def test_scheduler_contracts_delivery_budget_precedence_and_validation():
    from jiuwenswarm.factory.scheduler_contracts import delivery_budget, delivery_budget_optional

    full_task = {
        'constraints': {
            'attempt_budget': 11,
            'deliveries_budget': 10,
            'deliveries_per_run': 9,
            'deliveries': 8,
            'delivery': {'attempt_budget': 7, 'max_deliveries': 6, 'min_deliveries': 5},
        },
        'input': {'delivery': {'attempt_budget': 4, 'max_deliveries': 3, 'min_deliveries': 2}},
    }
    assert delivery_budget(full_task, deliveries_budget=12) == 12
    assert delivery_budget(full_task) == 11
    assert delivery_budget_optional(full_task) == 11

    t2 = copy.deepcopy(full_task)
    del t2['constraints']['attempt_budget']
    assert delivery_budget(t2) == 10
    assert delivery_budget_optional(t2) == 10

    del t2['constraints']['deliveries_budget']
    assert delivery_budget(t2) == 9

    del t2['constraints']['deliveries_per_run']
    assert delivery_budget(t2) == 8

    del t2['constraints']['deliveries']
    assert delivery_budget(t2) == 7

    del t2['constraints']['delivery']['attempt_budget']
    assert delivery_budget(t2) == 6

    del t2['constraints']['delivery']['max_deliveries']
    assert delivery_budget(t2) == 5

    del t2['constraints']['delivery']
    assert delivery_budget(t2) == 4

    del t2['input']['delivery']['attempt_budget']
    assert delivery_budget(t2) == 3

    del t2['input']['delivery']['max_deliveries']
    assert delivery_budget(t2) == 2

    del t2['input']['delivery']
    assert delivery_budget(t2) == 16
    assert delivery_budget(t2, default=24) == 24
    assert delivery_budget_optional(t2) is None

    # Invalid top-level attempt_budget=0 must fall through cleanly to nested delivery.attempt_budget (#579 parity).
    assert delivery_budget({
        'constraints': {'attempt_budget': 0, 'delivery': {'attempt_budget': 8, 'desired_deliveries': 2}},
    }) == 8


@pytest.mark.parametrize('bad', [True, False, 0, -5, 4097, 8.0, '8', None, [], {}])
def test_scheduler_contracts_delivery_budget_rejects_invalid_values(bad):
    from jiuwenswarm.factory.scheduler_contracts import delivery_budget, delivery_budget_optional

    task = {
        'constraints': {
            'attempt_budget': bad,
            'deliveries_budget': bad,
            'deliveries_per_run': bad,
            'deliveries': bad,
            'delivery': {'attempt_budget': bad, 'max_deliveries': bad, 'min_deliveries': bad},
        },
        'input': {'delivery': {'attempt_budget': bad, 'max_deliveries': bad, 'min_deliveries': bad}},
    }
    assert delivery_budget(task, deliveries_budget=bad) == 16
    assert delivery_budget_optional(task) is None
    assert delivery_budget(None) == 16
    assert delivery_budget({'constraints': ['not-a-dict']}) == 16


def test_scheduler_contracts_task_target_profile_precedence():
    from jiuwenswarm.factory.scheduler_contracts import task_target_profile

    task_dict_target = {
        'target': {'profile': 'jetson-orin'},
        'constraints': {'target_profile': 'spark-gb10'},
    }
    assert task_target_profile(task_dict_target, explicit='custom-gpu', selection_options={'target_profile': 'opt-gpu'}) == 'custom-gpu'
    assert task_target_profile(task_dict_target, selection_options={'target_profile': 'opt-gpu'}) == 'opt-gpu'
    assert task_target_profile(task_dict_target) == 'spark-gb10'

    task_only_dict = {'target': {'profile': 'jetson-orin'}, 'constraints': {}}
    assert task_target_profile(task_only_dict) == 'jetson-orin'

    task_only_str = {'target': 'spark-gb10', 'constraints': {}}
    assert task_target_profile(task_only_str) == 'spark-gb10'

    # Never silently defaults to 'bluezone-sm89' when unset or when task['target'] is set.
    assert task_target_profile({}) is None
    assert task_target_profile({'target': '  '}) is None
    assert task_target_profile({'target': {}}, default='fallback-prof') == 'fallback-prof'
    assert task_target_profile({'target': 'spark-gb10'}, default='bluezone-sm89') == 'spark-gb10'


# ---------------------------------------------------------------------------
# 2. scheduler.py wiring: _infer_auto_deliveries & plan_matrix_batch
# ---------------------------------------------------------------------------


def test_infer_auto_deliveries_honors_attempt_budget():
    assert scheduler._infer_auto_deliveries({'delivery': {'attempt_budget': 6}}) == 6
    assert scheduler._infer_auto_deliveries({'deliveries_budget': 10}) == 10
    assert scheduler._infer_auto_deliveries(
        {},
        task_input={'delivery': {'mode': 'source_only', 'attempt_budget': 7}},
    ) == 7
    assert scheduler._infer_auto_deliveries({'delivery': {'attempt_budget': True}}) == 16


def test_plan_matrix_batch_honors_attempt_budget_on_auto_shape():
    wave = scheduler.plan_matrix_batch(
        _slots(),
        task={'constraints': {'dimension_shape': 'auto', 'delivery': {'attempt_budget': 5}}},
        ranking_mode='post_cartesian',
    )
    assert len(wave) == 5


def test_plan_matrix_batch_uses_task_target_for_predictor_and_scorecard(tmp_path: Path, monkeypatch):
    seen_profiles: list[str] = []

    class SpyPredictor:
        def score(self, combo, *, target_profile, history=()):
            seen_profiles.append(target_profile)

            class _Score:
                predicted_tok_s = 100.0

            return _Score()

    for target_field, expected in (('spark-gb10', 'spark-gb10'), ({'profile': 'jetson-orin'}, 'jetson-orin')):
        seen_profiles.clear()
        scheduler.plan_matrix_batch(
            _slots(),
            task={'target': target_field, 'constraints': {'dimension_shape': '2x1x1'}},
            rsi_predictor=SpyPredictor(),
            ranking_mode='post_cartesian',
        )
        assert seen_profiles and set(seen_profiles) == {expected}

    # Verify certified_receipts is queried with task['target'] when active_lane_cap is set.
    from jiuwenswarm.factory import cc_scorecard

    queried_targets: list[str] = []

    def fake_certified_receipts(host, target_profile):
        queried_targets.append(target_profile)
        return []

    monkeypatch.setattr(cc_scorecard, 'certified_receipts', fake_certified_receipts)
    with Store(tmp_path / 'store') as store:
        scheduler.plan_matrix_batch(
            _slots(),
            task={'target': 'spark-gb10', 'constraints': {'dimension_shape': '2x1x1', 'active_lane_cap': 1}},
            tactics_store=store,
            ranking_mode='post_cartesian',
        )
    assert queried_targets == ['spark-gb10']


# ---------------------------------------------------------------------------
# 3. #586: requirements.delivery_info matrix_wave when spec.total < min_d
# ---------------------------------------------------------------------------


def test_586_explicit_dimension_shape_sets_matrix_wave_even_when_total_below_min_deliveries():
    doc = _cdr_contract(min_deliveries=16, max_deliveries=16, dimension_shape='2x2x2')
    info = req.delivery_info(doc)
    assert info.get('matrix_wave') is True
    assert info.get('effective_cap') == 8
    assert info.get('matrix_capacity') == 8
    assert info.get('matrix_capacity_shortfall') == 8

    # Compact matrix wave IR (single deliver sink) must remain admitted by plan_ir.
    cat = plan_catalog.load()
    sel = plan_select.context(doc, cat)
    assert sel['delivery'].get('matrix_wave') is True
    ir = {
        'format': plan_ir.FORMAT,
        'steps': [
            {'id': 'inspect_engine', 'kind': 'inspect', 'objective': 'Inspect baseline.', 'depends_on': []},
            {
                'id': 'integrate_prefix',
                'kind': 'integrate',
                'parts': ['prefix-reuse'],
                'objective': 'Implement prefix reuse.',
                'depends_on': ['inspect_engine'],
            },
            {
                'id': 'deliver_wave',
                'kind': 'deliver',
                'arm': 'candidate',
                'objective': 'Deliver matrix wave candidate.',
                'depends_on': ['integrate_prefix'],
            },
        ],
    }
    assert plan_ir.problems(ir, sel, catalog=cat) == []


def test_586_attempt_budget_with_dimension_shape_sets_matrix_wave():
    doc = _cdr_contract(min_deliveries=1, max_deliveries=1, dimension_shape='2x2x2')
    doc['delivery'] = {'mode': 'source_only', 'attempt_budget': 12, 'distinct': True}
    info = req.delivery_info(doc)
    assert info.get('attempt_budget') == 12
    assert info.get('matrix_wave') is True
    assert info.get('matrix_capacity') == 8

    # 1x1x1 (total < 2) with min_deliveries=2 still does NOT relax static minimum.
    static_doc = _cdr_contract(min_deliveries=2, max_deliveries=2, dimension_shape='1x1x1', candidate_arms=['a', 'b'])
    assert not req.delivery_info(static_doc).get('matrix_wave')


# ---------------------------------------------------------------------------
# 4. Sibling integrate auto-branching & planner/ai_planner alignment
# ---------------------------------------------------------------------------


def test_parallel_integrate_lanes_auto_assigned_and_aligned_end_to_end(tmp_path: Path, monkeypatch):
    cat = plan_catalog.load()
    doc_in = _make_matrix_contract('Granite-4.0-H-Tiny', 'bluezone-sm89', matrix_wave=False)
    # Single-delivery (max_deliveries=1) DAG with 2 sibling write integrate lanes & no explicit branch.
    assert req.delivery_info(doc_in)['max_deliveries'] == 1
    sel = plan_select.context(doc_in, cat)
    ir = _matrix_merge_ir('Granite-4.0-H-Tiny', 'bluezone-sm89')

    graph_doc, plan, derivation, _ = plan_compile.compile_plan_with_resolution(ir, sel, doc_in, catalog=cat)
    assert node_contract.problems(graph_doc) == []
    problems, _ = plan_checks.run(graph_doc, plan, doc_in, cat)
    assert problems == []

    by_id = {n['node_id']: n for n in graph_doc['nodes']}
    lane_a, lane_b = 'integrate_prefix_cache', 'integrate_host_expert_store'
    assert by_id[lane_a].get('branch') == lane_a
    assert by_id[lane_b].get('branch') == lane_b
    # Merge node is not a sibling integrate; it stays without an auto-assigned sibling lane.
    assert 'branch' not in by_id['combine_cdr']

    # tla_check derives disjoint checkout:* scopes.
    model = tla_check.execution_model(graph_doc)
    assert model['exclusive'][lane_a] == [f'checkout:{lane_a}']
    assert model['exclusive'][lane_b] == [f'checkout:{lane_b}']

    # Graph.tla renders cleanly and preserves disjoint branch scopes.
    tla_src = tla_graph.render_graph_tla(graph_doc, doc_in, plan)
    assert f'"checkout:{lane_a}"' in tla_src and f'"checkout:{lane_b}"' in tla_src
    try:
        tla_check.tools()
        tlc_res = tla_check.check_graph_tla(tla_src, tmp_path / 'tlc_parallel_lanes')
        assert tlc_res['passed'], tlc_res['problems']
    except tla_check.TlaUnavailable:
        pass

    # ai_planner._task_bundle enables worktrees=True + max_nodes=2 EVEN when max_deliveries == 1!
    task = ai_planner._task_bundle(
        doc_in,
        {'node_contracts': graph_doc},
        tmp_path / 'contract.json',
        tmp_path / 'plan.json',
        execution_model=model,
    )
    assert task['constraints']['parallel']['worktrees'] is True
    assert task['constraints']['parallel']['max_nodes'] == 2
    assert parallel.settings(task) == (2, None, True)
    assert scheduler_handoff.parallel_problems(task, model) == []

    # planner.graph_nodes & ai_planner.graph_preview stay valid standalone AND propagate worktree_lane
    # cleanly once taskgraph.NODE_FIELDS supports worktree_lane.
    gnodes = planner.graph_nodes(task, plan, graph_doc)
    gby_id = {n['node_id']: n for n in gnodes}
    assert 'branch' not in gby_id[lane_a]
    preview = ai_planner.graph_preview('t', tmp_path / 'contract.json', plan, graph_doc)
    pby_id = {n['node_id']: n for n in preview['nodes']}
    assert lane_a in pby_id and lane_b in pby_id
    if 'worktree_lane' in taskgraph.NODE_FIELDS:
        assert gby_id[lane_a]['worktree_lane'] == lane_a
        assert gby_id[lane_b]['worktree_lane'] == lane_b
        assert pby_id[lane_a]['worktree_lane'] == lane_a
        assert pby_id[lane_b]['worktree_lane'] == lane_b
    else:
        with monkeypatch.context() as mp:
            mp.setattr(taskgraph, 'NODE_FIELDS', set(taskgraph.NODE_FIELDS) | {'worktree_lane'})
            gnodes_wl = planner.graph_nodes(task, plan, graph_doc)
            gwl = {n['node_id']: n for n in gnodes_wl}
            assert gwl[lane_a]['worktree_lane'] == lane_a
            assert gwl[lane_b]['worktree_lane'] == lane_b
            assert 'branch' not in gwl[lane_a]
            preview_wl = ai_planner.graph_preview('t', tmp_path / 'contract.json', plan, graph_doc)
            pwl = {n['node_id']: n for n in preview_wl['nodes']}
            assert pwl[lane_a]['worktree_lane'] == lane_a
            assert pwl[lane_b]['worktree_lane'] == lane_b

    # parallel.holds honors planner's exclusive map with worktrees=True and folds to 'checkout' when worktrees=False.
    hold_wt = parallel.holds(task, worktrees=True)
    assert hold_wt(gby_id[lane_a]) == {f'checkout:{lane_a}'}
    assert hold_wt(gby_id[lane_b]) == {f'checkout:{lane_b}'}
    assert hold_wt(gby_id[lane_a]).isdisjoint(hold_wt(gby_id[lane_b]))

    hold_shared = parallel.holds(task, worktrees=False)
    assert hold_shared(gby_id[lane_a]) == {'checkout'}
    assert hold_shared(gby_id[lane_b]) == {'checkout'}

    # Negative control for single integrate: 1 write integrate node stays bare 'checkout' (no spurious auto-branch).
    single_doc = _cdr_contract(min_deliveries=1, max_deliveries=1, dimension_shape=None)
    single_sel = plan_select.context(single_doc, cat)
    single_ir = {
        'format': plan_ir.FORMAT,
        'steps': [
            {'id': 'inspect_engine', 'kind': 'inspect', 'objective': 'Inspect baseline.', 'depends_on': []},
            {
                'id': 'integrate_prefix',
                'kind': 'integrate',
                'parts': ['prefix-reuse'],
                'objective': 'Implement prefix reuse.',
                'depends_on': ['inspect_engine'],
            },
            {'id': 'deliver_one', 'kind': 'deliver', 'arm': 'candidate', 'objective': 'Deliver.', 'depends_on': ['integrate_prefix']},
        ],
    }
    s_graph, _, _, _ = plan_compile.compile_plan_with_resolution(single_ir, single_sel, single_doc, catalog=cat)
    s_by_id = {n['node_id']: n for n in s_graph['nodes']}
    assert 'branch' not in s_by_id['integrate_prefix']
    assert tla_check.execution_model(s_graph)['exclusive']['integrate_prefix'] == ['checkout']
