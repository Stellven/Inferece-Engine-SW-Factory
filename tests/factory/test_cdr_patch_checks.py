"""Exploratory matrix lanes earn a native patch receipt, never a synthetic review."""
import pytest

from jiuwenswarm.factory import node_check, plan_catalog, plan_compile, plan_select
from test_combine_cdr_generalization import _make_matrix_contract, _matrix_merge_ir


@pytest.mark.parametrize('matrix', [True, False])
def test_matrix_only_uses_native_lane_checks(matrix):
    model, target = 'Granite-4.0-H-Tiny', 'bluezone-sm89'
    doc = _make_matrix_contract(model, target, matrix_wave=matrix)
    catalog = plan_catalog.load()
    graph, *_ = plan_compile.compile_plan_with_resolution(
        _matrix_merge_ir(model, target), plan_select.context(doc, catalog), doc, catalog=catalog)
    lanes = [n for n in graph['nodes'] if n['node_id'].startswith('integrate_')]
    assert len(lanes) == 2
    # O11 is an explicit review obligation in the fixture, bound to just one lane.
    assert sum('O11' in lane['requirement_ids'] for lane in lanes) == 1
    for lane in lanes:
        needs_review = not matrix or 'O11' in lane['requirement_ids']
        assert lane['verifier']['review'] is needs_review
        assert ('semantic_assessment' in lane['evidence_obligations']) is needs_review
        assert 'mandatory_checks' in lane['evidence_obligations']
        assert any(tool['verifier'] == 'factory.source_workbench.verify_change'
                   for tool in node_check.tool_entries(lane))


@pytest.mark.parametrize('reason', ['review', 'semantic', 'missing_checker', 'mixed'])
def test_lane_keeps_review_when_native_check_is_insufficient(reason):
    step = dict(kind='integrate')
    lane = dict(outputs=[dict(name='change', kind='diff')], verifier=dict(review=True), briefing={},
                evidence_obligations=['mandatory_checks', 'semantic_assessment'], requirement_ids=['O1'],
                ccs=[dict(checker=dict(tools=[dict(tool='factory.source_workbench.verify_change',
                                                   stage='native CC execution', outputs=['change'])]))])
    if reason == 'semantic':
        step['evidence_obligations'] = ['semantic_assessment']
    if reason == 'missing_checker':
        lane['ccs'] = []
    if reason == 'mixed':
        lane['outputs'].append(dict(kind='evidence', name='pack'))
    assert not plan_compile._cdr_patch_policy(lane, step, {'O1'} if reason == 'review' else set())
    assert lane['verifier']['review'] and 'semantic_assessment' in lane['evidence_obligations']


@pytest.mark.parametrize('result', ['pass', 'fail', 'changed'])
def test_host_runs_bound_tool_once_and_checks_reserved_diff(monkeypatch, result):
    out = dict(name='change', kind='diff')
    tool = 'factory.source_workbench.verify_change'
    spec = dict(outputs=[out], verifier=dict(review=False),
                ccs=[dict(cc='factory.source_workbench', outputs=['change'], checker=dict(
                    tools=[dict(tool=tool, outputs=['change'], stage='native CC execution')]))])
    context = dict(check=spec, final=dict(spec, node_id='lane', briefing=dict(facts=['cdr_patch_input=true']),
                                        evidence_obligations=['mandatory_checks']))
    subject = dict(head='base', diff_sha256='patch')
    request = dict(output='node', subjects=dict(change=dict(inputs=dict(checkout='lane'))))
    calls = []
    checks = node_check.NodeChecks(None)

    def measure(task, node, context, entry, **inputs):
        calls.append(entry.get('verifier'))
        return dict(kind='diff', output='change', obs_id='test', entry=entry, passed=result != 'fail',
                    outcome=result, reason='native result', head='base',
                    diff_sha256='different' if result == 'changed' else 'patch',
                    verifier=dict(checks=[dict(name='owned_change', stage='native CC execution', status='pass')]))

    monkeypatch.setattr(checks, '_measure', measure)
    monkeypatch.setattr(checks, '_measurement', lambda task_id, row: row)
    values = dict(measurements=[], issues=[], passed=False)
    args = (dict(task_id='test'), {}, context, {}, request, values, dict(change=subject))
    if result == 'changed':
        with pytest.raises(node_check.ExecutionError, match='different patch'):
            checks._deterministic_node_check(*args)
    else:
        checks._deterministic_node_check(*args)
        assert values['passed'] is (result == 'pass'), values
    assert calls == [tool]
