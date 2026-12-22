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
    # O11 in the fixture has from.origin == 'node_type_rule' (boilerplate ontology reminder),
    # so on matrix_wave=True exploratory lanes feeding combine_cdr use native checks rather
    # than forcing an LLM review that cannot prove downstream Lab parity yet.
    for lane in lanes:
        needs_review = not matrix
        assert lane['verifier']['review'] is needs_review
        assert ('semantic_assessment' in lane['evidence_obligations']) is needs_review
        assert ('cdr_patch_input=true' in (lane.get('briefing') or {}).get('facts', ())) is matrix
        assert 'mandatory_checks' in lane['evidence_obligations']
        assert any(tool['verifier'] == 'factory.source_workbench.verify_change'
                   for tool in node_check.tool_entries(lane))


def test_matrix_lane_preserves_explicit_task_review_obligation():
    model, target = 'Granite-4.0-H-Tiny', 'bluezone-sm89'
    doc = _make_matrix_contract(model, target, matrix_wave=True)
    doc.setdefault('obligations', []).append({
        'id': 'O99',
        'form': 'report',
        'statement': 'Explicit human/agent code review required for prefix cache safety.',
        'from': {'origin': 'task', 'part': 'prefix-reuse'},
        'judged_by': 'review',
    })
    catalog = plan_catalog.load()
    graph, *_ = plan_compile.compile_plan_with_resolution(
        _matrix_merge_ir(model, target), plan_select.context(doc, catalog), doc, catalog=catalog)
    lanes = [n for n in graph['nodes'] if n['node_id'].startswith('integrate_')]
    assert len(lanes) == 2
    assert any('O99' in lane['requirement_ids'] for lane in lanes)
    for lane in lanes:
        needs_review = 'O99' in lane['requirement_ids']
        assert lane['verifier']['review'] is needs_review
        assert ('semantic_assessment' in lane['evidence_obligations']) is needs_review
        assert ('cdr_patch_input=true' in (lane.get('briefing') or {}).get('facts', ())) is (not needs_review)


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
    assert 'cdr_patch_input=true' not in (lane.get('briefing') or {}).get('facts', ())


def test_diff_subject_error_clarifies_refs_vs_checkout():
    with pytest.raises(node_check.CheckError, match='not refs'):
        node_check._subject(None, 't1', 'diff', {'checkout': '/tmp/repo', 'refs': {'evidence_ids': ['e1']}})


def test_accepted_entries_handles_cdr_verified_only_measurements(monkeypatch):
    node = {'node_id': 'integrate_runtime', 'state': 'done', 'check': {'ccs': []}}
    verdict = {
        'obs_id': 'obs-node',
        'candidates': {'change': 'dig-1'},
        'measurements': [
            {'output': 'change', 'checkout': '/tmp/wt', 'head': 'a' * 40, 'diff_sha256': 'b' * 64,
             'entry': {'verifier': 'backend.build_cuda_decode_optimizer.verify'}},
            {'output': 'change', 'checkout': '/tmp/wt', 'head': 'a' * 40, 'diff_sha256': 'b' * 64,
             'entry': {'verifier': 'factory.source_workbench.verify_change'},
             'verifier': {'passed': True, 'source_receipt': {'base_commit': 'a' * 40, 'head_tree': 'c' * 40, 'diff_sha256': 'b' * 64}}},
        ],
    }
    parts = {'factory.source_workbench': {'obs_id': 'obs-sw', 'candidates': {'change': 'dig-1'}}}

    class _Host:
        def get_task(self, tid):
            return {'task_id': tid}

    monkeypatch.setattr(node_check, 'pending', lambda host, task, n: [])
    monkeypatch.setattr(node_check, '_decision_state', lambda host, tid, n: (parts, verdict, None))
    rows = node_check.accepted_entries(_Host(), 't1', node, 'change')
    assert len(rows) == 1
    assert rows[0]['entry']['verifier'] == 'factory.source_workbench.verify_change'
    assert rows[0]['node_verdict'] == 'obs-node'
    assert rows[0]['candidate_digest'] == 'dig-1'


def test_extract_patch_opt_in_env_flags_generalizes_and_filters():
    from jiuwenswarm.factory import scheduler_direct

    patch = (
        b'diff --git a/ggml/src/ggml-cuda/ggml-cuda.cu b/ggml/src/ggml-cuda/ggml-cuda.cu\n'
        b'+++ b/ggml/src/ggml-cuda/ggml-cuda.cu\n'
        b' context std::getenv("LLAMA_CONTEXT_ONLY_IGNORED");\n'
        b'-const char * old = std::getenv("LLAMA_REMOVED_FLAG");\n'
        b'+const char * f1 = std::getenv("LLAMA_BLUEZONE_CUDA_DECODE");\n'
        b'+const char * f2 = getenv("GGML_MAMBA_FUSED_SCAN");\n'
        b'+const char * bad1 = std::getenv("LD_PRELOAD");\n'
        b'+const char * bad2 = std::getenv("CUDA_VISIBLE_DEVICES");\n'
        b'+const char * bad3 = std::getenv("LLAMA_DISABLE_FAST_PATH");\n'
        b'+const char * bad4 = std::getenv("GGML_DEBUG_TRACE");\n'
        b'+GGML_LOG_INFO("not a getenv call");\n'
    )
    flags = scheduler_direct._extract_patch_opt_in_env_flags(patch)
    assert flags == {
        'GGML_MAMBA_FUSED_SCAN': '1',
        'LLAMA_BLUEZONE_CUDA_DECODE': '1',
    }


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
