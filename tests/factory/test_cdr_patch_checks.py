"""Exploratory matrix lanes earn a native patch receipt, never a synthetic review."""
from pathlib import Path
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
        b'+const char * kv = getenv("LLAMA_KV_OFFLOAD");\n'
        b'+const char * offset = getenv("GGML_CUDA_OFFSET");\n'
        b'+const char * off = getenv("LLAMA_FOO_OFF");\n'
        b'+const char * log = getenv("LLAMA_LOG_LEVEL_OVERRIDE");\n'
        b'+GGML_LOG_INFO("not a getenv call");\n'
    )
    flags = scheduler_direct._extract_patch_opt_in_env_flags(patch)
    assert flags == {
        'GGML_CUDA_OFFSET': '1',
        'GGML_MAMBA_FUSED_SCAN': '1',
        'LLAMA_BLUEZONE_CUDA_DECODE': '1',
        'LLAMA_KV_OFFLOAD': '1',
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


def test_try_direct_combine_cdr_hydrates_live_context_and_records_predictor_context(tmp_path):
    """try_direct_combine_cdr hydrates tactics, kernel profile, and model_fully_resident from host."""
    import json
    from jiuwenswarm.factory import scheduler_direct, tactics_ledger
    from jiuwenswarm.factory.store import Store

    home = tmp_path / 'factory-home'
    with Store(home) as store:
        store.create_task({
            'task_id': 't-hydrate',
            'objective': 'Hydrate RSI context',
            'constraints': {'target_profile': 'bluezone-sm89', 'model_fully_resident': True, 'parent_tok_s': 100.0},
        })
        tactics_ledger.record_tactic(
            store,
            't-hydrate',
            {
                'tactic_id': 'tac-repeat',
                'hypothesis': 'Test repeat combo penalty',
                'outcome': 'rejected',
                'target_profile': 'bluezone-sm89',
                'matrix_options': {'C_base': 'stock', 'D_data': 'stock', 'R_runtime': 'cuda_graph'},
            },
        )
        kp = {
            'schema': 'factory.kernel-profile/1',
            'profiler_tier': 'tier3a_nsys',
            'bottleneck_class': 'memory_bw',
            'provenance': {'target_profile': 'bluezone-sm89', 'decode_window_us': 1000.0},
            'recommended_cc_targets': [],
            'top_kernels': [
                {
                    'name': 'ggml_cuda_mmvq',
                    'op_type': 'MUL_MAT',
                    'calls_per_tok': 1.0,
                    'total_us': 520.0,
                    'pct_of_decode': 52.0,
                },
            ],
        }
        kp_path = tmp_path / 'kp.json'
        kp_path.write_text(json.dumps(kp), encoding='utf-8')
        store.put_artifact('t-hydrate', 'gui:kernel-profile.json', kp_path, 'application/json', None)

        node = {'node_id': 'combine_cdr', 'kind': 'merge', 'depends_on': [], 'capsules': ['scheduler.select_cdr_wave']}
        res = scheduler_direct.try_direct_combine_cdr(
            store, 't-hydrate', node, wave_dir=tmp_path / 'wave',
        )
        assert res is not None
        report = json.loads(Path(res['report_path']).read_text(encoding='utf-8'))
        pctx = report['predictor_context']
        assert pctx['tactic_history_count'] >= 1
        assert pctx['has_kernel_profile'] is True
        assert pctx['model_fully_resident'] is True
        assert isinstance(pctx['tactics_rules_count'], int)

        # Verify novelty penalty (0.85x) lowered the repeated cuda_graph score relative to a fresh run.
        with_hist = {
            row['choices'].get('R_runtime'): row['predicted_tok_s']
            for row in report['matrix']
        }
        res_no_hist = scheduler_direct.try_direct_combine_cdr(
            host=None,
            task_id='t-no-hist',
            node=node,
            wave_dir=tmp_path / 'wave-fresh',
            selection_options={'target_profile': 'bluezone-sm89', 'parent_tok_s': 100.0},
        )
        fresh_report = json.loads(Path(res_no_hist['report_path']).read_text(encoding='utf-8'))
        without_hist = {
            row['choices'].get('R_runtime'): row['predicted_tok_s']
            for row in fresh_report['matrix']
        }
        assert 'cuda_graph' in with_hist and 'cuda_graph' in without_hist
        assert with_hist['cuda_graph'] < without_hist['cuda_graph']
        assert pytest.approx(with_hist['cuda_graph'] / without_hist['cuda_graph'], rel=0.02) == 0.85


def test_gui_wave_executor_defaults_profiling_tier3a_and_allows_opt_out(monkeypatch):
    """gui_wave_executor enables nsys tier3a by default on Bluezone while respecting explicit opt-out."""
    from jiuwenswarm.factory import gui_wave_executor

    monkeypatch.setattr(gui_wave_executor.shutil, 'which', lambda _name: None)
    default_pol = gui_wave_executor._default_profiling_policy({'target_profile': 'bluezone-sm89'})
    assert default_pol is not None and default_pol['profile_tier'] == 'tier3a'

    assert gui_wave_executor._default_profiling_policy({'target_profile': 'bluezone-sm89', 'profiling': {}}) is None
    assert gui_wave_executor._default_profiling_policy(
        {'target_profile': 'bluezone-sm89', 'profiling': {'profile_tier': 'off'}},
    ) is None


def test_variant_matrix_eligible_slots_filters_out_of_core_when_resident():
    """_eligible_slots filters out_of_core options when model_fully_resident=True while keeping stock."""
    from jiuwenswarm.factory.variant_matrix import SlotOption, SlotSpec, _eligible_slots

    slot = SlotSpec(
        name='D_residency',
        dimension='D',
        owned_paths=(),
        options=(
            SlotOption(name='stock'),
            SlotOption(name='nvme_stream', env_flags={'A': '1'}, cdr_traits=('memory_regime:out_of_core',)),
            SlotOption(name='pinned_spill', env_flags={'B': '1'}, cdr_traits=('out_of_core',)),
            SlotOption(name='kv_q8', env_flags={'C': '1'}, cdr_traits=('kv_quant',)),
        ),
    )
    filtered = _eligible_slots((slot,), True)
    kept_names = [opt.name for opt in filtered[0].options]
    assert kept_names == ['stock', 'kv_q8']

    unfiltered = _eligible_slots((slot,), False)
    assert [opt.name for opt in unfiltered[0].options] == ['stock', 'nvme_stream', 'pinned_spill', 'kv_q8']


def test_scheduler_brief_nsys_kernel_profile_summary(tmp_path):
    """_nsys_kernel_profile_summary extracts compact bounded nsys summary from gui:kernel-profile.json."""
    import json
    from jiuwenswarm.factory import scheduler_brief
    from jiuwenswarm.factory.store import Store

    with Store(tmp_path / 'brief-home') as store:
        store.create_task({'task_id': 't-kp', 'objective': 'Test nsys brief'})
        doc = {
            'schema': 'factory.kernel-profile/1',
            'bottleneck_class': 'memory_bw',
            'tier3b': {'achieved_bw_gb_s': 712.5},
            'tier3a': {
                'top_kernels': [
                    {'name': f'kernel_{i}', 'pct_of_decode': 20.0 - i}
                    for i in range(7)
                ],
            },
        }
        kp_path = tmp_path / 'kp.json'
        kp_path.write_text(json.dumps(doc), encoding='utf-8')
        store.put_artifact('t-kp', 'gui:kernel-profile.json', kp_path, 'application/json', None)
        summary = scheduler_brief._nsys_kernel_profile_summary(store, 't-kp')
        assert summary is not None
        assert summary['bottleneck'] == 'memory_bw'
        assert summary['bandwidth_gb_s'] == 712.5
        assert len(summary['top_kernels']) == 5
        assert summary['top_kernels'][0] == {'name': 'kernel_0', 'pct': 20.0}
