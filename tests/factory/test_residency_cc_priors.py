"""Unit tests for memory-residency-aware CC selection and general CC scorecard priors."""
from __future__ import annotations

import copy
import json

from jiuwenswarm.factory import ai_planner, plan_catalog, plan_ir, plan_select, targets


def _base_open_means_task(*, target_name: str, model_name: str, vram_gb: float | None = None,
                          request: str = 'Speed up decode throughput', extra_constraints: dict | None = None) -> dict:
    model: dict = {'name': model_name, 'checkpoint': 'model.gguf', 'format': 'gguf'}
    if vram_gb is not None:
        model['vram_gb'] = vram_gb
    doc: dict = {
        'schema': 'intent.contract/2',
        'contract': {'id': f'test-residency-{target_name}'},
        'objective': {'kind': 'improve', 'request': request},
        'subject': {
            'engine': {
                'name': 'llama.cpp',
                'revision': '9048bad8d6e3a0f9f1726e238e451181c7e02613',
            },
            'model': model,
            'machine': {'name': target_name, 'hardware': target_name},
        },
        'obligations': [
            {
                'id': 'O1',
                'form': 'provide',
                'statement': 'Preserve greedy parity and improve decode throughput.',
                'deliverable': {'kind': 'source_change'},
            },
        ],
    }
    if extra_constraints:
        doc['execution_constraints'] = dict(extra_constraints)
    return doc


def test_residency_context_explicit_boolean_overrides():
    task_res = _base_open_means_task(
        target_name='bluezone-sm89',
        model_name='big-model',
        vram_gb=48.0,
        extra_constraints={'model_fully_resident': True},
    )
    ctx_res = targets.residency_context(task_res)
    assert ctx_res['model_fully_resident'] is True
    assert ctx_res['regime'] == 'resident'
    assert ctx_res['model_vram_gb'] == 48.0
    assert ctx_res['target_vram_budget_gb'] == 14.5
    assert ctx_res['margin_gb'] == -33.5

    task_ooc = _base_open_means_task(
        target_name='spark-gb10',
        model_name='tiny-model',
        vram_gb=4.0,
        extra_constraints={'model_fully_resident': False},
    )
    ctx_ooc = targets.residency_context(task_ooc)
    assert ctx_ooc['model_fully_resident'] is False
    assert ctx_ooc['regime'] == 'out_of_core'
    assert ctx_ooc['model_vram_gb'] == 4.0
    assert ctx_ooc['target_vram_budget_gb'] == 111.69
    assert ctx_ooc['margin_gb'] == 107.69


def test_residency_context_budget_and_unknown_target():
    resident = targets.residency_context(
        _base_open_means_task(target_name='bluezone-sm89', model_name='small-q4', vram_gb=10.0)
    )
    assert resident['model_fully_resident'] is True
    assert resident['regime'] == 'resident'
    assert resident['target_vram_budget_gb'] == 14.5
    assert resident['margin_gb'] == 4.5

    ooc = targets.residency_context(
        _base_open_means_task(target_name='bluezone-sm89', model_name='large-moe', vram_gb=24.0)
    )
    assert ooc['model_fully_resident'] is False
    assert ooc['regime'] == 'out_of_core'
    assert ooc['margin_gb'] == -9.5

    unknown = targets.residency_context(
        _base_open_means_task(target_name='mystery-board', model_name='unknown-model'),
        target_profile='unknown-target-xyz',
    )
    assert unknown['model_fully_resident'] is None
    assert unknown['regime'] == 'unknown'
    assert unknown['target_vram_budget_gb'] is None
    assert unknown['margin_gb'] is None


def test_residency_context_pack_catalog_lookup():
    task = {
        'schema': 'intent.contract/2',
        'subject': {
            'model': {'name': 'MiMo', 'pack_id': 'uniform-iq2-xs'},
            'machine': {'name': 'dgx-spark'},
        },
    }
    ctx = targets.residency_context(task)
    assert ctx['model_vram_gb'] is not None
    assert 80.0 < ctx['model_vram_gb'] < 95.0
    assert ctx['target_vram_budget_gb'] == 111.69
    assert ctx['model_fully_resident'] is True
    assert ctx['regime'] == 'resident'


def test_plan_catalog_parses_regime_and_emits_in_prompt_view():
    cat = plan_catalog.reload()
    caps = cat['capsules']

    assert caps['decode.build_speculative_decoder']['regime']['axis'] == 'R'
    assert caps['decode.build_speculative_decoder']['regime']['memory_regime'] == 'resident'
    assert caps['decode.build_speculative_decoder']['regime']['exact_parity'] is True

    assert caps['engine.build_host_expert_store']['regime']['axis'] == 'D'
    assert caps['engine.build_host_expert_store']['regime']['memory_regime'] == 'out_of_core'
    assert caps['engine.build_host_expert_store']['regime']['exact_parity'] is True

    assert caps['backend.build_quantized_matmul_kernel']['regime']['axis'] == 'C'
    assert caps['backend.build_quantized_matmul_kernel']['regime']['memory_regime'] == 'any'

    assert caps['weights.build_muse_nvfp4_reader']['regime']['requires_opt_in'] is True
    assert caps['weights.build_weight_pack_compiler']['regime']['requires_opt_in'] is True
    assert caps['weights.build_expert_precision_bank']['regime']['requires_opt_in'] is True
    assert caps['runtime.build_draft_spec_decode']['regime']['axis'] == 'R'

    pv = json.loads(plan_catalog.prompt_view(cat))
    by_id = {row['id']: row for row in pv['builder_capsules']}
    assert by_id['decode.build_speculative_decoder']['regime']['axis'] == 'R'
    assert by_id['engine.build_host_expert_store']['regime']['axis'] == 'D'
    others_by_id = {row['id']: row for row in pv['other_capsules']}
    assert others_by_id['runtime.build_draft_spec_decode']['regime']['axis'] == 'R'
    assert others_by_id['weights.build_weight_pack_compiler']['regime']['requires_opt_in'] is True


def test_plain_prompt_resident_vs_out_of_core_and_speculative_decoder_not_blocked():
    cat = plan_catalog.reload()
    resident_task = _base_open_means_task(
        target_name='spark-gb10',
        model_name='generic-dense-8b',
        vram_gb=8.0,
        request='Speed up decode',
    )
    ooc_task = copy.deepcopy(resident_task)
    ooc_task['subject']['model']['vram_gb'] = 180.0

    sel_res = plan_select.context(resident_task, cat)
    sel_ooc = plan_select.context(ooc_task, cat)

    assert sel_res['residency_regime']['regime'] == 'resident'
    assert sel_ooc['residency_regime']['regime'] == 'out_of_core'

    res_rows = {r['capsule']: r for r in sel_res['cc_resolution']['open_means_candidates']}
    ooc_rows = {r['capsule']: r for r in sel_ooc['cc_resolution']['open_means_candidates']}

    # Speculative decoder must NOT be blocked by hardcoded prompt keywords on plain prompts.
    assert 'decode.build_speculative_decoder' in res_rows
    assert 'decode.build_speculative_decoder' in ooc_rows

    # Declarative requires_opt_in excludes converters on plain improve prompts.
    assert 'weights.build_muse_nvfp4_reader' not in res_rows
    assert 'weights.build_weight_pack_compiler' not in res_rows
    assert 'weights.build_expert_precision_bank' not in res_rows

    # Resident boosts C+R (+3.0) and memory_regime=resident (+2.0), and suppresses out_of_core D (-3.0 vs +3.0).
    assert res_rows['decode.build_speculative_decoder']['score'] == (
        ooc_rows['decode.build_speculative_decoder']['score'] + 5.0
    )
    assert res_rows['engine.build_host_expert_store']['score'] == (
        ooc_rows['engine.build_host_expert_store']['score'] - 6.0
    )


def test_scorecard_priors_attach_shrink_and_penalize():
    cat = plan_catalog.reload()
    task = _base_open_means_task(
        target_name='spark-gb10',
        model_name='generic-dense-8b',
        vram_gb=8.0,
        request='Speed up decode',
    )
    base_sel = plan_select.context(task, cat)
    base_scores = {r['capsule']: r['score'] for r in base_sel['cc_resolution']['open_means_candidates']}

    candidates = base_sel['candidates']
    specs = {c['id']: (plan_select._component_spec(c) if c['builder'] else {}) for c in cat['capsules'].values()}
    profiles = {c['id']: plan_select._capsule_profile(c, specs[c['id']]) for c in cat['capsules'].values()}

    lifecycle = {
        'schema': 'factory.cc-scorecard/1',
        'target_profile': 'spark-gb10',
        'capsules': {
            'a' * 64: {
                'cc_id': 'decode.build_speculative_decoder',
                'release': 'a' * 64,
                'state': 'promote',
                'dispatches': 12,
                'measured_waves': 12,
                'median_tok_s_delta': 18.0,
                'best_speedup': 1.45,
                'build_pass_rate': 1.0,
                'parity_pass_rate': 1.0,
            },
            'b' * 64: {
                'cc_id': 'engine.build_host_expert_store',
                'release': 'b' * 64,
                'state': 'archive',
                'dispatches': 8,
                'measured_waves': 8,
                'median_tok_s_delta': -2.0,
                'best_speedup': 0.98,
                'build_pass_rate': 1.0,
                'parity_pass_rate': 1.0,
            },
            'c' * 64: {
                'cc_id': 'engine.build_expert_weight_cache',
                'release': 'c' * 64,
                'state': 'rsi_repair',
                'dispatches': 4,
                'measured_waves': 0,
                'median_tok_s_delta': None,
                'best_speedup': None,
                'build_pass_rate': 0.25,
                'parity_pass_rate': 0.0,
            },
            'd' * 64: {
                'cc_id': 'backend.build_quantized_matmul_kernel',
                'release': 'd' * 64,
                'state': 'experimental',
                'dispatches': 1,
                'measured_waves': 1,
                'median_tok_s_delta': 18.0,
                'best_speedup': 1.45,
                'build_pass_rate': 1.0,
                'parity_pass_rate': 1.0,
            },
        },
    }

    ranked = plan_select._rank_open_means_candidates(
        task,
        candidates,
        profiles,
        residency=base_sel['residency_regime'],
        cc_lifecycle=lifecycle,
    )
    rows = {r['capsule']: r for r in ranked}

    spec_prior = rows['decode.build_speculative_decoder']['prior']
    assert spec_prior == {
        'state': 'promote',
        'measured_waves': 12,
        'median_tok_s_delta': 18.0,
        'best_speedup': 1.45,
        'build_pass_rate': 1.0,
        'parity_pass_rate': 1.0,
    }
    assert rows['decode.build_speculative_decoder']['score'] > base_scores['decode.build_speculative_decoder']
    assert rows['decode.build_speculative_decoder']['score'] <= base_scores['decode.build_speculative_decoder'] + 3.0

    # Low sample count shrinks bonus compared to promoted high sample count.
    low_delta = rows['backend.build_quantized_matmul_kernel']['score'] - base_scores['backend.build_quantized_matmul_kernel']
    high_delta = rows['decode.build_speculative_decoder']['score'] - base_scores['decode.build_speculative_decoder']
    assert 0.0 < low_delta < high_delta

    # archive and rsi_repair are penalized.
    assert rows['engine.build_host_expert_store']['score'] == round(base_scores['engine.build_host_expert_store'] - 2.0, 2)
    assert rows['engine.build_expert_weight_cache']['score'] == round(base_scores['engine.build_expert_weight_cache'] - 3.0, 2)


def test_ai_planner_rules_reference_residency_and_priors():
    assert 'selection.residency_regime' in ai_planner.RULES
    assert 'prior' in ai_planner.RULES
    assert 'feature/parts' in ai_planner.RULES


def test_resolve_ir_axis_aware_sibling_diversification_and_residency_observability():
    cat = plan_catalog.reload()
    task = _base_open_means_task(
        target_name='spark-gb10',
        model_name='generic-dense-8b',
        vram_gb=8.0,
        request='Speed up decode throughput',
    )
    sel = plan_select.context(task, cat)
    assert sel['cc_resolution']['residency_regime']['regime'] == 'resident'

    ir = {
        'format': 'factory.plan-ir/1',
        'steps': [
            {
                'id': 'inspect_engine',
                'kind': 'inspect',
                'objective': 'Inspect target engine layout.',
                'depends_on': [],
            },
            {
                'id': 'integrate_compute',
                'kind': 'integrate',
                'feature': 'compute-optimization',
                'parts': ['cuda-decode'],
                'objective': 'Optimize quantized compute kernels.',
                'depends_on': ['inspect_engine'],
            },
            {
                'id': 'integrate_runtime',
                'kind': 'integrate',
                'feature': 'runtime-optimization',
                'parts': ['cuda-decode'],
                'objective': 'Optimize decode runtime behavior.',
                'depends_on': ['inspect_engine'],
            },
            {
                'id': 'combine',
                'kind': 'merge',
                'objective': 'Combine compute and runtime changes.',
                'depends_on': ['integrate_compute', 'integrate_runtime'],
            },
            {
                'id': 'build_candidate',
                'kind': 'build',
                'objective': 'Build merged candidate.',
                'depends_on': ['combine'],
            },
            {
                'id': 'deliver',
                'kind': 'deliver',
                'objective': 'Deliver candidate.',
                'depends_on': ['build_candidate'],
            },
        ],
    }

    _, resolution, problems = plan_ir.resolve_ir(ir, sel, catalog=cat)
    assert problems == []
    assert resolution['residency_regime']['regime'] == 'resident'

    by_step = {b['step_id']: b for b in resolution['step_bindings']}
    compute_ccs = by_step['integrate_compute']['resolved_primary_ccs']
    runtime_ccs = by_step['integrate_runtime']['resolved_primary_ccs']
    assert len(compute_ccs) == 1
    assert len(runtime_ccs) == 1
    assert compute_ccs[0] != runtime_ccs[0]
    assert cat['capsules'][compute_ccs[0]]['regime']['axis'] == 'C'
    assert cat['capsules'][runtime_ccs[0]]['regime']['axis'] == 'R'


def test_exact_parity_and_resident_memory_regime_scoring_boosts():
    task = _base_open_means_task(
        target_name='spark-gb10',
        model_name='generic-dense-8b',
        vram_gb=8.0,
        request='Speed up decode throughput',
    )

    def _fake_cand(cid: str, *, axis: str, memory_regime: str, exact_parity: bool) -> dict:
        return {
            'capsule': cid,
            'unit': cid.split('.')[-1],
            'kind': 'builder',
            'features': {
                'name_match': 0.5,
                'acceptance': 'performance',
                'hardware': {'match': True, 'detail': 'ok'},
            },
            'regime': {
                'axis': axis,
                'memory_regime': memory_regime,
                'exact_parity': exact_parity,
                'requires_opt_in': False,
            },
        }

    cands = [
        _fake_cand('synth.build_alpha', axis='C', memory_regime='any', exact_parity=False),
        _fake_cand('synth.build_beta', axis='C', memory_regime='any', exact_parity=True),
        _fake_cand('synth.build_gamma', axis='C', memory_regime='resident', exact_parity=False),
        _fake_cand('synth.build_delta', axis='C', memory_regime='resident', exact_parity=True),
    ]
    profiles = {c['capsule']: {'head_tokens': set(), 'identity_tokens': set(), 'declared_model_families': ()} for c in cands}
    ranked = plan_select._rank_open_means_candidates(
        task,
        cands,
        profiles,
        residency={'regime': 'resident'},
    )
    scores = {r['capsule']: r['score'] for r in ranked}
    assert scores['synth.build_beta'] == round(scores['synth.build_alpha'] + 1.0, 2)
    assert scores['synth.build_gamma'] == round(scores['synth.build_alpha'] + 2.0, 2)
    assert scores['synth.build_delta'] == round(scores['synth.build_alpha'] + 3.0, 2)
