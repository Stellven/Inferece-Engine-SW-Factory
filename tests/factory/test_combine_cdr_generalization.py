"""V-Model L1/L2 unit & chunk tests for #449 generalized compact combine_cdr DAG & zero-hardcoding objective builder."""
from __future__ import annotations

import copy
from pathlib import Path
import subprocess

import pytest

from jiuwenswarm.factory import (
    gui_wave_executor,
    plan_catalog,
    plan_compile,
    plan_select,
    requirements as req,
    scheduler_direct,
)
from jiuwenswarm.factory.variant_matrix import SlotOption, SlotSpec


REPO = Path(__file__).resolve().parents[2]
MIMO_CONTRACT = REPO / 'jiuwenswarm' / 'factory' / 'requirements' / 'mimo-mxfp4-spark-improve.contract.yaml'


def _matrix_merge_ir(model_name: str, target_profile: str) -> dict:
    return {
        'format': 'factory.plan-ir/1',
        'merge': {'option': 'M1', 'why': f'Combine independent diffs for {model_name} on {target_profile}.'},
        'steps': [
            {
                'id': 'inspect_engine',
                'kind': 'inspect',
                'objective': f'Inspect stock llama.cpp for {model_name} on {target_profile}.',
                'depends_on': [],
            },
            {
                'id': 'integrate_prefix_cache',
                'kind': 'integrate',
                'parts': ['prefix-reuse'],
                'objective': f'Integrate prefix state cache for {model_name} behind a default-off gate.',
                'depends_on': ['inspect_engine'],
            },
            {
                'id': 'integrate_host_expert_store',
                'kind': 'integrate',
                'parts': ['expert-source'],
                'objective': f'Integrate host-RAM expert store for {model_name} behind a default-off gate.',
                'depends_on': ['inspect_engine'],
            },
            {
                'id': 'combine_cdr',
                'kind': 'merge',
                'objective': f'Expand and combine CDR matrix wave for {model_name} on {target_profile}.',
                'depends_on': ['integrate_prefix_cache', 'integrate_host_expert_store'],
            },
            {
                'id': 'deliver',
                'kind': 'deliver',
                'objective': f'Deliver combined source candidates for {model_name}.',
                'depends_on': ['combine_cdr'],
            },
        ],
    }


def _make_matrix_contract(model_name: str, target_profile: str, *, matrix_wave: bool = True) -> dict:
    doc = copy.deepcopy(req.load(MIMO_CONTRACT))
    slug = model_name.lower().replace('.', '-').replace(' ', '-')
    doc['contract']['id'] = f'cdr-gen-{slug}'
    doc['subject']['model']['name'] = model_name
    doc['subject']['model']['description'] = f'model/{slug}'
    doc['basis']['target']['spec'] = f'spec/{slug}-on-{target_profile}/target'
    doc['subject']['machine']['hardware'] = f'hw/{target_profile}'
    doc['objective']['request'] = f'Optimize {model_name} across Compute, Data, and Runtime on {target_profile}.'
    if matrix_wave:
        doc['delivery'] = {'mode': 'source_only', 'min_deliveries': 8, 'max_deliveries': 16, 'distinct': True}
        doc.setdefault('execution_constraints', {})['dimension_shape'] = '4x2x4'
    else:
        doc['delivery'] = {'mode': 'source_only', 'min_deliveries': 1, 'max_deliveries': 1, 'distinct': False}
        if isinstance(doc.get('execution_constraints'), dict):
            doc['execution_constraints'].pop('dimension_shape', None)
    return doc


@pytest.mark.parametrize(
    'model_name,target_profile',
    [
        ('Granite-4.0-H-Tiny', 'bluezone-sm89'),
        ('LFM2.5-24B-A2B', 'bluezone-sm89'),
        ('MiMo', 'spark-gb10'),
        ('Acme-MoE-18B', 'rtx-5090-node'),
    ],
)
def test_plan_compile_binds_select_cdr_wave_on_matrix_merge_for_any_model(model_name: str, target_profile: str):
    """plan_compile binds scheduler.select_cdr_wave.select_wave on matrix_wave=True merge nodes for any model/target."""
    cat = plan_catalog.load()
    doc = _make_matrix_contract(model_name, target_profile, matrix_wave=True)
    dinfo = req.delivery_info(doc)
    assert dinfo.get('matrix_wave') is True

    sel = plan_select.context(doc, cat)
    ir = _matrix_merge_ir(model_name, target_profile)
    graph_doc, _plan, derivation, _cc_res = plan_compile.compile_plan_with_resolution(ir, sel, doc, catalog=cat)

    nodes_by_id = {n['node_id']: n for n in graph_doc['nodes']}
    merge_node = nodes_by_id['combine_cdr']
    assert merge_node['work']['capability'] == 'scheduler.select_cdr_wave.select_wave'
    assert 'scheduler.select_cdr_wave' in merge_node['work']['eligible_ccs']
    assert 'role=merge' in merge_node['briefing']['facts']
    assert 'cdr_wave_selector=scheduler.select_cdr_wave' in merge_node['briefing']['facts']
    assert 'semantic_assessment' not in merge_node['evidence_obligations']
    assert merge_node['verifier'] == {'review': False}
    assert merge_node['ccs'] == [
        {'cc': 'scheduler.select_cdr_wave', 'outputs': ['combined'], 'checker': {'tools': []}},
    ]
    assert any(d.get('node') == 'combine_cdr' and d.get('rule') == 'cdr_matrix_merge' for d in derivation)


def test_plan_compile_does_not_bind_select_cdr_wave_when_not_matrix_wave():
    """Ordinary non-matrix merge nodes keep standard merge review semantics."""
    cat = plan_catalog.load()
    doc = _make_matrix_contract('Acme-MoE-18B', 'rtx-5090-node', matrix_wave=False)
    assert not req.delivery_info(doc).get('matrix_wave')

    sel = plan_select.context(doc, cat)
    ir = _matrix_merge_ir('Acme-MoE-18B', 'rtx-5090-node')
    graph_doc, _plan, _derivation, _cc_res = plan_compile.compile_plan_with_resolution(ir, sel, doc, catalog=cat)

    merge_node = {n['node_id']: n for n in graph_doc['nodes']}['combine_cdr']
    assert merge_node['work'].get('capability') != 'scheduler.select_cdr_wave.select_wave'
    assert 'semantic_assessment' in merge_node['evidence_obligations']


@pytest.mark.parametrize(
    'opt_type,prompt,target_profile,model_display,extra_spec,quant,shape,must_contain,must_not_contain',
    [
        (
            'decode_throughput',
            'Maximize decode throughput (tok/s) with guarded CUDA kernel optimizations.',
            'bluezone-sm89',
            'Granite-4.0-H-Tiny',
            {'weight_quant': 'Q4_K_M', 'kv_cache': 'f16'},
            'Q4_K_M',
            {'C': 4, 'D': 1, 'R': 2},
            ['Optimize Granite-4.0-H-Tiny on bluezone-sm89.', 'Keep Q4_K_M weights and f16 KV cache.'],
            [],
        ),
        (
            'ttft_prefill',
            'Minimize time-to-first-token (TTFT) and prefill latency on long prompts.',
            'spark-gb10',
            'MiMo-V2',
            {'weight_quant': 'auto', 'kv_cache': 'auto'},
            'MXFP4',
            {'C': 2, 'D': 2, 'R': 4},
            ['Optimize MiMo-V2 on spark-gb10.', 'Allow weight quantization exploration across data variants.'],
            ['bluezone-sm89', 'Bluezone', 'f16 KV', 'Keep MXFP4'],
        ),
        (
            'vram_reduction',
            'Reduce peak GPU VRAM footprint below 12 GiB while preserving exact greedy parity.',
            'rtx-5090-node',
            'Acme-MoE-18B',
            {},
            None,
            {'C': 4, 'D': 2, 'R': 4},
            ['Optimize Acme-MoE-18B on rtx-5090-node.', 'Allow weight quantization exploration across data variants.'],
            ['bluezone-sm89', 'Bluezone', 'f16 KV', 'Keep '],
        ),
        (
            'vram_custom_kv',
            'Reduce VRAM using q8_0 KV cache on a custom workstation node.',
            'rtx-5090-node',
            'LFM2.5-24B-A2B',
            {'kv_cache': 'q8_0'},
            'Q4_K_M',
            {'C': 4, 'D': 1, 'R': 2},
            ['Optimize LFM2.5-24B-A2B on rtx-5090-node.', 'Keep Q4_K_M weights and q8_0 KV cache.'],
            ['bluezone-sm89', 'Bluezone', 'f16 KV'],
        ),
    ],
)
def test_build_objective_zero_hardcoding_across_opt_types_and_targets(
    opt_type: str,
    prompt: str,
    target_profile: str,
    model_display: str,
    extra_spec: dict,
    quant: str | None,
    shape: dict,
    must_contain: list[str],
    must_not_contain: list[str],
):
    """_build_objective derives target, model, quant, and KV constraints purely from spec & shape."""
    spec = {'prompt': prompt, 'target_profile': target_profile, **extra_spec}
    objective = gui_wave_executor._build_objective(
        spec,
        model_display=model_display,
        quant=quant,
        shape=shape,
        source_basis='Start from the pinned stock engine.',
        timing_context='Inspect operation timings from task evidence.',
        capsule_advice=('profiler.cuda_op_timer',),
    )
    assert prompt in objective, f'{opt_type}: prompt missing'
    for expected in must_contain:
        assert expected in objective, f'{opt_type}: expected {expected!r} in {objective!r}'
    for forbidden in must_not_contain:
        assert forbidden not in objective, f'{opt_type}: forbidden {forbidden!r} leaked into {objective!r}'


def test_should_use_compact_combine_cdr_helper(monkeypatch):
    """Use one opt-in expansion path for smoke and production matrices."""
    monkeypatch.delenv('FACTORY_COMPACT_COMBINE_CDR', raising=False)
    # Default (not opted in): preserves legacy batch splitting for backwards compatibility.
    assert gui_wave_executor._should_use_compact_combine_cdr(
        {'deliveries_per_run': 16, 'dimension_shape': '4x2x2'},
    ) is False

    # Opted in via spec flag: activates for any matrix > 4 (e.g. 4x1x2 = 8, 4x2x4 = 32, 3x2x2 = 12).
    assert gui_wave_executor._should_use_compact_combine_cdr(
        {'compact_combine_cdr': True, 'deliveries_per_run': 8, 'dimension_shape': '4x1x2'},
    ) is True
    assert gui_wave_executor._should_use_compact_combine_cdr(
        {'compact_combine_cdr': True, 'deliveries_per_run': 16, 'dimension_shape': '4x2x4'},
    ) is True
    # The smoke wave must exercise the same expansion as a larger matrix.
    assert gui_wave_executor._should_use_compact_combine_cdr(
        {'compact_combine_cdr': True, 'deliveries_per_run': 4, 'dimension_shape': '2x1x2'},
    ) is True
    assert gui_wave_executor._should_use_compact_combine_cdr(
        {'compact_combine_cdr': True, 'deliveries_per_run': 1, 'dimension_shape': '1x1x1'},
    ) is False

    # Opted in via environment variable.
    monkeypatch.setenv('FACTORY_COMPACT_COMBINE_CDR', '1')
    assert gui_wave_executor._should_use_compact_combine_cdr(
        {'deliveries_per_run': 12, 'dimension_shape': '3x2x2'},
    ) is True


def _make_git_lane(tmp_path: Path, name: str, rel_file: str, content: str, base_repo: Path | None = None):
    if base_repo is None:
        repo = tmp_path / 'base'
        repo.mkdir()
        subprocess.run(['git', 'init', '-q'], cwd=repo, check=True)
        subprocess.run(['git', 'config', 'user.email', 'test@example.invalid'], cwd=repo, check=True)
        subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=repo, check=True)
        (repo / 'kernel_a.cu').write_text('int ka() { return 0; }\n', encoding='utf-8')
        (repo / 'kernel_b.cu').write_text('int kb() { return 0; }\n', encoding='utf-8')
        subprocess.run(['git', 'add', '.'], cwd=repo, check=True)
        subprocess.run(['git', 'commit', '-q', '-m', 'base'], cwd=repo, check=True)
        base = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
        return repo, base
    wt = tmp_path / f'wt-{name}'
    subprocess.run(['git', 'worktree', 'add', '--detach', str(wt), 'HEAD'], cwd=base_repo, check=True)
    (wt / rel_file).write_text(content, encoding='utf-8')
    subprocess.run(['git', 'add', rel_file], cwd=wt, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', f'patch-{name}'], cwd=wt, check=True)
    base = subprocess.check_output(['git', 'rev-parse', 'HEAD~1'], cwd=wt, text=True).strip()
    return wt, base


@pytest.mark.parametrize(
    'matrix_label,target_profile,d_options,r_options,budget,expected_raw_total,expected_selected,expected_unique_builds',
    [
        (
            '4x1x2_CxR',
            'spark-gb10',
            (SlotOption(name='stock', launch_flags={'-m': 'acme-q4km.gguf'}),),
            (
                SlotOption(name='stock'),
                SlotOption(name='flash_attn', launch_flags={'-fa': 'on'}, cdr_traits=('flash_attn',)),
            ),
            8,
            8,   # 2 x 2 (C=4) x 1 (D=1) x 2 (R=2) = 8
            8,
            4,   # 4 unique C-patch trees
        ),
        (
            '4x2x4_CxDxR',
            'bluezone-sm89',
            (
                SlotOption(name='stock', launch_flags={'-m': 'acme-q4km.gguf'}),
                SlotOption(name='q3k_s', launch_flags={'-m': 'acme-q3ks.gguf'}),
            ),
            (
                SlotOption(name='stock'),
                SlotOption(name='cuda_graph', env_flags={'GGML_CUDA_GRAPH_OPT': '1'}, cdr_traits=('cuda_graph',)),
                SlotOption(name='flash_attn', launch_flags={'-fa': 'on'}, cdr_traits=('flash_attn',)),
                SlotOption(
                    name='graph_fa',
                    launch_flags={'-fa': 'on'},
                    env_flags={'GGML_CUDA_GRAPH_OPT': '1'},
                    cdr_traits=('cuda_graph', 'flash_attn'),
                ),
            ),
            16,
            32,  # 2 x 2 (C=4) x 2 (D=2) x 4 (R=4) = 32
            16,
            4,   # compile-once dedup across D and R
        ),
    ],
)
def test_try_direct_combine_cdr_end_to_end_cxr_and_cxdr(
    tmp_path: Path,
    monkeypatch,
    matrix_label: str,
    target_profile: str,
    d_options: tuple[SlotOption, ...],
    r_options: tuple[SlotOption, ...],
    budget: int,
    expected_raw_total: int,
    expected_selected: int,
    expected_unique_builds: int,
):
    """try_direct_combine_cdr executes end-to-end in 0 LLM turns on synthetic C*R (4x1x2) and C*D*R (4x2x4) matrices."""
    base_repo, base_commit = _make_git_lane(tmp_path, 'base', '', '')
    wt1, _ = _make_git_lane(tmp_path, 'c1', 'kernel_a.cu', 'int ka() { return 1; }\n', base_repo)
    wt2, _ = _make_git_lane(tmp_path, 'c2', 'kernel_b.cu', 'int kb() { return 2; }\n', base_repo)

    receipts = {
        'integrate_ka': {'checkout': str(wt1), 'base_commit': base_commit},
        'integrate_kb': {'checkout': str(wt2), 'base_commit': base_commit},
    }
    monkeypatch.setattr(
        scheduler_direct,
        '_upstream_diff_receipt',
        lambda host, tid, node: receipts.get(node['node_id']),
    )

    node = {
        'node_id': 'combine_cdr',
        'kind': 'merge',
        'depends_on': ['integrate_ka', 'integrate_kb'],
        'capsules': ['scheduler.select_cdr_wave'],
    }
    wave_dir = tmp_path / f'wave-{matrix_label}'
    res = scheduler_direct.try_direct_combine_cdr(
        host=None,
        task_id=f't-{matrix_label}',
        node=node,
        wave_dir=wave_dir,
        base_repo=base_repo,
        base_ref=base_commit,
        data_slot=SlotSpec(name='D_data', dimension='D', owned_paths=(), options=d_options),
        runtime_slot=SlotSpec(name='R_runtime', dimension='R', owned_paths=(), options=r_options),
        deliveries_budget=budget,
        target_profile=target_profile,
    )
    assert res is not None
    assert res['mode'] == 'direct_combine_cdr'
    assert res['patch_count'] == 2
    assert res['raw_total'] == expected_raw_total
    assert res['selected_count'] == expected_selected
    assert res['unique_builds'] == expected_unique_builds
    assert res['skipped_lanes'] == []
    assert Path(res['report_path']).is_file()
    assert Path(res['heatmap_path']).is_file()
    assert Path(res['manifest_path']).is_file()


def test_plan_ir_enforces_compact_combine_cdr_topology_when_matrix_wave_true():
    """Track A structural invariant: matrix_wave=true with >=2 integrate lanes requires merge -> single deliver
    and orthogonal integrate lanes off inspect_engine."""
    from jiuwenswarm.factory import plan_ir

    selection = {
        'delivery': {
            'declared': True,
            'mode': 'source_only',
            'source_only': True,
            'min_deliveries': 8,
            'max_deliveries': 8,
            'matrix_wave': True,
        },
        'candidates': [{'capsule': 'test.cc', 'part': 'decode', 'features': {'slices': []}}],
        'cc_resolution': {'selection_mode': 'task_driven', 'resolved': [], 'part_to_capsule': {}},
        'merge_options': ['M1', 'M2'],
        'risks': [],
    }
    base_steps = [
        {'id': 'inspect_engine', 'kind': 'inspect', 'objective': 'Inspect stock engine', 'depends_on': []},
        {'id': 'integrate_a', 'kind': 'integrate', 'objective': 'Patch lane A', 'depends_on': ['inspect_engine']},
        {'id': 'integrate_b', 'kind': 'integrate', 'objective': 'Patch lane B', 'depends_on': ['inspect_engine']},
    ]

    # 1) Rejects missing merge step with 8 parallel deliver leaves (TLC explosion pattern)
    bad_parallel = {
        'format': 'factory.plan-ir/1',
        'selected_capsules': [{'capsule': 'test.cc', 'why': 'test'}],
        'steps': [
            *base_steps,
            *[
                {'id': f'deliver_{i}', 'kind': 'deliver', 'objective': f'Deliver {i}', 'depends_on': ['integrate_a', 'integrate_b']}
                for i in range(1, 9)
            ],
        ],
    }
    errs_parallel = plan_ir.problems(bad_parallel, selection, catalog={})
    assert any('requires a kind="merge" combine_cdr step' in e for e in errs_parallel), errs_parallel

    # 2) Rejects chained integrate_b -> integrate_a under matrix_wave=true (causes source_checkout_blocked)
    bad_chained = {
        'format': 'factory.plan-ir/1',
        'selected_capsules': [{'capsule': 'test.cc', 'why': 'test'}],
        'merge': {'option': 'M1', 'why': 'Combine orthogonal lanes'},
        'steps': [
            {'id': 'inspect_engine', 'kind': 'inspect', 'objective': 'Inspect stock engine', 'depends_on': []},
            {'id': 'integrate_a', 'kind': 'integrate', 'objective': 'Patch lane A', 'depends_on': ['inspect_engine']},
            {'id': 'integrate_b', 'kind': 'integrate', 'objective': 'Patch lane B', 'depends_on': ['integrate_a']},
            {'id': 'combine_cdr', 'kind': 'merge', 'objective': 'Combine C x D x R', 'depends_on': ['integrate_a', 'integrate_b']},
            {'id': 'deliver', 'kind': 'deliver', 'objective': 'Deliver wave', 'depends_on': ['combine_cdr']},
        ],
    }
    errs_chained = plan_ir.problems(bad_chained, selection, catalog={})
    assert any('must branch orthogonally from pinned task:source' in e for e in errs_chained), errs_chained

    # 3) Accepts compact orthogonal integrate_* -> combine_cdr -> single deliver
    good_compact = {
        'format': 'factory.plan-ir/1',
        'selected_capsules': [{'capsule': 'test.cc', 'why': 'test'}],
        'merge': {'option': 'M1', 'why': 'Combine orthogonal lanes'},
        'steps': [
            *base_steps,
            {'id': 'combine_cdr', 'kind': 'merge', 'objective': 'Combine C x D x R', 'depends_on': ['integrate_a', 'integrate_b']},
            {'id': 'deliver', 'kind': 'deliver', 'objective': 'Deliver wave', 'depends_on': ['combine_cdr']},
        ],
    }
    errs_good = [e for e in plan_ir.problems(good_compact, selection, catalog={}) if 'matrix_wave' in e]
    assert errs_good == [], errs_good


def test_direct_combine_cdr_resolves_target_profile_from_options_and_constraints(tmp_path):
    """Track C: scheduler_direct.try_direct_combine_cdr resolves target_profile from selection_options/constraints."""
    import json
    from jiuwenswarm.factory import scheduler_direct

    node = {'node_id': 'combine_cdr', 'kind': 'merge', 'depends_on': [], 'capsules': ['scheduler.select_cdr_wave']}
    res = scheduler_direct.try_direct_combine_cdr(
        host=None,
        task_id='t-spark-target',
        node=node,
        wave_dir=tmp_path,
        selection_options={'target_profile': 'spark-gb10'},
    )
    assert res is not None and json.loads(Path(res['report_path']).read_text())['target_profile'] == 'spark-gb10'

    res_custom = scheduler_direct.try_direct_combine_cdr(
        host=None,
        task_id='t-custom-target',
        node=node,
        wave_dir=tmp_path / 'custom',
        selection_options={'target_profile': 'custom-h200-node'},
        predictor=lambda _c: 42.0,
    )
    assert res_custom is not None and json.loads(Path(res_custom['report_path']).read_text())['target_profile'] == 'custom-h200-node'


def test_direct_combine_cdr_respects_model_fully_resident_and_out_of_core_traits(tmp_path):
    """try_direct_combine_cdr reads model_fully_resident from constraints and filters out_of_core options."""
    import json
    from jiuwenswarm.factory import scheduler_direct

    class _MockHost:
        home = tmp_path

        def get_task(self, _task_id):
            return {
                'task_id': _task_id,
                'constraints': {'target_profile': 'bluezone-sm89', 'model_fully_resident': True},
            }

    d_slot = SlotSpec(
        name='D_cache',
        dimension='D',
        owned_paths=(),
        options=(
            SlotOption(name='stock'),
            SlotOption(name='disk_offload', env_flags={'OFFLOAD': '1'}, cdr_traits=('memory_regime:out_of_core',)),
            SlotOption(name='in_mem_kv', env_flags={'KV_OPT': '1'}, cdr_traits=('kv_opt',)),
        ),
    )
    node = {'node_id': 'combine_cdr', 'kind': 'merge', 'depends_on': [], 'capsules': ['scheduler.select_cdr_wave']}
    res = scheduler_direct.try_direct_combine_cdr(
        host=_MockHost(),
        task_id='t-resident',
        node=node,
        wave_dir=tmp_path / 'wave-resident',
        data_slot=d_slot,
        predictor=lambda _c: 55.0,
    )
    assert res is not None
    report = json.loads(Path(res['report_path']).read_text(encoding='utf-8'))
    assert report['predictor_context']['model_fully_resident'] is True
    chosen_d = {row['choices'].get('D_cache') for row in report['matrix']}
    assert 'disk_offload' not in chosen_d
    assert 'in_mem_kv' in chosen_d or 'stock' in chosen_d


def test_try_direct_combine_cdr_accepts_verified_node_merge_ancestry_and_rejects_unverified_bases(
    tmp_path: Path,
    monkeypatch,
):
    """Stacked lanes from parallel.node_worktree carry a node_merge base_commit != pinned_base."""
    from jiuwenswarm.factory import parallel
    from jiuwenswarm.factory.scheduler import host_record
    from jiuwenswarm.factory.store import Store

    base_repo, base_commit = _make_git_lane(tmp_path, 'base', '', '')
    wt_a, _ = _make_git_lane(tmp_path, 'lane_a', 'kernel_a.cu', 'int ka() { return 1; }\n', base_repo)

    wt_b = tmp_path / 'wt-lane_b'
    subprocess.run(['git', 'worktree', 'add', '--detach', str(wt_b), base_commit], cwd=base_repo, check=True)
    (wt_b / 'kernel_a.cu').write_text('int ka() { return 1; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'kernel_a.cu'], cwd=wt_b, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'factory merge: lane_a'], cwd=wt_b, check=True)
    merge_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=wt_b, text=True).strip()
    merge_tree = subprocess.check_output(['git', 'rev-parse', 'HEAD^{tree}'], cwd=wt_b, text=True).strip()
    (wt_b / 'kernel_b.cu').write_text('int kb() { return 2; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'kernel_b.cu'], cwd=wt_b, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'patch-lane_b'], cwd=wt_b, check=True)

    wt_foreign = tmp_path / 'wt-foreign'
    subprocess.run(['git', 'worktree', 'add', '--detach', str(wt_foreign), base_commit], cwd=base_repo, check=True)
    (wt_foreign / 'other.txt').write_text('drift\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'other.txt'], cwd=wt_foreign, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'unrecorded-base'], cwd=wt_foreign, check=True)
    foreign_base = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=wt_foreign, text=True).strip()
    (wt_foreign / 'kernel_f.cu').write_text('int kf() { return 3; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'kernel_f.cu'], cwd=wt_foreign, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'patch-foreign'], cwd=wt_foreign, check=True)

    wt_bad = tmp_path / 'wt-bad'
    subprocess.run(['git', 'worktree', 'add', '--detach', str(wt_bad), merge_commit], cwd=base_repo, check=True)
    (wt_bad / 'kernel_bad.cu').write_text('int kbad() { return 4; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'kernel_bad.cu'], cwd=wt_bad, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'patch-bad'], cwd=wt_bad, check=True)

    store = Store(tmp_path / 'factory-home')
    try:
        tid = 't-node-merge-cdr'
        store.create_task({'task_id': tid, 'objective': 'combine stacked lanes'})
        base_rec = {
            'outcome': 'merged',
            'base': base_commit,
            'commit': merge_commit,
            'tree': merge_tree,
            'applied': [{'node_id': 'integrate_a', 'diff_sha256': '0' * 64}],
            'unmerged': [],
            'resolving': None,
        }
        host_record(store, tid, parallel.MERGE_KIND, dict(base_rec, node_id='integrate_b', path=str(wt_b)),
                    by='controller', module='test', limitations='')
        host_record(store, tid, parallel.MERGE_KIND,
                    dict(base_rec, node_id='integrate_bad_unmerged', unmerged=[{'node_id': 'integrate_x'}], path=str(wt_bad)),
                    by='controller', module='test', limitations='')
        host_record(store, tid, parallel.MERGE_KIND,
                    dict(base_rec, node_id='integrate_bad_tree', tree='f' * 40, path=str(wt_bad)),
                    by='controller', module='test', limitations='')
        host_record(store, tid, parallel.MERGE_KIND,
                    dict(base_rec, node_id='integrate_bad_superseded', path=str(wt_bad)),
                    by='controller', module='test', limitations='')
        host_record(store, tid, parallel.MERGE_KIND,
                    {'node_id': 'integrate_bad_superseded', 'outcome': 'conflict', 'base': base_commit},
                    by='controller', module='test', limitations='')

        receipts = {
            'integrate_a': {'checkout': str(wt_a), 'base_commit': base_commit[:10]},
            'integrate_b': {'checkout': str(wt_b), 'base_commit': merge_commit},
            'integrate_foreign': {'checkout': str(wt_foreign), 'base_commit': foreign_base},
            'integrate_bad_unmerged': {'checkout': str(wt_bad), 'base_commit': merge_commit},
            'integrate_bad_tree': {'checkout': str(wt_bad), 'base_commit': merge_commit},
            'integrate_bad_superseded': {'checkout': str(wt_bad), 'base_commit': merge_commit},
        }
        monkeypatch.setattr(
            scheduler_direct,
            '_upstream_diff_receipt',
            lambda _host, _tid, node: receipts.get(node['node_id']),
        )
        node = {
            'node_id': 'combine_cdr',
            'kind': 'merge',
            'depends_on': list(receipts.keys()),
            'capsules': ['scheduler.select_cdr_wave'],
        }
        res = scheduler_direct.try_direct_combine_cdr(
            host=store,
            task_id=tid,
            node=node,
            wave_dir=tmp_path / 'wave-stacked',
            base_repo=base_repo,
            base_ref=base_commit,
            data_slot=SlotSpec(name='D_data', dimension='D', owned_paths=(), options=(SlotOption('stock'),)),
            runtime_slot=SlotSpec(name='R_runtime', dimension='R', owned_paths=(), options=(SlotOption('stock'),)),
            deliveries_budget=8,
            target_profile='bluezone-sm89',
            predictor=lambda _c: 100.0,
        )
        assert res is not None
        assert res['patch_count'] == 2
        skipped = {row['node_id']: row['reason'] for row in res['skipped_lanes']}
        assert skipped == {
            'integrate_foreign': 'different_pinned_base',
            'integrate_bad_unmerged': 'different_pinned_base',
            'integrate_bad_tree': 'different_pinned_base',
            'integrate_bad_superseded': 'different_pinned_base',
        }
    finally:
        store.close()
