"""V-Model L2 Scheduler Chunk Verification Suite.

Verifies the Scheduler across real module boundaries (not mocks of everything),
multiple model families (including synthetic ``Nova-14B-MoE``), and multiple
optimization objectives (decode throughput, TTFT/prefill, memory/VRAM):

1. Chunk 1 — Proposal Admission (``api.dispatch('scheduler.propose')`` + ``scheduler.finalize``)
2. Chunk 2 — Worker Large-Artifact Publication by Path & HTTP 500 Recovery (``api.py`` + ``deep_agent_runtime.py``)
3. Chunk 3 — ``node_check`` Verification Gate with Empty Legacy Fields & Artifact Citation (``node_check.py``)
4. Chunk 4 — ``combine_cdr`` Host-Direct Expansion for C×R and C×D×R on ``Nova-14B-MoE``
             (``scheduler_direct.py`` + ``variant_matrix.py``)
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import httpx
import openai
import pytest

from jiuwenswarm.factory import node_check, scheduler, scheduler_direct, variant_matrix
from jiuwenswarm.factory.api import dispatch
from jiuwenswarm.factory.node_check import CheckError, NodeChecks
from jiuwenswarm.factory.node_finalize import draft_final
from jiuwenswarm.factory.store import ScopeDenied
from jiuwenswarm.factory.taskgraph import plan_get, seed_plan
from jiuwenswarm.factory.variant_matrix import (
    SlotOption,
    SlotSpec,
    VariantCombo,
    effective_gate_policy,
    plan_exploration_batch,
    validate_combo_traits,
)

from test_node_contracts import tiny_nodes, write_contract
from test_node_finalize import CC, good_final, preliminary_nodes
from test_node_kit_fixtures import RoleReviewer, contract_capsules, install_contract_capsules  # noqa: F401

pytestmark = pytest.mark.usefixtures('contract_capsules')


# ---------------------------------------------------------------------------
# Multi-model, multi-objective scenarios (including synthetic Nova-14B-MoE)
# ---------------------------------------------------------------------------

MODEL_OBJECTIVE_SCENARIOS = [
    pytest.param(
        'Nova-14B-MoE',
        'decode_throughput',
        'Accelerate Nova-14B-MoE decode throughput (tok/s) via fused MoE MMVQ kernel, off by default.',
        'decode_tokens_per_second',
        'NOVA_MOE_MMVQ',
        id='nova-14b-moe-decode',
    ),
    pytest.param(
        'Qwen3-8B',
        'ttft_prefill',
        'Reduce Qwen3-8B prompt prefill TTFT (ms) via tiled FlashAttention prefill path, off by default.',
        'client_ttft_ms',
        'QWEN3_PREFILL_FA',
        id='qwen3-8b-ttft',
    ),
    pytest.param(
        'Llama-3.1-70B-FP8',
        'memory_vram',
        'Reduce Llama-3.1-70B-FP8 peak VRAM (MB) via quantized KV-cache layout, off by default.',
        'sampled_peak_memory_bytes',
        'LLAMA_KV_Q8',
        id='llama-70b-memory',
    ),
]


def _seed_preliminary_task(store, tmp_path, monkeypatch, *, task_id: str, objective: str, req_id: str):
    if not (tmp_path / 'contract-capsules').exists():
        install_contract_capsules(tmp_path, monkeypatch)
    nodes = preliminary_nodes()
    integrate = nodes['nodes'][0]
    integrate['objective'] = objective
    integrate['requirement_ids'] = ['C3', req_id]
    contract_path = write_contract(tmp_path / task_id, nodes)
    store.create_task(dict(
        task_id=task_id,
        objective=objective,
        contract_id=contract_path,
        allowed_effects=['workspace.read', 'workspace.write', 'process.exec'],
    ))
    seed_plan(store, store.get_task(task_id))
    store.advance_decision(task_id, 0, {'hypothesis': objective})
    return integrate


def _seed_inspect_task(store, tmp_path, monkeypatch, *, task_id: str, model_name: str, objective: str, review: bool = True, criterion=None):
    if not (tmp_path / 'contract-capsules').exists():
        install_contract_capsules(tmp_path, monkeypatch)
    nodes = tiny_nodes()
    inspect_node = dict(
        node_id='inspect_engine',
        kind='inspect',
        stage='preliminary',
        objective=f'Inspect {model_name} engine execution path for {objective}.',
        requirement_ids=['C3'],
        inputs=[{'name': 'source', 'from': 'task:source'}],
        outputs=[dict(
            name='engine_map',
            kind='evidence',
            required=True,
            criteria=[criterion or f'Document the {model_name} hot-path files and tensor shapes.'],
        )],
        work=dict(helpful_ccs=[CC], eligible_ccs=[CC]),
        ccs=[dict(cc=CC, outputs=['engine_map'], checker={'tools': []})],
        verifier=dict(review=review),
        node_limits=dict(turns=12),
        authority_ceiling=dict(effects=['workspace.read', 'process.exec'], workspace='read'),
        evidence_obligations=['mandatory_checks'],
        slots=[dict(id='bind', at='ccs', kind='ccs', **{'from': 'catalog'})],
        hands_to='integrate',
    )
    nodes['nodes'].insert(0, inspect_node)
    nodes['nodes'][1]['predecessors'] = ['inspect_engine']
    task_dir = tmp_path / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    contract_path = write_contract(task_dir, nodes)
    store.create_task(dict(
        task_id=task_id,
        objective=f'{model_name}: {objective}',
        contract_id=contract_path,
        allowed_effects=['workspace.read', 'workspace.write', 'process.exec'],
    ))
    seed_plan(store, store.get_task(task_id))
    store.advance_decision(task_id, 0, {'hypothesis': f'{model_name} {objective}'})
    return inspect_node


# ===========================================================================
# CHUNK 1 — Proposal Admission (scheduler.propose / scheduler.finalize)
# ===========================================================================

@pytest.mark.parametrize('model_name,opt_type,objective,req_id,env_gate', MODEL_OBJECTIVE_SCENARIOS)
def test_chunk1_propose_accepts_valid_ccs_across_models_and_objectives(
    store, tmp_path, monkeypatch, model_name, opt_type, objective, req_id, env_gate
):
    task_id = f'chunk1-{opt_type}'
    (tmp_path / task_id).mkdir(parents=True, exist_ok=True)
    prelim = _seed_preliminary_task(store, tmp_path, monkeypatch, task_id=task_id, objective=objective, req_id=req_id)

    # Build proposal strictly matching SCHEDULER.md ccs JSON contract.
    proposal = draft_final(prelim)
    proposal['ccs'] = [{
        'cc': CC,
        'outputs': ['change'],
        'checker': {
            'tools': [{
                'tool': f'{CC}.verify',
                'stage': 'native CC execution',
                'outputs': ['change'],
                'inputs': {'expect_range': [10, 100], 'tolerance': 2},
            }],
        },
    }]
    proposal['outputs'][0]['criteria'].append(
        f'The {model_name} gate reads {env_gate}; unset preserves stock outputs byte-for-byte.'
    )

    turn = scheduler.issue_turn(store, task_id, 'integrate', 1, deadline_s=60, mode='finalize')
    monkeypatch.setenv('FACTORY_AGENT_ROLE', 'scheduler')
    monkeypatch.setenv('FACTORY_SCHEDULER_TURN', turn['token'])

    resp = dispatch(
        store.scoped(task_id),
        task_id,
        'scheduler.propose',
        {'inputs': {
            'node_id': 'integrate',
            'final': proposal,
            'rationale': f'Bound {CC} for {model_name} ({opt_type}) with tolerance=2 from baseline variance.',
        }},
    )

    assert resp['result']['admitted'] is True
    recorded = scheduler.recorded_finals(store, task_id)
    assert len(recorded) == 1
    assert recorded[0]['node_id'] == 'integrate'
    work = scheduler.next_work(store, task_id)
    assert any(item['node_id'] == 'integrate' for item in work['runnable'])
    assert not any(item['node_id'] == 'integrate' for item in work['to_finalize'])


@pytest.mark.parametrize('model_name,opt_type,objective,req_id,env_gate', MODEL_OBJECTIVE_SCENARIOS)
def test_chunk1_propose_accepts_empty_checker_tools_shape_from_scheduler_md(
    store, tmp_path, monkeypatch, model_name, opt_type, objective, req_id, env_gate
):
    """Exact SCHEDULER.md shape: {"cc": "<id>", "outputs": ["<out>"], "checker": {"tools": []}}."""
    task_id = f'chunk1-inspect-{opt_type}'
    prelim = _seed_inspect_task(store, tmp_path, monkeypatch, task_id=task_id, model_name=model_name, objective=opt_type)

    proposal = draft_final(prelim)
    proposal['ccs'] = [{'cc': CC, 'outputs': ['engine_map'], 'checker': {'tools': []}}]

    turn = scheduler.issue_turn(store, task_id, 'inspect_engine', 1, deadline_s=60, mode='finalize')
    monkeypatch.setenv('FACTORY_AGENT_ROLE', 'scheduler')
    monkeypatch.setenv('FACTORY_SCHEDULER_TURN', turn['token'])

    resp = dispatch(
        store.scoped(task_id),
        task_id,
        'scheduler.propose',
        {'inputs': {
            'node_id': 'inspect_engine',
            'final': proposal,
            'rationale': f'Agent-only sign-off for {model_name} {opt_type} inspection.',
        }},
    )
    assert resp['result']['admitted'] is True


@pytest.mark.parametrize('model_name,opt_type,objective,req_id,env_gate', MODEL_OBJECTIVE_SCENARIOS)
@pytest.mark.parametrize(
    'bad_case,mutate',
    [
        ('missing_ccs', lambda f: f.pop('ccs', None)),
        ('empty_ccs', lambda f: f.__setitem__('ccs', [])),
        ('string_list_ccs', lambda f: f.__setitem__('ccs', [CC])),
        ('wrong_key_id', lambda f: f.__setitem__('ccs', [{'id': CC, 'outputs': ['change'], 'checker': {'tools': []}}])),
        ('missing_checker', lambda f: f.__setitem__('ccs', [{'cc': CC, 'outputs': ['change']}])),
        ('unknown_capsule', lambda f: f.__setitem__(
            'ccs', [{'cc': 'nova.unknown_capsule', 'outputs': ['change'], 'checker': {'tools': []}}]
        )),
    ],
)
def test_chunk1_propose_rejects_invalid_or_missing_ccs_cleanly(
    store, tmp_path, monkeypatch, model_name, opt_type, objective, req_id, env_gate, bad_case, mutate
):
    task_id = f'chunk1-bad-{opt_type}-{bad_case}'
    (tmp_path / task_id).mkdir(parents=True, exist_ok=True)
    prelim = _seed_preliminary_task(store, tmp_path, monkeypatch, task_id=task_id, objective=objective, req_id=req_id)

    proposal = good_final(prelim)
    mutate(proposal)

    turn = scheduler.issue_turn(store, task_id, 'integrate', 1, deadline_s=60, mode='finalize')
    monkeypatch.setenv('FACTORY_AGENT_ROLE', 'scheduler')
    monkeypatch.setenv('FACTORY_SCHEDULER_TURN', turn['token'])

    resp = dispatch(
        store.scoped(task_id),
        task_id,
        'scheduler.propose',
        {'inputs': {
            'node_id': 'integrate',
            'final': proposal,
            'rationale': f'Invalid ccs payload ({bad_case}) for {model_name}.',
        }},
    )

    result = resp['result']
    assert result['admitted'] is False, f'Expected refusal for {bad_case}, got {result}'
    assert result.get('problems'), f'Expected non-empty refusal problems for {bad_case}'
    assert scheduler.recorded_finals(store, task_id) == []


# ===========================================================================
# CHUNK 2 — Worker Large-Artifact Publication & HTTP 500 Recovery
# ===========================================================================

def _build_large_nova_engine_map() -> str:
    """Construct a realistic >3 KB multi-line markdown + CUDA code engine map for Nova-14B-MoE."""
    header = (
        '# Nova-14B-MoE Engine Architecture & Kernel Map\n\n'
        'Target model: `Nova-14B-MoE` (40 layers, 64 routed experts, top-6 active, GQA 32/8).\n'
        'Objectives: decode throughput (`tok/s`), prefill TTFT (`ms`), peak VRAM (`MB`).\n\n'
        '```cpp\n'
        'struct nova_moe_router_params {\n'
        '    int32_t n_experts = 64;\n'
        '    int32_t n_active  = 6;\n'
        '    bool    fuse_mmvq = true;\n'
        '};\n'
        '```\n\n'
        '| Layer | Op | File | Bottleneck | Notes |\n'
        '|-------|----|------|------------|-------|\n'
    )
    rows = [
        f'| L{i:02d} | `nova_moe_ffn_gate_up` | `ggml/src/ggml-cuda/nova_router_fuse.cu:{120 + i * 7}` '
        f'| Memory-BW (Q4_K_M) | Expert dispatch + top-6 weighted sum for Nova-14B-MoE layer {i} |\n'
        for i in range(40)
    ]
    body = header + ''.join(rows)
    assert len(body.encode('utf-8')) > 3072
    return body


def test_chunk2_worker_publishes_large_engine_map_by_path_without_json_bloat(store, tmp_path, monkeypatch):
    workspace = tmp_path / 'worker-ws'
    workspace.mkdir(parents=True)
    monkeypatch.setenv('FACTORY_WORKSPACE', str(workspace))

    engine_map_text = _build_large_nova_engine_map()
    engine_map_bytes = engine_map_text.encode('utf-8')
    assert len(engine_map_bytes) > 3072

    engine_map_file = workspace / 'engine_map.md'
    engine_map_file.write_bytes(engine_map_bytes)

    # 1. Publish by relative path inside FACTORY_WORKSPACE — JSON args stay tiny (< 256 bytes).
    rel_packet = {'inputs': {'type': 'artifact', 'record': {'path': 'engine_map.md', 'media_type': 'text/markdown'}}}
    assert len(json.dumps(rel_packet)) < 256

    published = dispatch(store.scoped('t'), 't', 'evidence.publish', rel_packet)
    assert published['artifact_id']
    assert published['sha256'] == hashlib.sha256(engine_map_bytes).hexdigest()
    assert published['size'] == len(engine_map_bytes)
    assert store.artifact_bytes('t', published['artifact_id']) == engine_map_bytes

    # 2. Publish by absolute path inside FACTORY_WORKSPACE.
    abs_packet = {'inputs': {'type': 'artifact', 'record': {'path': str(engine_map_file), 'media_type': 'text/markdown'}}}
    published_abs = dispatch(store.scoped('t'), 't', 'evidence.publish', abs_packet)
    assert published_abs['sha256'] == published['sha256']
    assert store.artifact_bytes('t', published_abs['artifact_id']) == engine_map_bytes

    # 3. Path traversal outside FACTORY_WORKSPACE is refused cleanly with ScopeDenied.
    outside = tmp_path / 'outside-secret.md'
    outside.write_text('not authorized', encoding='utf-8')
    with pytest.raises(ScopeDenied, match='outside output_dir and workspace'):
        dispatch(
            store.scoped('t'),
            't',
            'evidence.publish',
            {'inputs': {'type': 'artifact', 'record': {'path': str(outside), 'media_type': 'text/markdown'}}},
        )

    # 4. Supplying both path and text is rejected cleanly with ValueError.
    with pytest.raises(ValueError, match='exactly one of path or text'):
        dispatch(
            store.scoped('t'),
            't',
            'evidence.publish',
            {'inputs': {'type': 'artifact', 'record': {'path': 'engine_map.md', 'text': 'inline'}}},
        )


def _make_http_error(status_code: int, body: str) -> openai.InternalServerError:
    request = httpx.Request('POST', 'http://127.0.0.1:18769/v1/chat/completions')
    response = httpx.Response(status_code, request=request, text=body)
    return openai.InternalServerError(body, response=response, body={'error': {'message': body}})


@pytest.mark.asyncio
@pytest.mark.parametrize('pass_as_kwarg', [False, True])
async def test_chunk2_transport_retry_model_recovers_http_500_with_single_hint(monkeypatch, pass_as_kwarg):
    monkeypatch.setenv('FACTORY_TRANSPORT_RETRY_BASE_SEC', '0')
    monkeypatch.setenv('FACTORY_TRANSPORT_MAX_RETRIES', '3')

    seen_calls: list[tuple[list[dict], float | None]] = []

    async def fake_super_invoke(self, *args, **kwargs):
        msgs = args[0] if args else kwargs['messages']
        seen_calls.append((list(msgs), kwargs.get('temperature')))
        if len(seen_calls) <= 2:
            raise _make_http_error(500, 'Failed to parse tool call')
        return {'content': 'published via path'}

    original_messages = [{'role': 'user', 'content': 'Map Nova-14B-MoE engine kernels and publish engine_map.md'}]
    from jiuwenswarm.factory import deep_agent_runtime

    model = deep_agent_runtime._TransportRetryModel.__new__(deep_agent_runtime._TransportRetryModel)

    with patch.object(deep_agent_runtime.Model, 'invoke', fake_super_invoke):
        if pass_as_kwarg:
            result = await model.invoke(messages=original_messages, temperature=0.0)
        else:
            result = await model.invoke(original_messages, temperature=0.0)

    assert result == {'content': 'published via path'}
    assert len(seen_calls) == 3
    # Caller list is never mutated.
    assert len(original_messages) == 1
    # Attempt 1: original messages, original temperature.
    assert len(seen_calls[0][0]) == 1 and seen_calls[0][1] == 0.0
    # Attempt 2: exactly one recovery hint injected, temperature nudged to 0.2.
    assert len(seen_calls[1][0]) == 2
    hint = seen_calls[1][0][-1]['content']
    assert 'FactoryToolCallRecovery' in hint
    assert 'FACTORY_WORKSPACE' in hint
    assert 'type="artifact"' in hint
    assert seen_calls[1][1] == 0.2
    # Attempt 3: still only ONE recovery hint (no duplicate hint stacking).
    assert len(seen_calls[2][0]) == 2


# ===========================================================================
# CHUNK 3 — node_check Verification Gate (empty legacy fields + artifact_id)
# ===========================================================================

def test_chunk3_node_check_accepts_empty_legacy_fields_and_published_artifact_candidate(
    store, tmp_path, monkeypatch
):
    task_id = 'chunk3-nova-check'
    prelim = _seed_inspect_task(
        store, tmp_path, monkeypatch,
        task_id=task_id, model_name='Nova-14B-MoE', objective='decode_throughput', review=True,
    )

    # Finalize inspect_engine via scheduler.finalize.
    final = draft_final(prelim)
    final['ccs'] = [{'cc': CC, 'outputs': ['engine_map'], 'checker': {'tools': []}}]
    assert scheduler.finalize(store, task_id, 'inspect_engine', final, 'Bind inspection capsule.')['admitted']

    # Step from Chunk 2: write >3 KB engine_map.md inside FACTORY_WORKSPACE and publish by path.
    workspace = tmp_path / 'chunk3-ws'
    workspace.mkdir(parents=True)
    monkeypatch.setenv('FACTORY_WORKSPACE', str(workspace))
    engine_map_bytes = _build_large_nova_engine_map().encode('utf-8')
    (workspace / 'engine_map.md').write_bytes(engine_map_bytes)

    published = dispatch(
        store.scoped(task_id),
        task_id,
        'evidence.publish',
        {'inputs': {'type': 'artifact', 'record': {'path': 'engine_map.md', 'media_type': 'text/markdown'}}},
    )
    artifact_id = published['artifact_id']

    # Publish a lightweight node observation linking the artifact.
    obs = dispatch(
        store.scoped(task_id),
        task_id,
        'evidence.publish',
        {'inputs': {
            'type': 'observation',
            'record': {
                'kind': 'engine_inspection',
                'values': {'node_id': 'inspect_engine', 'model': 'Nova-14B-MoE', 'artifact_id': artifact_id},
                'source_artifacts': [artifact_id],
            },
        }},
    )
    obs_id = obs['obs_id']

    reviewer = RoleReviewer()
    checks = NodeChecks(store, reviewer=reviewer)
    candidates = {'engine_map': {'refs': {'artifact_ids': [artifact_id], 'evidence_ids': [obs_id]}}}

    # 1. Empty legacy fields (verifier_inputs={}, checkout='', diff_path='', refs={}) must NOT trigger CheckError.
    cc_result = checks.start(
        task_id,
        'inspect_engine',
        output=f'cc:{CC}',
        checkout='',
        diff_path='',
        verifier_inputs={},
        refs={},
        candidates=candidates,
        step_claim='Published Nova-14B-MoE engine map artifact',
        background=False,
    )
    assert cc_result['passed'] is True, cc_result.get('reason')
    assert artifact_id in cc_result['subjects']['engine_map']['inputs']['refs']['artifact_ids']

    # 2. Whole-node verdict also accepts verifier_inputs={} with candidates citing artifact_id.
    node_result = checks.start(
        task_id,
        'inspect_engine',
        output='node',
        verifier_inputs={},
        candidates=candidates,
        background=False,
    )
    assert node_result['passed'] is True, node_result.get('reason')

    # 3. Non-empty legacy verifier_inputs alongside ccs spec MUST still be rejected with CheckError.
    with pytest.raises(CheckError, match='keyed by output name in candidates'):
        checks.start(
            task_id,
            'inspect_engine',
            output=f'cc:{CC}',
            verifier_inputs={'unexpected': 1},
            candidates=candidates,
            step_claim='Should reject non-empty legacy verifier_inputs',
            background=False,
        )


def test_chunk3_node_check_dispatch_accepts_empty_verifier_inputs_for_deterministic_node(
    store, tmp_path, monkeypatch
):
    """Also verify api.dispatch('node_check.start') end-to-end with verifier_inputs={}."""
    task_id = 'chunk3-dispatch-det'
    prelim = _seed_inspect_task(
        store, tmp_path, monkeypatch,
        task_id=task_id, model_name='Nova-14B-MoE', objective='memory_vram', review=True,
    )
    final = draft_final(prelim)
    final['ccs'] = [{'cc': CC, 'outputs': ['engine_map'], 'checker': {'tools': []}}]
    assert scheduler.finalize(store, task_id, 'inspect_engine', final, 'Bind inspect capsule.')['admitted']

    workspace = tmp_path / 'chunk3-det-ws'
    workspace.mkdir(parents=True)
    monkeypatch.setenv('FACTORY_WORKSPACE', str(workspace))
    (workspace / 'engine_map.md').write_bytes(_build_large_nova_engine_map().encode('utf-8'))

    published = dispatch(
        store.scoped(task_id),
        task_id,
        'evidence.publish',
        {'inputs': {'type': 'artifact', 'record': {'path': 'engine_map.md', 'media_type': 'text/markdown'}}},
    )
    artifact_id = published['artifact_id']
    obs = dispatch(
        store.scoped(task_id),
        task_id,
        'evidence.publish',
        {'inputs': {
            'type': 'observation',
            'record': {
                'kind': 'engine_inspection',
                'values': {'node_id': 'inspect_engine', 'model': 'Nova-14B-MoE', 'artifact_id': artifact_id},
                'source_artifacts': [artifact_id],
            },
        }},
    )

    # Inject RoleReviewer and synchronous execution into NodeChecks for offline dispatch testing.
    orig_init = NodeChecks.__init__
    orig_start = NodeChecks.start

    def patched_init(self, host, *args, **kwargs):
        kwargs.setdefault('reviewer', RoleReviewer())
        return orig_init(self, host, *args, **kwargs)

    def sync_start(self, *args, **kwargs):
        kwargs['background'] = False
        return orig_start(self, *args, **kwargs)

    with patch.object(NodeChecks, '__init__', patched_init), patch.object(NodeChecks, 'start', sync_start):
        res = dispatch(
            store.scoped(task_id),
            task_id,
            'node_check.start',
            {'inputs': {
                'node_id': 'inspect_engine',
                'output': f'cc:{CC}',
                'verifier_inputs': {},
                'candidates': {'engine_map': {'refs': {'artifact_ids': [artifact_id], 'evidence_ids': [obs['obs_id']]}}},
                'step_claim': 'Published Nova-14B-MoE engine map',
            }},
        )
    assert res['passed'] is True, res.get('reason')


# ===========================================================================
# CHUNK 4 — combine_cdr Host-Direct Expansion (C×R and C×D×R on Nova-14B-MoE)
# ===========================================================================

def _git(repo: Path, *args: str) -> bytes:
    proc = subprocess.run(
        [
            'git', '-C', str(repo),
            '-c', 'user.name=Nova Test',
            '-c', 'user.email=nova@localhost',
            '-c', 'commit.gpgSign=false',
            *args,
        ],
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _init_nova_repo(tmp_path: Path) -> tuple[Path, str, tuple[bytes, str], tuple[bytes, str]]:
    """Create a real synthetic Nova-14B-MoE git repo with two disjoint sealed C patches."""
    repo = tmp_path / 'nova-engine'
    repo.mkdir(parents=True)
    (repo / 'ggml' / 'src' / 'ggml-cuda').mkdir(parents=True)
    (repo / 'src' / 'models').mkdir(parents=True)

    (repo / 'ggml' / 'src' / 'ggml-cuda' / 'nova_router_fuse.cu').write_text(
        '// Nova-14B-MoE CUDA router kernel\nint nova_router_fuse() { return 0; }\n',
        encoding='utf-8',
    )
    (repo / 'src' / 'models' / 'nova_moe.cpp').write_text(
        '// Nova-14B-MoE graph builder\nint nova_moe_build_graph() { return 0; }\n',
        encoding='utf-8',
    )
    (repo / 'src' / 'llama-kv-nova.cpp').write_text(
        '// Nova-14B-MoE KV residency helper\nint nova_kv_slots() { return 64; }\n',
        encoding='utf-8',
    )

    _git(repo, 'init')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '-m', 'base: Nova-14B-MoE stock engine')
    base_commit = _git(repo, 'rev-parse', 'HEAD').decode().strip()

    # Patch 1: C_nova_router_fuse
    _git(repo, 'checkout', '-b', 'lane-router', base_commit)
    (repo / 'ggml' / 'src' / 'ggml-cuda' / 'nova_router_fuse.cu').write_text(
        '// Nova-14B-MoE CUDA router kernel\nint nova_router_fuse() { return 42; /* fused top-6 */ }\n',
        encoding='utf-8',
    )
    _git(repo, 'commit', '-am', 'feat(nova): fuse top-6 MoE router kernel')
    patch1 = _git(repo, 'format-patch', '--stdout', f'{base_commit}..HEAD')
    sha1 = hashlib.sha256(patch1).hexdigest()

    # Patch 2: C_nova_moe_graph (disjoint file)
    _git(repo, 'checkout', '-b', 'lane-graph', base_commit)
    (repo / 'src' / 'models' / 'nova_moe.cpp').write_text(
        '// Nova-14B-MoE graph builder\nint nova_moe_build_graph() { return 99; /* fused norm+gate */ }\n',
        encoding='utf-8',
    )
    _git(repo, 'commit', '-am', 'feat(nova): fuse Nova-14B-MoE norm and gate graph')
    patch2 = _git(repo, 'format-patch', '--stdout', f'{base_commit}..HEAD')
    sha2 = hashlib.sha256(patch2).hexdigest()

    _git(repo, 'checkout', '--detach', base_commit)
    return repo, base_commit, (patch1, sha1), (patch2, sha2)


def _nova_c_slots(patch1_pair: tuple[bytes, str], patch2_pair: tuple[bytes, str]) -> list[SlotSpec]:
    patch1, sha1 = patch1_pair
    patch2, sha2 = patch2_pair
    return [
        SlotSpec(
            name='C_nova_router_fuse',
            dimension='C',
            owned_paths=('ggml/src/ggml-cuda/nova_router_fuse.cu',),
            options=(
                SlotOption(name='stock'),
                SlotOption(
                    name='router_top6_fuse',
                    patch=patch1,
                    patch_sha256=sha1,
                    cdr_traits=('C:C1.fused_router',),
                ),
            ),
        ),
        SlotSpec(
            name='C_nova_moe_graph',
            dimension='C',
            owned_paths=('src/models/nova_moe.cpp',),
            options=(
                SlotOption(name='stock'),
                SlotOption(
                    name='norm_gate_fuse',
                    patch=patch2,
                    patch_sha256=sha2,
                    cdr_traits=('C:C2.fused_graph',),
                ),
            ),
        ),
    ]


def test_chunk4_combine_cdr_cxr_zero_quant_changes_for_nova_14b_moe(store, tmp_path):
    """Verify C×R expansion (0 quant changes) on synthetic Nova-14B-MoE with zero Granite hardcoding."""
    repo, base_commit, p1, p2 = _init_nova_repo(tmp_path)
    c_slots = _nova_c_slots(p1, p2)
    d_stock_only = SlotSpec(name='D_nova_data', dimension='D', owned_paths=(), options=(SlotOption(name='stock'),))
    r_slot = SlotSpec(
        name='R_nova_runtime',
        dimension='R',
        owned_paths=(),
        options=(
            SlotOption(name='stock'),
            SlotOption(name='cuda_graph', env_flags={'GGML_CUDA_GRAPH_OPT': '1'}, cdr_traits=('cuda_graph',)),
            SlotOption(name='flash_attn', launch_flags={'-fa': 'on'}, cdr_traits=('flash_attn',)),
            SlotOption(
                name='graph_fa_ub512',
                launch_flags={'-fa': 'on', '-ub': '512'},
                env_flags={'GGML_CUDA_GRAPH_OPT': '1'},
                cdr_traits=('cuda_graph', 'flash_attn'),
            ),
        ),
    )

    wave_dir = tmp_path / 'wave-nova-cxr'
    result = scheduler_direct.try_direct_combine_cdr(
        store,
        't',
        {'node_id': 'combine_cdr', 'kind': 'merge', 'depends_on': []},
        wave_dir=wave_dir,
        base_repo=repo,
        base_ref=base_commit,
        data_slot=d_stock_only,
        runtime_slot=r_slot,
        sealed_slots=c_slots,
        deliveries_budget=16,
        target_profile='bluezone-sm89',
    )

    assert result['mode'] == 'direct_combine_cdr'
    assert result['patch_count'] == 2
    assert result['raw_total'] == 2 * 2 * 1 * 4  # C(2×2) × D(1) × R(4) = 16
    assert 0 < result['selected_count'] <= 16
    # Compile-once deduplication: at most 4 unique C-patch source trees across all R flags.
    assert 1 <= result['unique_builds'] <= 4

    report_text = Path(result['report_path']).read_text(encoding='utf-8')
    heatmap_text = Path(result['heatmap_path']).read_text(encoding='utf-8')
    manifest_text = Path(result['manifest_path']).read_text(encoding='utf-8')

    # Zero Granite hardcoding in any persisted artifact.
    for text in (report_text, heatmap_text, manifest_text):
        assert 'granite' not in text.lower()

    manifest = json.loads(manifest_text)
    assert manifest['unique_count'] == result['unique_builds']
    assert all(src['ok'] is True and src['commit'] and src['tree'] for src in manifest['sources'].values())

    # Verify the composed worktree with both C patches actually has both Nova-14B-MoE edits applied.
    combined_seen = False
    for src in manifest['sources'].values():
        wt = Path(src['worktree_dir'])
        router_src = (wt / 'ggml' / 'src' / 'ggml-cuda' / 'nova_router_fuse.cu').read_text(encoding='utf-8')
        graph_src = (wt / 'src' / 'models' / 'nova_moe.cpp').read_text(encoding='utf-8')
        if 'fused top-6' in router_src and 'fused norm+gate' in graph_src:
            combined_seen = True
    assert combined_seen, 'Expected at least one composed worktree containing both Nova-14B-MoE C patches'

    # All C×R combos (0 quant changes) remain bit_exact.
    all_slots = (*c_slots, d_stock_only, r_slot)
    for combo in plan_exploration_batch(all_slots, phase='main_effects'):
        assert effective_gate_policy(combo) == 'bit_exact'


def test_chunk4_combine_cdr_cxdr_with_quant_and_memory_options_for_nova_14b_moe(store, tmp_path):
    """Verify C×D×R expansion (with quant + memory D options) on synthetic Nova-14B-MoE."""
    repo, base_commit, p1, p2 = _init_nova_repo(tmp_path)
    c_slots = _nova_c_slots(p1, p2)
    d_slot = SlotSpec(
        name='D_nova_kv_quant',
        dimension='D',
        owned_paths=(),
        options=(
            SlotOption(name='stock'),
            SlotOption(
                name='kv_q8_0',
                launch_flags={'-ctk': 'q8_0', '-ctv': 'q8_0'},
                cdr_traits=('D:D5.quantized',),
            ),
            SlotOption(
                name='kv_no_repack',
                env_flags={'NOVA_KV_NO_REPACK': '1'},
                cdr_traits=('D:D2.no_repack',),
            ),
        ),
    )
    r_slot = SlotSpec(
        name='R_nova_runtime',
        dimension='R',
        owned_paths=(),
        options=(
            SlotOption(name='stock'),
            SlotOption(name='cuda_graph', env_flags={'GGML_CUDA_GRAPH_OPT': '1'}, cdr_traits=('cuda_graph',)),
            SlotOption(name='flash_attn', launch_flags={'-fa': 'on'}, cdr_traits=('flash_attn',)),
            SlotOption(
                name='prefill_ub1024',
                launch_flags={'-fa': 'on', '-ub': '1024'},
                cdr_traits=('flash_attn',),
            ),
        ),
    )

    wave_dir = tmp_path / 'wave-nova-cxdr'
    result = scheduler_direct.try_direct_combine_cdr(
        store,
        't',
        {'node_id': 'combine_cdr', 'kind': 'merge', 'depends_on': []},
        wave_dir=wave_dir,
        base_repo=repo,
        base_ref=base_commit,
        sealed_slots=[*c_slots, d_slot, r_slot],
        deliveries_budget=12,
        target_profile='bluezone-sm89',
    )

    assert result['mode'] == 'direct_combine_cdr'
    assert result['patch_count'] == 2
    assert result['raw_total'] == 2 * 2 * 3 * 4  # C(2×2) × D(3) × R(4) = 48
    assert 0 < result['selected_count'] <= 12
    assert 1 <= result['unique_builds'] <= 4  # Compile-once dedup never multiplies builds by D×R flags

    report = json.loads(Path(result['report_path']).read_text(encoding='utf-8'))
    assert 'granite' not in json.dumps(report).lower()
    # Selected matrix rows carry choices across C, D, and R dimensions.
    assert report['matrix']
    for row in report['matrix']:
        assert {'C_nova_router_fuse', 'C_nova_moe_graph', 'D_nova_kv_quant', 'R_nova_runtime'} <= set(row['choices'])

    # Gate policy elevates automatically for quantized D option while staying bit_exact for non-quant D option.
    quant_combo = VariantCombo((
        (c_slots[0], c_slots[0].options[1]),
        (c_slots[1], c_slots[1].options[0]),
        (d_slot, d_slot.options[1]),  # kv_q8_0 (D:D5.quantized)
        (r_slot, r_slot.options[1]),
    ))
    exact_combo = VariantCombo((
        (c_slots[0], c_slots[0].options[1]),
        (c_slots[1], c_slots[1].options[0]),
        (d_slot, d_slot.options[2]),  # kv_no_repack (D:D2.no_repack)
        (r_slot, r_slot.options[1]),
    ))
    assert validate_combo_traits(quant_combo) == (True, [])
    assert validate_combo_traits(exact_combo) == (True, [])
    assert effective_gate_policy(quant_combo) == 'quality_non_inferiority'
    assert effective_gate_policy(exact_combo) == 'bit_exact'


def test_source_read_prerequisites_survive_paging_without_granting_writes():
    from jiuwenswarm.factory.agent_runtime import _scheduler_model_brief
    from jiuwenswarm.factory.scheduler_brief import _fit, _source_access

    task = dict(constraints=dict(local_commits=True), allowed_effects=['workspace.write', 'workspace.read', 'process.exec'])
    node = dict(kind='inspect', authority_ceiling=dict(workspace='read', effects=['workspace.read', 'process.exec']))
    catalog = {'factory.source_workbench': dict(capabilities=['inspect', 'read', 'edit'],
                                              capability_roles=dict(inspect='actor', read='actor', edit='actor'))}
    access = _source_access(task, node, catalog, False)
    brief = _fit(dict(draft_final=node, source_access=access, extra='x' * 9000), 7800)
    packet = _scheduler_model_brief({'outputs': {'brief': brief}}, 'r')['brief']
    assert packet['source_access']['node_source_reads'] == ['inspect', 'read']
    assert packet['draft_final']['authority_ceiling']['workspace'] == 'read'
    task['allowed_effects'].remove('workspace.write')
    assert not _source_access(task, node, catalog, False)['node_source_reads']
    node['work'] = dict(eligible_ccs=['factory.engine_inspector'])
    assert _source_access(task, node, catalog, False) is None


def test_binding_only_granite_preserves_planner_text_in_preview_and_admission(store, tmp_path, monkeypatch):
    tid = 'granite-replay'
    criterion = ('[description_status] Engine ontology description is stale (stored description is at 9048bad8, '
                 'pinned is cae06799); verify source file anchors, symbols, and call paths directly against '
                 'pinned commit cae06799b.')
    prelim = _seed_inspect_task(store, tmp_path, monkeypatch, task_id=tid, model_name='Granite',
                                objective='decode', criterion=criterion)
    monkeypatch.setenv('FACTORY_AGENT_ROLE', 'scheduler')
    monkeypatch.setenv('FACTORY_SCHEDULER_PREVIEW', '1')

    def propose(final):
        return dispatch(store.scoped(tid), tid, 'scheduler.propose', {'inputs': {
            'node_id': 'inspect_engine', 'final': final, 'rationale': 'Bind inspection to the catalog capsule.'
        }})['result']

    binding = {'ccs': prelim['ccs']}
    assert propose(binding)['validated']
    assert not scheduler.recorded_finals(store, tid)
    assert not propose({'ccs': [{'cc': 'unknown.id', 'outputs': ['engine_map'], 'checker': {'tools': []}}]})['validated']
    # The old model copied an eight-character prefix. Explicit contract edits still get checked.
    full = draft_final(prelim)
    full['outputs'][0]['criteria'] = [criterion.replace('cae06799b.', 'cae06799.')]
    assert not propose(full)['validated']
    monkeypatch.delenv('FACTORY_SCHEDULER_PREVIEW')
    turn = scheduler.issue_turn(store, tid, 'inspect_engine', 1, deadline_s=60)
    monkeypatch.setenv('FACTORY_SCHEDULER_TURN', turn['token'])
    assert propose(binding)['admitted']
    assert scheduler.recorded_finals(store, tid)[0]['final'] == draft_final(prelim)
