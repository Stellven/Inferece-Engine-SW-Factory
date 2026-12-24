"""Seeded negative-control tests for #595 (Actor window/query/usage rail) and #600 (roofline calibration)."""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from jiuwenswarm.factory import (
    campaign_advisor,
    cdr_pipeline,
    perf_predictor,
    variant_matrix,
)
from jiuwenswarm.factory.rsi_predictor_bridge import CandidateScore, DefaultRooflinePredictor
from jiuwenswarm.factory.store import Store
from jiuwenswarm.factory.variant_matrix import SlotOption, SlotSpec, VariantCombo


def _load_deep_agent_runtime(monkeypatch):
    """Import `deep_agent_runtime` against real `openjiuwen` when installed, or a faithful local stub."""
    if importlib.util.find_spec('openjiuwen') is not None:
        return importlib.import_module('jiuwenswarm.factory.deep_agent_runtime')

    # Install a minimal, faithful in-memory `openjiuwen` package solely for this test
    # when running in a lightweight Windows host env without `openjiuwen` installed.
    class _Model:
        def __init__(self, *, model_client_config=None, model_config=None):
            self.model_client_config = model_client_config
            self.model_config = model_config

        async def invoke(self, *args, **kwargs):
            return SimpleNamespace(content='', usage_metadata=None)

    class _ModelClientConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _ModelRequestConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _AgentCard:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _DeepAgentRail:
        def __init__(self):
            pass

    class _AgentCallbackContext:
        def __init__(self, inputs=None, outputs=None):
            self.inputs = inputs
            self.outputs = outputs

    class _ToolResultWindowProcessorConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class ContextProcessorRail(_DeepAgentRail):
        def __init__(self, *, preset=False, processors=()):
            super().__init__()
            self.preset = preset
            self.processors = processors

    class _DeepAgent:
        def __init__(self, model, **kwargs):
            self.model = model
            self.kwargs = kwargs
            self.rails = list(kwargs.get('rails') or ())

        async def invoke(self, payload):
            return {'result_type': 'answer', 'output': payload.get('query', '')}

    def _create_deep_agent(model, **kwargs):
        return _DeepAgent(model, **kwargs)

    modules: dict[str, ModuleType] = {}

    def _mod(name: str, **attrs) -> ModuleType:
        m = ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        modules[name] = m
        return m

    class _BaseMessage:
        def __init__(self, *, role: str = 'user', content: str = ''):
            self.role = role
            self.content = content

    class _SystemMessage(_BaseMessage):
        def __init__(self, content: str = ''):
            super().__init__(role='system', content=content)

    _mod('openjiuwen')
    _mod('openjiuwen.core')
    _mod('openjiuwen.core.foundation')
    _mod(
        'openjiuwen.core.foundation.llm',
        Model=_Model,
        ModelClientConfig=_ModelClientConfig,
        ModelRequestConfig=_ModelRequestConfig,
    )
    _mod('openjiuwen.core.foundation.llm.schema')
    _mod('openjiuwen.core.foundation.llm.schema.message', BaseMessage=_BaseMessage, SystemMessage=_SystemMessage)
    _mod('openjiuwen.core.single_agent', AgentCard=_AgentCard)
    _mod('openjiuwen.core.context_engine', ToolResultWindowProcessorConfig=_ToolResultWindowProcessorConfig)
    _mod('openjiuwen.harness', create_deep_agent=_create_deep_agent)
    _mod('openjiuwen.harness.deep_agent', DeepAgent=_DeepAgent)
    _mod('openjiuwen.harness.rails')
    _mod('openjiuwen.harness.rails.base', AgentCallbackContext=_AgentCallbackContext, DeepAgentRail=_DeepAgentRail)
    _mod('openjiuwen.harness.rails.context_engineer', ContextProcessorRail=ContextProcessorRail)

    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, 'jiuwenswarm.factory.deep_agent_runtime', raising=False)
    return importlib.import_module('jiuwenswarm.factory.deep_agent_runtime')


def _extract_window_config(rails, agent=None):
    for rail in rails:
        if type(rail).__name__ == 'ContextProcessorRail':
            procs = getattr(rail, 'processors', None)
            if isinstance(procs, tuple) and len(procs) == 2 and procs[0] == 'ToolResultWindowProcessor':
                return procs[1]
            if isinstance(procs, (list, tuple)):
                for item in procs:
                    if isinstance(item, tuple) and len(item) == 2 and item[0] == 'ToolResultWindowProcessor':
                        return item[1]
            if agent is not None and hasattr(rail, 'init'):
                rail.init(agent)
                react_agent = getattr(agent, 'react_agent', None)
                cfg = getattr(react_agent, '_config', None)
                ctx_procs = getattr(cfg, 'context_processors', None)
                if ctx_procs:
                    return dict(ctx_procs).get('ToolResultWindowProcessor')
    return None


# ---------------------------------------------------------------------------
# 1. Actor Tool Window, Delta-Session Safety, Initial Query Compaction & Usage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('role', ['actor', 'scheduler'])
@pytest.mark.parametrize('max_bytes,expected_min_offload', [
    (8192, 8193),
    (4096, 8193),
    (2048, 8193),
    (1024, 8193),
])
def test_tool_result_window_in_memory_trim_covers_actor_tools(
    monkeypatch, role, max_bytes, expected_min_offload,
):
    """Negative control: openjiuwen ToolResultWindowProcessor trims in memory to 480 chars
    ONLY when len(content) < min_offload_chars; keep min_offload_chars > compaction_rail.max_output_bytes
    so receipts never hit workspace offload, while covering all Actor CC tools with keep_last_k=4."""
    dar = _load_deep_agent_runtime(monkeypatch)
    monkeypatch.delenv('FACTORY_AGY_DELTA_SESSIONS', raising=False)

    agent, rails = dar.build_factory_deep_agent(
        role=role,
        api_key='unused',
        base_url='http://127.0.0.1:18766/v1',
        model_name='test-model',
        system_prompt='test',
        max_tool_output_bytes=max_bytes,
    )
    compaction_rail = next(r for r in rails if type(r).__name__ == 'FactoryReceiptCompactionRail')
    window = _extract_window_config(rails, agent=agent)
    assert window is not None, 'ToolResultWindowProcessor must be mounted when delta sessions are disabled'
    assert window.min_offload_chars == expected_min_offload
    assert window.min_offload_chars > compaction_rail.max_output_bytes
    assert window.keep_last_k == 4
    assert window.small_result_trim_size == 480
    expected_tools = {
        'cc_call', 'cc_describe', 'cc_source_find', 'cc_source_recheck_ranges',
        'cc_read_receipt', 'cc_list',
        'cc_material', 'cc_source_edit', 'cc_source_apply_input', 'cc_artifact',
    }
    assert expected_tools <= set(window.tool_names)


@pytest.mark.parametrize('env_val', ['1', 'true', 'yes', ' True ', 'YES'])
def test_delta_sessions_env_disables_tool_result_window_only_on_agy_route_or_explicit_flag(monkeypatch, env_val):
    """P0 #2 negative control:
    - Codex / Gemini routes MUST KEEP ToolResultWindowProcessor even when FACTORY_AGY_DELTA_SESSIONS is set.
    - AGY routes (model_name='agy/...' or FACTORY_PINNED_PROVIDER='agy') opt out when FACTORY_AGY_DELTA_SESSIONS is set.
    - Explicit delta_sessions_active=True/False overrides env detection cleanly.
    """
    dar = _load_deep_agent_runtime(monkeypatch)
    monkeypatch.setenv('FACTORY_AGY_DELTA_SESSIONS', env_val)
    monkeypatch.delenv('FACTORY_PINNED_PROVIDER', raising=False)

    # 1. Codex / Gemini routes MUST keep compaction even with FACTORY_AGY_DELTA_SESSIONS enabled!
    for model_name in ('gpt-5.4', 'gemini-2.5-pro', 'test-model'):
        for role in ('actor', 'scheduler'):
            agent, rails = dar.build_factory_deep_agent(
                role=role,
                api_key='unused',
                base_url='http://127.0.0.1:18766/v1',
                model_name=model_name,
                system_prompt='test',
            )
            assert _extract_window_config(rails, agent=agent) is not None, (
                f'Non-AGY route {model_name!r} lost ToolResultWindowProcessor under FACTORY_AGY_DELTA_SESSIONS={env_val!r}'
            )

    # 2. AGY model prefix opts into delta sessions when FACTORY_AGY_DELTA_SESSIONS is enabled.
    for role in ('actor', 'scheduler'):
        agent, rails = dar.build_factory_deep_agent(
            role=role,
            api_key='unused',
            base_url='http://127.0.0.1:18766/v1',
            model_name='agy/gemini-3-pro',
            system_prompt='test',
        )
        assert _extract_window_config(rails, agent=agent) is None

    # 3. FACTORY_PINNED_PROVIDER=agy also opts into delta sessions, while explicit False keeps compaction.
    monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
    agent_agy, rails_agy = dar.build_factory_deep_agent(
        role='actor',
        api_key='unused',
        base_url='http://127.0.0.1:18766/v1',
        model_name='gemini-3-pro',
        system_prompt='test',
    )
    assert _extract_window_config(rails_agy, agent=agent_agy) is None

    agent_force_window, rails_force_window = dar.build_factory_deep_agent(
        role='actor',
        api_key='unused',
        base_url='http://127.0.0.1:18766/v1',
        model_name='agy/gemini-3-pro',
        system_prompt='test',
        delta_sessions_active=False,
    )
    assert _extract_window_config(rails_force_window, agent=agent_force_window) is not None

    monkeypatch.delenv('FACTORY_PINNED_PROVIDER', raising=False)
    monkeypatch.delenv('FACTORY_AGY_DELTA_SESSIONS', raising=False)
    agent_force_delta, rails_force_delta = dar.build_factory_deep_agent(
        role='actor',
        api_key='unused',
        base_url='http://127.0.0.1:18766/v1',
        model_name='gpt-5.4',
        system_prompt='test',
        delta_sessions_active=True,
    )
    assert _extract_window_config(rails_force_delta, agent=agent_force_delta) is None


def test_decision_wrap_up_rail_appends_system_message_not_raw_dict_for_base_messages(monkeypatch):
    """P0 #1 negative control: when ctx.inputs.messages contains non-dict BaseMessage objects,
    FactoryDecisionWrapUpRail MUST append SystemMessage (not a raw dict) for both soft and final nudges."""
    dar = _load_deep_agent_runtime(monkeypatch)
    from openjiuwen.core.foundation.llm.schema.message import SystemMessage

    rail = dar.FactoryDecisionWrapUpRail(role='actor', soft_budget=4)
    msgs = [SimpleNamespace(role='user', content='Complete inspect_engine')]
    ctx = SimpleNamespace(inputs=SimpleNamespace(messages=msgs))

    asyncio.run(rail.before_model_call(ctx))  # call 1 (remaining 3)
    assert len(msgs) == 1
    asyncio.run(rail.before_model_call(ctx))  # call 2 (remaining 2 -> soft wrap-up nudge)
    assert rail.wrap_up_injected
    assert len(msgs) == 2
    assert isinstance(msgs[-1], SystemMessage) and not isinstance(msgs[-1], dict)
    assert 'FactoryDecisionWrapUpRail' in msgs[-1].content

    for _ in range(4):
        asyncio.run(rail.before_model_call(ctx))  # calls 3..6 -> remaining -2 triggers final nudge
    assert rail.final_nudge_injected
    assert len(msgs) == 3
    assert isinstance(msgs[-1], SystemMessage) and not isinstance(msgs[-1], dict)
    assert 'CRITICAL' in msgs[-1].content


def test_actor_initial_query_compacts_oversized_payload_preserving_priority_fields(monkeypatch):
    """Negative control: oversized Actor initial query must be compacted to <=32768 bytes while preserving
    priority fields; normal-sized Actor payloads remain untouched."""
    dar = _load_deep_agent_runtime(monkeypatch)
    seen_queries: list[str] = []

    class _CaptureAgent:
        async def invoke(self, payload):
            seen_queries.append(payload['query'])
            return {'result_type': 'answer', 'output': 'ok'}

    def _fake_build(**kwargs):
        return _CaptureAgent(), []

    monkeypatch.setattr(dar, 'build_factory_deep_agent', _fake_build)

    # 1. Oversized 110 KB Actor payload -> compacted to <= 32768 bytes with all priority fields intact.
    oversized_obj = {
        '_receipt_ref': {'tool_call_id': 'rcpt-1'},
        'receipt_id': 'rcpt-1',
        'artifact_id': 'art-42',
        'evidence_id': 'ev-99',
        'verdict': 'fail',
        'error': 'missing kernel activation marker',
        'node_id': 'integrate_compute_1',
        'workspace': '/tmp/worktree/integrate_compute_1',
        'instructions': 'Apply the minimal patch and run node_check.',
        'objective': 'Speed up Granite decode on RTX 4080 SUPER.',
        'callable_tools': ['cc_call', 'cc_source_find', 'cc_source_edit'],
        'huge_unrelated_log': 'Z' * 110_000,
    }
    oversized_query = json.dumps(oversized_obj)
    assert len(oversized_query.encode('utf-8')) > 100_000

    asyncio.run(dar.invoke_factory_deep_agent(
        role='actor',
        api_key='unused',
        base_url='http://127.0.0.1:18766/v1',
        model_name='test-model',
        system_prompt='actor',
        query=oversized_query,
        session_id='sess-1',
    ))
    compacted_query = seen_queries[-1]
    assert len(compacted_query.encode('utf-8')) <= 32768
    parsed = json.loads(compacted_query)
    assert parsed['_compacted'] is True
    for key in (
        '_receipt_ref', 'receipt_id', 'artifact_id', 'evidence_id',
        'verdict', 'error', 'node_id', 'workspace', 'instructions',
        'objective', 'callable_tools',
    ):
        assert parsed.get(key) == oversized_obj[key], f'Priority field {key!r} lost during Actor query compaction'

    # 2. Normal-sized 18 KB Actor payload (< 32768) -> untouched!
    normal_query = json.dumps({'node_id': 'n1', 'workspace': '/tmp/wt', 'body': 'A' * 18_000})
    asyncio.run(dar.invoke_factory_deep_agent(
        role='actor',
        api_key='unused',
        base_url='http://127.0.0.1:18766/v1',
        model_name='test-model',
        system_prompt='actor',
        query=normal_query,
        session_id='sess-2',
    ))
    assert seen_queries[-1] == normal_query


def test_usage_capture_rail_normalizes_openai_and_codex_keys_and_attaches_to_result(monkeypatch):
    """Negative control: FactoryUsageCaptureRail accumulates normalized usage from OpenAI Chat Completions
    and Codex schemas and invoke_factory_deep_agent attaches result['usage'] when non-empty."""
    dar = _load_deep_agent_runtime(monkeypatch)
    rail = dar.FactoryUsageCaptureRail()
    assert rail.summary() == {}

    class _PydanticLikeUsage:
        def model_dump(self):
            return {
                'prompt_tokens': 1200,
                'completion_tokens': 300,
                'total_tokens': 1500,
                'prompt_tokens_details': {'cached_tokens': 800},
            }

    # Call 1: OpenAI Chat Completions via response.usage_metadata.model_dump()
    ctx1 = SimpleNamespace(inputs=SimpleNamespace(response=SimpleNamespace(usage_metadata=_PydanticLikeUsage())))
    asyncio.run(rail.after_model_call(ctx1))

    # Call 2: Codex keys via response.usage dict (without total_tokens -> computed from input + output)
    ctx2 = SimpleNamespace(inputs=SimpleNamespace(response=SimpleNamespace(usage={
        'input_tokens': 500,
        'output_tokens': 100,
        'cached_input_tokens': 200,
    })))
    asyncio.run(rail.after_model_call(ctx2))

    # Call 3: Missing usage -> ignored (no corruption)
    ctx3 = SimpleNamespace(inputs=SimpleNamespace(response=SimpleNamespace(usage_metadata=None)))
    asyncio.run(rail.after_model_call(ctx3))

    assert rail.summary() == {
        'input_tokens': 1700,
        'output_tokens': 400,
        'cached_input_tokens': 1000,
        'total_tokens': 2100,
    }

    # Verify invoke_factory_deep_agent attaches usage when non-empty and omits when empty.
    def _build_with_emissions(emissions):
        usage_rail = dar.FactoryUsageCaptureRail()

        class _Agent:
            async def invoke(self, _payload):
                for raw in emissions:
                    await usage_rail.after_model_call(
                        SimpleNamespace(inputs=SimpleNamespace(response=SimpleNamespace(usage=raw)))
                    )
                return {'result_type': 'answer', 'output': 'done'}

        return _Agent(), [usage_rail]

    monkeypatch.setattr(
        dar,
        'build_factory_deep_agent',
        lambda **kw: _build_with_emissions([
            {'prompt_tokens': 400, 'completion_tokens': 50, 'prompt_tokens_details': {'cached_tokens': 120}},
        ]),
    )
    res_with_usage = asyncio.run(dar.invoke_factory_deep_agent(
        role='actor',
        api_key='unused',
        base_url='http://127.0.0.1:18766/v1',
        model_name='test-model',
        system_prompt='actor',
        query='hello',
        session_id='sess-u1',
    ))
    assert res_with_usage['usage'] == {
        'input_tokens': 400,
        'output_tokens': 50,
        'cached_input_tokens': 120,
        'total_tokens': 450,
    }

    monkeypatch.setattr(dar, 'build_factory_deep_agent', lambda **kw: _build_with_emissions([]))
    res_no_usage = asyncio.run(dar.invoke_factory_deep_agent(
        role='actor',
        api_key='unused',
        base_url='http://127.0.0.1:18766/v1',
        model_name='test-model',
        system_prompt='actor',
        query='hello',
        session_id='sess-u2',
    ))
    assert 'usage' not in res_no_usage


# ---------------------------------------------------------------------------
# 2. Uncalibrated Roofline Predictor (`645.76` bug, cuda_graph=False, honesty)
# ---------------------------------------------------------------------------


def test_perf_predictor_defaults_cuda_graph_false_and_tags_uncalibrated_fallback(tmp_path):
    """Negative control: default Granite Q4_K_M on bluezone-sm89 must NOT assume cuda_graph=True (645.76)
    and must mark 0-sample predictions calibrated=False, diagnostic_only=True, source='uncalibrated_fallback'."""
    uncal = perf_predictor.predict_candidate(
        {'quant_family': 'Q4_K_M'},
        target_profile='bluezone-sm89',
    )
    # Without explicit cuda_graph=True, launch overhead is 1.6 ms (not 0.22 ms), yielding ~341.46 tok/s (not 645.76).
    assert uncal['predicted_decode_tok_s'] != 645.76
    assert uncal['predicted_decode_tok_s'] == pytest.approx(341.46, abs=0.05)
    assert uncal['calibrated'] is False
    assert uncal['diagnostic_only'] is True
    assert uncal['source'] == 'uncalibrated_fallback'
    assert uncal['active_params_from_metadata'] is False

    # Explicit cuda_graph=True still models CUDA-graph launch overhead.
    with_graph = perf_predictor.predict_candidate(
        {'quant_family': 'Q4_K_M', 'active_params_b': 1.0},
        target_profile='bluezone-sm89',
        cuda_graph=True,
    )
    assert with_graph['predicted_decode_tok_s'] > uncal['predicted_decode_tok_s']
    assert with_graph['active_params_from_metadata'] is True
    assert with_graph['calibrated'] is False
    assert with_graph['source'] == 'uncalibrated_fallback'

    # Real 1-sample calibration flips calibrated=True, diagnostic_only=False, source='roofline_calibrated'.
    with Store(tmp_path / 'factory') as store:
        store.create_task(dict(task_id='t-cal-bz', objective='Calibrate Bluezone', allowed_effects=[]))
        cal = perf_predictor.calibrate_predictor(
            store,
            't-cal-bz',
            'req-bz-1',
            predicted_decode_tok_s=uncal['predicted_decode_tok_s'],
            measured_decode_tok_s=296.43,
            target_profile='bluezone-sm89',
        )
        cal_pred = perf_predictor.predict_candidate(
            {'quant_family': 'Q4_K_M', 'active_params_b': 1.0},
            target_profile='bluezone-sm89',
            calibration=cal,
        )
        assert cal_pred['calibrated'] is True
        assert cal_pred['diagnostic_only'] is False
        assert cal_pred['source'] == 'roofline_calibrated'
        assert cal_pred['predicted_decode_tok_s'] < uncal['predicted_decode_tok_s']


def test_rsi_predictor_bridge_propagates_honest_calibration_and_defaults_cuda_graph_false(tmp_path):
    """Negative control: DefaultRooflinePredictor must NEVER label 0-sample static estimates 'roofline_calibrated'
    and must default cuda_graph=False unless a slot option explicitly enables it."""
    slot_d = SlotSpec('D_pack', (), (SlotOption('stock', prediction_inputs={'pack': {'quant_family': 'Q4_K_M'}}),), dimension='D')
    slot_r = SlotSpec('R_rt', (), (
        SlotOption('stock'),
        SlotOption('graph_on', prediction_inputs={'cuda_graph': True}),
    ), dimension='R')

    stock_combo = VariantCombo(((slot_d, slot_d.options[0]), (slot_r, slot_r.options[0])))
    graph_combo = VariantCombo(((slot_d, slot_d.options[0]), (slot_r, slot_r.options[1])))

    predictor = DefaultRooflinePredictor()
    stock_score = predictor.score(stock_combo, target_profile='bluezone-sm89')
    assert isinstance(stock_score, CandidateScore)
    assert stock_score.predicted_tok_s != 645.76
    assert stock_score.calibrated is False
    assert stock_score.diagnostic_only is True
    assert stock_score.source == 'uncalibrated_fallback'

    graph_score = predictor.score(graph_combo, target_profile='bluezone-sm89')
    assert graph_score.predicted_tok_s > stock_score.predicted_tok_s
    assert graph_score.calibrated is False
    assert graph_score.source == 'uncalibrated_fallback'

    with Store(tmp_path / 'factory') as store:
        store.create_task(dict(task_id='t-cal-rsi', objective='Calibrate', allowed_effects=[]))
        cal = perf_predictor.calibrate_predictor(
            store,
            't-cal-rsi',
            'req-rsi-1',
            predicted_decode_tok_s=stock_score.predicted_tok_s,
            measured_decode_tok_s=297.0,
            target_profile='bluezone-sm89',
        )
        cal_score = predictor.score(stock_combo, target_profile='bluezone-sm89', calibration=cal)
        assert cal_score.calibrated is True
        assert cal_score.diagnostic_only is False
        assert cal_score.source == 'roofline_calibrated'


def test_cdr_pipeline_propagates_calibrated_diagnostic_only_and_source_onto_report_rows(tmp_path):
    """Negative control: CDR filter reports must carry calibrated, diagnostic_only, and honest source
    on every matrix row in both run_cdr_filter_pipeline and run_cdr_selection."""
    deliveries = [
        {'id': 'w-1', 'source': {'head_tree': 'a' * 40, 'patch': {}}, 'runtime': {}},
    ]
    uncal_report = cdr_pipeline.run_cdr_filter_pipeline(
        deliveries,
        wave_id='w-uncal',
        target_profile='bluezone-sm89',
        deliveries_budget=1,
        dimension_shape={'C': 1, 'D': 1, 'R': 1},
        pack={'quant_family': 'Q4_K_M'},
    )
    row = uncal_report['matrix'][0]
    assert row['predicted_tok_s'] != 645.76
    assert row['calibrated'] is False
    assert row['diagnostic_only'] is True
    assert row['source'] == 'uncalibrated_fallback'
    assert row['prediction_source'] == 'uncalibrated_fallback'

    with Store(tmp_path / 'factory') as store:
        store.create_task(dict(task_id='t-cdr-cal', objective='Calibrate', allowed_effects=[]))
        cal = perf_predictor.calibrate_predictor(
            store,
            't-cdr-cal',
            'req-cdr-1',
            predicted_decode_tok_s=341.46,
            measured_decode_tok_s=297.0,
            target_profile='bluezone-sm89',
        )
        cal_report = cdr_pipeline.run_cdr_filter_pipeline(
            deliveries,
            wave_id='w-cal',
            target_profile='bluezone-sm89',
            deliveries_budget=1,
            dimension_shape={'C': 1, 'D': 1, 'R': 1},
            pack={'quant_family': 'Q4_K_M'},
            calibration=cal,
        )
        cal_row = cal_report['matrix'][0]
        assert cal_row['calibrated'] is True
        assert cal_row['diagnostic_only'] is False
        assert cal_row['source'] == 'roofline_calibrated'
        assert cal_row['prediction_source'] == 'roofline_calibrated'

        # Also verify run_cdr_selection propagates CandidateScore calibration honesty.
        slots = [
            SlotSpec('C_k', (), (SlotOption('stock'), SlotOption('opt1')), dimension='C'),
            SlotSpec('D_p', (), (SlotOption('stock', prediction_inputs={'pack': {'quant_family': 'Q4_K_M'}}),), dimension='D'),
        ]
        bridge = DefaultRooflinePredictor()
        _, sel_uncal, _ = cdr_pipeline.run_cdr_selection(
            slots,
            wave_id='w-sel-uncal',
            target_profile='bluezone-sm89',
            deliveries_budget=2,
            predictor=lambda c: bridge.score(c, target_profile='bluezone-sm89'),
        )
        assert all(
            r['calibrated'] is False and r['diagnostic_only'] is True and r['source'] == 'uncalibrated_fallback'
            for r in sel_uncal['matrix']
        )

        _, sel_cal, _ = cdr_pipeline.run_cdr_selection(
            slots,
            wave_id='w-sel-cal',
            target_profile='bluezone-sm89',
            deliveries_budget=2,
            predictor=lambda c: bridge.score(c, target_profile='bluezone-sm89', calibration=cal),
        )
        assert all(
            r['calibrated'] is True and r['diagnostic_only'] is False and r['source'] == 'roofline_calibrated'
            for r in sel_cal['matrix']
        )


# ---------------------------------------------------------------------------
# 3. Target-Scoped Calibration Lookups (`variant_matrix.py`, `campaign_advisor.py`)
# ---------------------------------------------------------------------------


def test_plan_exploration_batch_uses_target_scoped_calibration_not_spark_default(tmp_path, monkeypatch):
    """Negative control: plan_exploration_batch must resolve target_profile (explicit, screening_context, or task)
    and query latest_calibration(store, target_profile=...) + target hardware spec instead of defaulting to spark-gb10."""
    with Store(tmp_path / 'factory') as store:
        store.create_task(dict(task_id='t-vm', objective='Target scoped cal', allowed_effects=[]))
        perf_predictor.calibrate_predictor(
            store, 't-vm', 'req-bz', predicted_decode_tok_s=341.46, measured_decode_tok_s=295.0,
            target_profile='bluezone-sm89',
        )

        store_targets: list[str] = []
        all_targets: list[str] = []
        orig_latest = perf_predictor.latest_calibration

        def _spy_latest(s=None, *, target_profile='spark-gb10'):
            all_targets.append(target_profile)
            if s is not None:
                store_targets.append(target_profile)
            return orig_latest(s, target_profile=target_profile)

        monkeypatch.setattr(perf_predictor, 'latest_calibration', _spy_latest)

        # A 20 GB pack overflows bluezone-sm89's 16 GiB VRAM (must be pruned!), whereas on spark-gb10
        # (121.69 GiB) it would wrongly fit if target_profile were dropped.
        slots = [
            SlotSpec('pack', (), (
                SlotOption('stock', prediction_inputs={'pack': {'size_gb': 3.94, 'quant_family': 'Q4_K_M'}}),
                SlotOption('fits_bz', prediction_inputs={'pack': {'size_gb': 2.41, 'quant_family': 'Q2_K'}}),
                SlotOption('overflow_bz', prediction_inputs={'pack': {'size_gb': 20.0, 'quant_family': 'Q4_K_M'}}),
            )),
        ]

        # Case A: resolved via screening_context={'target_profile': 'bluezone-sm89'} (how scheduler.py calls it)
        store_targets.clear()
        all_targets.clear()
        batch_ctx = variant_matrix.plan_exploration_batch(
            slots, tactics_store=store, screening_context={'target_profile': 'bluezone-sm89'},
        )
        assert store_targets == ['bluezone-sm89']
        assert all_targets and all(t == 'bluezone-sm89' for t in all_targets)
        assert [c.choices['pack'] for c in batch_ctx] == ['stock', 'fits_bz']

        # Case B: resolved via task={'target': {'profile': 'bluezone-sm89'}}
        store_targets.clear()
        all_targets.clear()
        batch_task = variant_matrix.plan_exploration_batch(
            slots, tactics_store=store, task={'target': {'profile': 'bluezone-sm89'}},
        )
        assert store_targets == ['bluezone-sm89']
        assert all_targets and all(t == 'bluezone-sm89' for t in all_targets)
        assert [c.choices['pack'] for c in batch_task] == ['stock', 'fits_bz']

        # Case C: resolved via task={'constraints': {'target_profile': 'bluezone-sm89'}}
        store_targets.clear()
        all_targets.clear()
        batch_constraints = variant_matrix.plan_exploration_batch(
            slots, tactics_store=store, task={'constraints': {'target_profile': 'bluezone-sm89'}},
        )
        assert store_targets == ['bluezone-sm89']
        assert all_targets and all(t == 'bluezone-sm89' for t in all_targets)
        assert [c.choices['pack'] for c in batch_constraints] == ['stock', 'fits_bz']


def test_campaign_advisor_uses_target_scoped_calibration_not_spark_default(tmp_path):
    """Negative control: recommend_four_variant_campaign must pass target_profile into latest_calibration
    and predict_candidate so bluezone-sm89 calibration is honored instead of silently reading spark-gb10."""
    with Store(tmp_path / 'factory') as store:
        store.create_task(dict(task_id='t-ca', objective='Bluezone calibration', allowed_effects=[]))
        # Calibrate ONLY bluezone-sm89 (spark-gb10 remains at samples=0).
        perf_predictor.calibrate_predictor(
            store, 't-ca', 'req-ca-bz', predicted_decode_tok_s=341.46, measured_decode_tok_s=295.0,
            target_profile='bluezone-sm89',
        )

        # Pass target via task['constraints']['target_profile']
        campaign_bz = campaign_advisor.recommend_four_variant_campaign(
            'Optimize Granite decode on Bluezone',
            store=store,
            staged_packs=[
                {'id': 'uniform-iq2-xs', 'label': 'Granite Q4_K_M', 'size_gb': 3.94, 'quant_family': 'Q4_K_M'},
            ],
            task={'constraints': {'target_profile': 'bluezone-sm89'}},
        )
        assert all(v['prediction']['target_profile'] == 'bluezone-sm89' for v in campaign_bz['variants'])
        assert all(v['prediction']['calibrated'] is True for v in campaign_bz['variants'])
        assert all(v['prediction']['source'] == 'roofline_calibrated' for v in campaign_bz['variants'])

        # Without target_profile -> spark-gb10 (0 samples -> uncalibrated_fallback).
        campaign_sp = campaign_advisor.recommend_four_variant_campaign(
            'Optimize MiMo decode on Spark',
            store=store,
        )
        assert all(v['prediction']['target_profile'] == 'spark-gb10' for v in campaign_sp['variants'])
        assert all(v['prediction']['calibrated'] is False for v in campaign_sp['variants'])
        assert all(v['prediction']['source'] == 'uncalibrated_fallback' for v in campaign_sp['variants'])
        # Only the CUDA-graph variant enables cuda_graph=True.
        by_key = {v['key']: v['prediction'] for v in campaign_sp['variants']}
        assert by_key['v1_iq2xs_mmvq_graph']['cuda_graph'] is True
        assert by_key['v2_iq2xs_spec_mmq_few']['cuda_graph'] is False
        assert by_key['v3_mixed_iq3_cache_batch']['cuda_graph'] is False
        assert by_key['v4_mixed_mxfp4_repack_gpu']['cuda_graph'] is False


def test_target_profile_resolution_delegates_to_scheduler_contracts_when_present(monkeypatch):
    """Verify W1->W4 integration seam: when scheduler_contracts.task_target_profile is present,
    both variant_matrix and campaign_advisor delegate cleanly to it."""
    calls: list[tuple] = []

    def _fake_task_target_profile(task=None, *, explicit=None, selection_options=None, default=None):
        calls.append((task, explicit, selection_options, default))
        return explicit or 'jetson-orin'

    fake_mod = ModuleType('jiuwenswarm.factory.scheduler_contracts')
    fake_mod.task_target_profile = _fake_task_target_profile
    monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.scheduler_contracts', fake_mod)

    assert variant_matrix._resolve_target_profile({'target': 'ignored'}) == 'jetson-orin'
    assert campaign_advisor._resolve_target_profile({'target': 'ignored'}) == 'jetson-orin'
    assert len(calls) == 2
