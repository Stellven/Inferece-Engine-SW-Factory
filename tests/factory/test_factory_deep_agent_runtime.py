"""Offline tests for `jiuwenswarm.factory.deep_agent_runtime` (`openjiuwen.harness.deep_agent.DeepAgent`)."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from openjiuwen.harness.deep_agent import DeepAgent

from jiuwenswarm.factory.deep_agent_runtime import (
    FactoryDecisionWrapUpRail,
    FactoryDuplicateToolCallRail,
    FactoryReceiptCompactionRail,
    FactoryUsageCaptureRail,
    build_factory_deep_agent,
    compact_text_payload,
)


def test_build_factory_deep_agent_mounts_deep_agent_and_rails_for_all_roles():
    for role in ('scheduler', 'actor', 'checker', 'cc_factory_author'):
        agent, rails = build_factory_deep_agent(
            role=role,
            api_key='test-key',
            base_url='http://127.0.0.1:18766/v1',
            model_name='gpt-6.2-sol',
            system_prompt=f'Test {role}',
        )
        assert isinstance(agent, DeepAgent)
        rail_types = {type(r) for r in rails}
        assert FactoryReceiptCompactionRail in rail_types
        assert FactoryDuplicateToolCallRail in rail_types
        assert FactoryDecisionWrapUpRail in rail_types
        assert FactoryUsageCaptureRail in rail_types


@pytest.mark.parametrize('role', ['scheduler', 'actor'])
def test_native_window_compacts_old_parallel_results_without_extra_model_calls(role, monkeypatch):
    from openjiuwen.core.context_engine import ToolResultWindowProcessor
    from openjiuwen.core.foundation.llm import ToolMessage
    from openjiuwen.harness.rails.context_engineer import ContextProcessorRail

    monkeypatch.delenv('FACTORY_AGY_DELTA_SESSIONS', raising=False)
    agent, rails = build_factory_deep_agent(role=role, api_key='unused', base_url='http://localhost/v1',
                                          model_name='test', system_prompt='test')
    rail = next(r for r in rails if isinstance(r, ContextProcessorRail))
    rail.init(agent)
    config = dict(agent.react_agent._config.context_processors)['ToolResultWindowProcessor']
    assert config.keep_last_k == 4
    assert config.min_offload_chars == 8193
    window = ToolResultWindowProcessor(config)

    class History(list):
        def __init__(self, items=()):
            super().__init__(items)
            self.offloaded = {}

        def get_messages(self):
            return list(self)

        def set_messages(self, messages):
            self[:] = messages

        def offload_messages(self, offload_handle, messages):
            self.offloaded[offload_handle] = list(messages)

    tool_cycle = ('cc_call', 'cc_material', 'cc_source_edit', 'cc_source_apply_input', 'cc_artifact')
    messages = [
        ToolMessage(name=tool_cycle[i % len(tool_cycle)], tool_call_id=str(i), content=str(i) + 'x' * 8000)
        for i in range(12)
    ]
    history = History(messages[:9])
    _, batch = asyncio.run(window.on_add_messages(history, messages[9:]))
    visible = history + batch
    assert [m.tool_call_id for m in visible] == [m.tool_call_id for m in messages]
    assert visible[-4:] == messages[-4:]
    assert all(len(m.content) < 1000 for m in visible[:-4])
    assert not history.offloaded
    assert len(messages[0].content) == 8001


@pytest.mark.parametrize('shape', ['dict', 'list', 'string'])
def test_receipt_compaction_rail_bounds_400kb_check_packet_preserving_verdict_and_errors(shape):
    packet = {
        'ok': False,
        'state': 'failed',
        'node_id': 'inspect_engine',
        'verdict': 'fail',
        'error': 'Missing checkout evidence',
        'findings': [{'id': 'F1', 'message': 'criterion 1 unmet'}],
        'raw_stdout': 'X' * 400_000,
    }
    text = json.dumps(packet)
    result = {'dict': packet, 'list': [{'type': 'text', 'text': text}], 'string': text}[shape]
    message = SimpleNamespace(content=str(result))

    rail = FactoryReceiptCompactionRail()
    ctx = SimpleNamespace(inputs=SimpleNamespace(tool_result=result, tool_msg=message))
    asyncio.run(rail.after_tool_call(ctx))

    assert rail.compacted_count == 1
    compacted = ctx.inputs.tool_result
    assert message.content == compacted
    assert len(compacted.encode('utf-8')) <= 8192
    parsed = json.loads(compacted)
    assert parsed['_compacted'] is True
    assert parsed['node_id'] == 'inspect_engine'
    assert parsed['verdict'] == 'fail'
    assert parsed['error'] == 'Missing checkout evidence'


def test_duplicate_tool_call_rail_redirects_after_threshold():
    rail = FactoryDuplicateToolCallRail(max_repeats=3)

    async def run():
        for i in range(1, 5):
            msg = SimpleNamespace(content='orig')
            inp = SimpleNamespace(
                tool_name='cc_call',
                tool_args={'cc': 'factory.source_workbench', 'inputs': {'path': 'a.cpp'}},
                tool_result='orig',
                tool_msg=msg,
            )
            await rail.after_tool_call(SimpleNamespace(inputs=inp))
            if i <= 3:
                assert inp.tool_result == 'orig'
            else:
                assert 'FactoryDuplicateToolCallRail' in inp.tool_result
                assert 'FactoryDuplicateToolCallRail' in msg.content

    asyncio.run(run())
    assert rail.triggered_count == 1


def test_duplicate_tool_call_rail_preserves_changed_results_and_resets_on_new_turn():
    rail = FactoryDuplicateToolCallRail(max_repeats=2)

    async def call(result):
        msg = SimpleNamespace(content=result)
        inputs = SimpleNamespace(tool_name='status', tool_args={'id': 'job'}, tool_result=result, tool_msg=msg)
        await rail.after_tool_call(SimpleNamespace(inputs=inputs))
        assert msg.content == inputs.tool_result
        return msg.content

    async def run():
        for _ in range(2):
            assert await call('pending') == 'pending'
        assert 'FactoryDuplicateToolCallRail' in await call('pending')
        for _ in range(2):
            assert await call('finished') == 'finished'
        await rail.before_invoke(SimpleNamespace())
        assert await call('finished') == 'finished'

    asyncio.run(run())


def test_compact_text_payload_counts_escaped_multibyte_preview():
    text = '多"\\\n' * 10_000
    digest = compact_text_payload(text, receipt_ref='fixture')
    assert len(digest.encode('utf-8')) <= 8192
    parsed = json.loads(digest)
    assert parsed['_receipt_ref'] == {'tool_call_id': 'fixture'}
    assert parsed['preview'].startswith(text[:10])


def test_decision_wrap_up_rail_injects_nudge_before_hard_budget():
    rail = FactoryDecisionWrapUpRail(role='scheduler', soft_budget=4)
    msgs = [{'role': 'user', 'content': 'Decide on inspect_engine'}]
    ctx = SimpleNamespace(inputs=SimpleNamespace(messages=msgs))

    asyncio.run(rail.before_model_call(ctx))  # call 1 (remaining 3)
    assert not rail.wrap_up_injected
    asyncio.run(rail.before_model_call(ctx))  # call 2 (remaining 2 -> triggers wrap-up!)
    assert rail.wrap_up_injected
    assert any('FactoryDecisionWrapUpRail' in m['content'] for m in msgs)
