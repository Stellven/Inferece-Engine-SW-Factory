"""Targeted tests for relaxed fresh_bluezone flags, duplicate tool-call rail, and direct_fast_inspect."""
import asyncio
from types import SimpleNamespace

import pytest

from jiuwenswarm.factory import fresh_bluezone, node_check
from jiuwenswarm.factory.deep_agent_runtime import FactoryDuplicateToolCallRail


def test_fresh_bluezone_allows_safe_env_and_switches_but_blocks_forbidden():
    argv, env = fresh_bluezone.runtime_launch({
        'switches': {
            'LLAMA_BLUEZONE_CUDA_DECODE': True,
            'LLAMA_BLUEZONE_CUDA_DECODE_RECURRENT': True,
            'LLAMA_BLUEZONE_CUDA_DECODE_MAMBA': False,
        },
        'env': {
            'LLAMA_BLUEZONE_CUDA_DECODE_ROUTER': '1',
            'GGML_CUDA_GRAPH_OPT': '1',
        },
    })
    assert argv == []
    assert env == {
        'LLAMA_BLUEZONE_CUDA_DECODE': '1',
        'LLAMA_BLUEZONE_CUDA_DECODE_RECURRENT': '1',
        'LLAMA_BLUEZONE_CUDA_DECODE_MAMBA': '0',
        'LLAMA_BLUEZONE_CUDA_DECODE_ROUTER': '1',
        'GGML_CUDA_GRAPH_OPT': '1',
    }
    for bad in (
        {'switches': {'LD_PRELOAD': True}},
        {'env': {'PATH': '/tmp'}},
        {'env': {'CUDA_VISIBLE_DEVICES': '0'}},
        {'unexpected': {}},
    ):
        with pytest.raises(ValueError):
            fresh_bluezone.runtime_launch(bad)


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


def test_direct_fast_inspect_receipt_requires_controller_host_run(monkeypatch):
    monkeypatch.setenv('FACTORY_FAST_INSPECT_ENGINE', '1')
    records = {
        'obs-ok': {
            'kind': 'direct_fast_inspect',
            'host_run': {'by': 'controller'},
            'values': {'node_id': 'inspect_engine'},
        },
        'obs-forged': {
            'kind': 'direct_fast_inspect',
            'host_run': {'by': 'actor'},
            'values': {'node_id': 'inspect_engine'},
        },
    }
    host = SimpleNamespace(read=lambda _tid, eid: records[eid])
    node = {'kind': 'inspect', 'node_id': 'inspect_engine'}
    assert node_check._direct_fast_inspect_receipt(host, 't1', node, ['obs-forged']) is None
    assert node_check._direct_fast_inspect_receipt(host, 't1', node, ['obs-forged', 'obs-ok']) == 'obs-ok'
