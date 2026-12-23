"""Regression tests for total serialized request byte-budget compaction in `deep_agent_runtime`.

Also covers `ContinuousRunController._capture_model_snapshot()` excluding `FACTORY_BLUEZONE_MODEL`.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_deep_agent_runtime():
    """Import real `deep_agent_runtime`; use minimal stubs only when `openjiuwen` is absent (Windows)."""
    try:
        import openjiuwen  # noqa: F401
        from jiuwenswarm.factory import deep_agent_runtime as real_dar
        return real_dar, False
    except ModuleNotFoundError:
        pass

    mod_name = '_dar_budget_test_isolated'
    if mod_name in sys.modules:
        return sys.modules[mod_name], True

    pkg_name = '_dar_budget_test_pkg'
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(REPO_ROOT / 'jiuwenswarm' / 'factory')]
    sys.modules[pkg_name] = pkg

    # Ensure sibling relative imports (`agent_runtime`, `transport`) resolve cleanly.
    for sibling in ('agent_runtime', 'transport'):
        full = f'{pkg_name}.{sibling}'
        spec = importlib.util.spec_from_file_location(full, REPO_ROOT / 'jiuwenswarm' / 'factory' / f'{sibling}.py')
        assert spec and spec.loader
        m = importlib.util.module_from_spec(spec)
        sys.modules[full] = m
        spec.loader.exec_module(m)

    stub_modules: dict[str, types.ModuleType] = {}

    class _StubModel:
        def __init__(self, *, model_client_config=None, model_config=None):
            self.model_client_config = model_client_config
            self.model_config = model_config

        async def invoke(self, *args, **kwargs):
            raise AssertionError('stub Model.invoke should be patched in tests')

        async def stream(self, *args, **kwargs):
            raise AssertionError('stub Model.stream should be patched in tests')
            yield  # pragma: no cover

    class _StubConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _StubRail:
        pass

    def _make_mod(name: str, **attrs: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        stub_modules[name] = m
        return m

    _make_mod('openjiuwen')
    _make_mod('openjiuwen.core')
    _make_mod('openjiuwen.core.foundation')
    _make_mod(
        'openjiuwen.core.foundation.llm',
        Model=_StubModel,
        ModelClientConfig=_StubConfig,
        ModelRequestConfig=_StubConfig,
    )
    _make_mod('openjiuwen.core.single_agent', AgentCard=_StubConfig)
    _make_mod('openjiuwen.harness', create_deep_agent=lambda *a, **kw: None)
    _make_mod('openjiuwen.harness.deep_agent', DeepAgent=object)
    _make_mod(
        'openjiuwen.harness.rails',
    )
    _make_mod(
        'openjiuwen.harness.rails.base',
        AgentCallbackContext=object,
        DeepAgentRail=_StubRail,
    )

    class _StubContextProcessorRail(_StubRail):
        def __init__(self, *, preset=False, processors=()):
            self.preset = preset
            self.processors = processors

    _make_mod(
        'openjiuwen.core.context_engine',
        ToolResultWindowProcessorConfig=_StubConfig,
    )
    _make_mod(
        'openjiuwen.harness.rails.context_engineer',
        ContextProcessorRail=_StubContextProcessorRail,
    )

    saved: dict[str, Any] = {}
    for name, mod in stub_modules.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
    try:
        full_name = f'{pkg_name}.deep_agent_runtime'
        spec = importlib.util.spec_from_file_location(
            full_name,
            REPO_ROOT / 'jiuwenswarm' / 'factory' / 'deep_agent_runtime.py',
        )
        assert spec and spec.loader
        dar = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = dar
        sys.modules[mod_name] = dar
        spec.loader.exec_module(dar)
        dar._test_openjiuwen_stubs = stub_modules
        return dar, True
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _wire_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, default=str).encode('utf-8'))


def _msg_to_dict(msg: Any) -> dict[str, Any]:
    if isinstance(msg, dict):
        return msg
    d: dict[str, Any] = {'role': msg.role, 'content': msg.content}
    tcs = getattr(msg, 'tool_calls', None)
    if tcs:
        d['tool_calls'] = [
            tc if isinstance(tc, dict) else {
                'id': tc.id,
                'type': getattr(tc, 'type', 'function'),
                'function': {'name': tc.name, 'arguments': tc.arguments},
            }
            for tc in tcs
        ]
    if msg.role == 'tool':
        d['tool_call_id'] = msg.tool_call_id
    return d


def _assert_valid_tool_call_pairs(messages: list[Any]) -> None:
    """Assert zero orphaned `tool` messages and exact `tool_call_id` correlation."""
    pending_ids: set[str] | None = None
    for raw in messages:
        msg = _msg_to_dict(raw)
        role = msg['role']
        if role == 'assistant' and msg.get('tool_calls'):
            pending_ids = {tc['id'] for tc in msg['tool_calls']}
        elif role == 'tool':
            assert pending_ids is not None, f'Orphaned tool message: {msg.get("tool_call_id")}'
            assert msg['tool_call_id'] in pending_ids, (
                f'Tool reply {msg["tool_call_id"]!r} does not match preceding tool_calls {pending_ids!r}'
            )
            pending_ids.remove(msg['tool_call_id'])
        else:
            pending_ids = None


def _make_many_small_tool_turns(n: int = 120, payload_bytes: int = 1500) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {'role': 'system', 'content': 'You are a scoped software factory actor.'},
        {'role': 'user', 'content': 'ORIGINAL_TASK: optimize decode kernel and cite evidence.'},
    ]
    filler = 'k' * max(payload_bytes - 160, 200)
    for i in range(n):
        call_id = f'call_{i:04d}'
        msgs.append({
            'role': 'assistant',
            'content': '',
            'tool_calls': [{
                'id': call_id,
                'type': 'function',
                'function': {
                    'name': 'cc_source_find' if i % 5 != 0 else 'cc_call',
                    'arguments': json.dumps({'query': f'pattern_{i}', 'path': f'src/file_{i}.cu'}),
                },
            }],
        })
        msgs.append({
            'role': 'tool',
            'tool_call_id': call_id,
            'content': json.dumps({
                'ok': True,
                'receipt_id': f'rcpt_{i:04d}',
                'path': f'src/file_{i}.cu',
                'matches': filler,
            }),
        })
    return msgs


@dataclass
class _FakeToolCall:
    id: str
    name: str
    arguments: str
    type: str = 'function'


@dataclass
class _FakeMsg:
    role: str
    content: str = ''
    tool_calls: list[_FakeToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    reasoning_content: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def test_compact_120_small_tool_turns_fits_budget_and_preserves_pairs():
    dar, _ = _load_deep_agent_runtime()
    messages = _make_many_small_tool_turns(n=120, payload_bytes=1500)
    assert _wire_bytes(messages) > 200_000

    snapshot_before = json.dumps(messages, ensure_ascii=False)
    compacted = dar.compact_messages_to_budget(messages, 135_000)

    # Caller state is never mutated.
    assert json.dumps(messages, ensure_ascii=False) == snapshot_before
    # Strictly bounded under budget.
    assert _wire_bytes(compacted) <= 135_000
    # Leading system + original task + latest complete assistant+tool exchange preserved verbatim.
    assert compacted[0] == messages[0]
    assert compacted[1] == messages[1]
    assert compacted[-2:] == messages[-2:]
    # Valid tool_call_id correlation everywhere (zero orphans).
    _assert_valid_tool_call_pairs(compacted)
    # Explicit deterministic compaction digest with tool names and counts.
    digests = [m for m in compacted if isinstance(m.get('content'), str) and '[context_compacted:' in m['content']]
    assert len(digests) == 1
    digest_text = digests[0]['content']
    assert 'cc_source_find' in digest_text
    assert 'cc_call' in digest_text
    assert 'rcpt_' in digest_text or 'src/file_' in digest_text
    assert 'narrower' in digest_text.lower() or 'identical' in digest_text.lower()


def test_compact_parallel_tool_batch_stays_atomic():
    dar, _ = _load_deep_agent_runtime()
    msgs: list[dict[str, Any]] = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'task'},
    ]
    for turn in range(40):
        tcs = [
            {
                'id': f'c_{turn}_{j}',
                'type': 'function',
                'function': {'name': 'cc_source_find', 'arguments': json.dumps({'i': turn, 'j': j})},
            }
            for j in range(3)
        ]
        msgs.append({'role': 'assistant', 'content': '', 'tool_calls': tcs})
        for j in range(3):
            msgs.append({'role': 'tool', 'tool_call_id': f'c_{turn}_{j}', 'content': 'x' * 900})

    assert _wire_bytes(msgs) > 120_000
    compacted = dar.compact_messages_to_budget(msgs, 40_000)
    assert _wire_bytes(compacted) <= 40_000
    _assert_valid_tool_call_pairs(compacted)
    assert compacted[-4:] == msgs[-4:]
    assert any('[context_compacted:' in str(m.get('content', '')) for m in compacted)


def test_compact_measures_utf8_bytes_not_char_count():
    dar, _ = _load_deep_agent_runtime()
    msgs: list[dict[str, Any]] = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'task'},
    ]
    # Each CJK char is 1 char but 3 UTF-8 bytes.
    for i in range(60):
        cid = f'cjk_{i}'
        msgs.append({
            'role': 'assistant',
            'content': '',
            'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': 'search_doc', 'arguments': '{}'}}],
        })
        msgs.append({'role': 'tool', 'tool_call_id': cid, 'content': '汉' * 600})

    assert _wire_bytes(msgs) > 110_000
    compacted = dar.compact_messages_to_budget(msgs, 30_000)
    assert _wire_bytes(compacted) <= 30_000
    _assert_valid_tool_call_pairs(compacted)


def test_small_conversation_under_budget_is_untouched():
    dar, _ = _load_deep_agent_runtime()
    messages = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'hello'},
        {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'ping', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"ok": true}'},
    ]
    compacted = dar.compact_messages_to_budget(messages, 135_000)
    assert compacted == messages
    assert json.dumps(compacted, ensure_ascii=False) == json.dumps(messages, ensure_ascii=False)


def test_oversized_single_tool_result_trims_safely_preserving_pair():
    dar, _ = _load_deep_agent_runtime()
    messages = [
        {'role': 'system', 'content': 'sys prompt'},
        {'role': 'user', 'content': 'original task'},
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [{'id': 'big_1', 'type': 'function', 'function': {'name': 'cc_call', 'arguments': '{}'}}],
        },
        {'role': 'tool', 'tool_call_id': 'big_1', 'content': json.dumps({'ok': True, 'blob': 'Z' * 180_000})},
    ]
    compacted = dar.compact_messages_to_budget(messages, 16_000)
    assert _wire_bytes(compacted) <= 16_000
    _assert_valid_tool_call_pairs(compacted)
    parsed = json.loads(compacted[-1]['content'])
    assert parsed['_compacted'] is True
    assert parsed['_receipt_ref'] == {'tool_call_id': 'big_1'}


def test_oversized_pinned_system_and_task_fails_fast():
    dar, _ = _load_deep_agent_runtime()
    messages = [
        {'role': 'system', 'content': 'S' * 5_000},
        {'role': 'user', 'content': 'U' * 5_000},
        {'role': 'assistant', 'content': 'ack'},
    ]
    with pytest.raises(dar.RequestBudgetExceededError) as exc_info:
        dar.compact_messages_to_budget(messages, 4_000)
    msg = str(exc_info.value)
    assert '4000' in msg
    assert 'budget' in msg.lower()


def test_oversized_tools_schema_fails_fast_under_total_envelope():
    dar, _ = _load_deep_agent_runtime()
    messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'u'}]
    huge_tools = [{'type': 'function', 'function': {'name': 't', 'description': 'D' * 180_000, 'parameters': {}}}]
    with pytest.raises(dar.RequestBudgetExceededError) as exc_info:
        dar.compact_messages_to_budget(messages, 135_000, tools=huge_tools, max_total_bytes=174_000)
    assert 'tools' in str(exc_info.value).lower()


def test_resolve_max_request_bytes_env_and_agy_defaults():
    dar, _ = _load_deep_agent_runtime()
    assert dar.resolve_max_request_bytes('gpt-6.2-sol', env={}) is None
    assert dar.resolve_max_request_bytes('gemini-helium-medium', env={'FACTORY_PINNED_PROVIDER': 'codex'}) is None
    assert dar.resolve_max_request_bytes('gemini-helium-medium', env={'FACTORY_PINNED_PROVIDER': 'agy'}) == 135_000
    assert dar.resolve_max_request_bytes('agy/gemini-helium-medium', env={}) == 135_000
    assert dar.resolve_max_request_bytes(None, env={'FACTORY_AGENT_MODEL': 'agy/gemini-helium-medium'}) == 135_000
    assert dar.resolve_max_request_bytes('gpt-6.2-sol', env={'FACTORY_AGENT_MODEL': 'agy/gemini-helium-medium'}) is None
    assert dar.resolve_max_request_bytes('agy/gemini-helium-medium', env={'FACTORY_AGENT_MAX_REQUEST_BYTES': '90000'}) == 90_000
    assert dar.resolve_max_request_bytes('gpt-6.2-sol', env={'FACTORY_AGENT_MAX_REQUEST_BYTES': '64000'}) == 64_000
    for bad in ('0', '-100', 'abc'):
        with pytest.raises(ValueError, match='FACTORY_AGENT_MAX_REQUEST_BYTES'):
            dar.resolve_max_request_bytes('agy/gemini-helium-medium', env={'FACTORY_AGENT_MAX_REQUEST_BYTES': bad})


def test_compact_preserves_trailing_system_nudges_and_base_message_objects():
    dar, _ = _load_deep_agent_runtime()
    msgs: list[Any] = [
        _FakeMsg(role='system', content='system instructions'),
        _FakeMsg(role='user', content='original task prompt'),
    ]
    for i in range(90):
        cid = f'm_{i}'
        msgs.append(_FakeMsg(role='assistant', content='', tool_calls=[_FakeToolCall(id=cid, name='cc_source_find', arguments='{"q":"a"}')]))
        msgs.append(_FakeMsg(role='tool', tool_call_id=cid, content='y' * 1500))
    msgs.append(_FakeMsg(role='system', content='[FactoryDecisionWrapUpRail] stop exploring and finish.'))

    compacted = dar.compact_messages_to_budget(msgs, 50_000)
    assert _wire_bytes([_msg_to_dict(m) for m in compacted]) <= 50_000
    _assert_valid_tool_call_pairs(compacted)
    assert any('FactoryDecisionWrapUpRail' in m.content for m in compacted)
    assert any('[context_compacted:' in m.content for m in compacted)
    # Digest uses user role and same object type family as input (not raw dict mixed with BaseMessage).
    digest = next(m for m in compacted if '[context_compacted:' in m.content)
    assert not isinstance(digest, dict)
    assert digest.role == 'user'


def test_request_budget_model_compacts_invoke_and_stream_with_tools_headroom(monkeypatch):
    dar, _ = _load_deep_agent_runtime()
    monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
    monkeypatch.delenv('FACTORY_AGENT_MAX_REQUEST_BYTES', raising=False)

    model = dar.build_openai_model('k', 'http://127.0.0.1:18868/v1', 'gemini-helium-medium', retry_transport=False)
    messages = _make_many_small_tool_turns(n=120, payload_bytes=1500)
    # Large 60 KB tool schemas tighten effective message budget below 135 KB to stay within 174 KB total.
    large_tools = [{'type': 'function', 'function': {'name': f'tool_{i}', 'description': 'T' * 2000, 'parameters': {}}} for i in range(29)]
    tools_bytes = _wire_bytes(large_tools)
    assert 55_000 <= tools_bytes <= 65_000

    seen_invoke: list[Any] = []
    seen_stream: list[Any] = []

    async def fake_invoke(self, msgs, **kwargs):
        seen_invoke.append(msgs)
        return {'ok': True}

    async def fake_stream(self, msgs, **kwargs):
        seen_stream.append(msgs)
        yield {'ok': True}

    with patch.object(dar.Model, 'invoke', fake_invoke), patch.object(dar.Model, 'stream', fake_stream):
        res = asyncio.run(model.invoke(messages, tools=large_tools))
        assert res == {'ok': True}

        async def _consume():
            return [chunk async for chunk in model.stream(messages, tools=large_tools)]

        assert asyncio.run(_consume()) == [{'ok': True}]

    for captured in (seen_invoke[0], seen_stream[0]):
        assert _wire_bytes(captured) + tools_bytes <= dar.AGY_TOTAL_ENVELOPE_BYTES
        _assert_valid_tool_call_pairs(captured)


def test_transport_retry_model_uninitialized_new_skips_budget_and_initialized_enforces():
    dar, _ = _load_deep_agent_runtime()
    uninit = dar._TransportRetryModel.__new__(dar._TransportRetryModel)
    messages = _make_many_small_tool_turns(n=120, payload_bytes=1500)
    seen: list[Any] = []

    async def fake_invoke(self, msgs, **kwargs):
        seen.append(msgs)
        return {'ok': True}

    with patch.object(dar.Model, 'invoke', fake_invoke):
        asyncio.run(uninit.invoke(messages))
    assert len(seen[0]) == len(messages)


def test_capture_model_snapshot_excludes_factory_bluezone_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from jiuwenswarm.factory.cockpit_adapters import ContinuousRunController

    pool_root = tmp_path / 'pool'
    monkeypatch.setenv('FACTORY_MODEL_POOL_ROOT', str(pool_root))
    monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
    monkeypatch.setenv('FACTORY_AGENT_MODEL', 'agy/gemini-helium-medium')
    monkeypatch.setenv('FACTORY_BLUEZONE_MODEL', '/home/tcpuser01/models/granite.gguf')

    snap = ContinuousRunController._capture_model_snapshot()
    assert 'FACTORY_BLUEZONE_MODEL' not in snap['env']
    assert snap['env']['FACTORY_AGENT_MODEL'] == 'agy/gemini-helium-medium'


def test_agy_budget_managed_actor_omits_tool_window_and_keeps_8_parallel_results_intact(monkeypatch):
    dar, is_stub = _load_deep_agent_runtime()
    if is_stub:
        for name, mod in dar._test_openjiuwen_stubs.items():
            monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv('FACTORY_PINNED_PROVIDER', 'agy')
    monkeypatch.delenv('FACTORY_AGENT_MAX_REQUEST_BYTES', raising=False)

    _agent, rails = dar.build_factory_deep_agent(
        role='actor',
        api_key='k',
        base_url='http://127.0.0.1:18868/v1',
        model_name='gemini-helium-medium',
        system_prompt='actor sys',
    )
    # Single owner of context trimming: no ToolResultWindowProcessor / ContextProcessorRail on budget-managed routes.
    assert not any(type(r).__name__ == 'ContextProcessorRail' for r in rails)

    model = dar.build_openai_model('k', 'http://127.0.0.1:18868/v1', 'gemini-helium-medium', retry_transport=False)
    tcs = [
        {
            'id': f'par_{j}',
            'type': 'function',
            'function': {'name': 'cc_source_find', 'arguments': json.dumps({'path': f'src/f_{j}.cu', 'start_line': j * 100})},
        }
        for j in range(8)
    ]
    payload = json.dumps({'ok': True, 'data': 'Q' * 5500})
    assert 5500 <= _wire_bytes(payload) <= 5600
    messages = [
        {'role': 'system', 'content': 'actor sys'},
        {'role': 'user', 'content': 'edit decode kernel'},
        {'role': 'assistant', 'content': '', 'tool_calls': tcs},
        *[{'role': 'tool', 'tool_call_id': f'par_{j}', 'content': payload} for j in range(8)],
    ]
    seen: list[Any] = []

    async def fake_invoke(self, msgs, **kwargs):
        seen.append(msgs)
        return {'ok': True}

    with patch.object(dar.Model, 'invoke', fake_invoke):
        asyncio.run(model.invoke(messages))

    # All 8 parallel 5.5 KB results arrive verbatim (zero 480-char premature trimming).
    assert len(seen[0]) == len(messages)
    assert [m['content'] for m in seen[0][-8:]] == [payload] * 8


def test_non_agy_tool_window_keep_last_k_covers_parallel_batches(monkeypatch):
    from jiuwenswarm.server.runtime.codex_subscription import factory_api

    dar, is_stub = _load_deep_agent_runtime()
    if is_stub:
        for name, mod in dar._test_openjiuwen_stubs.items():
            monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv('FACTORY_PINNED_PROVIDER', raising=False)
    monkeypatch.delenv('FACTORY_AGENT_MAX_REQUEST_BYTES', raising=False)
    monkeypatch.delenv('FACTORY_AGENT_MODEL', raising=False)

    agent, rails = dar.build_factory_deep_agent(
        role='actor',
        api_key='k',
        base_url='http://127.0.0.1:18868/v1',
        model_name='gpt-6.2-sol',
        system_prompt='actor sys',
    )
    cp_rail = next((r for r in rails if type(r).__name__ == 'ContextProcessorRail'), None)
    assert cp_rail is not None
    # Works against both real openjiuwen ContextProcessorRail and isolated Windows stub.
    if is_stub:
        window_cfg = cp_rail.processors[1]
    else:
        cp_rail.init(agent)
        window_cfg = dict(agent.react_agent._config.context_processors)['ToolResultWindowProcessor']
    assert window_cfg.keep_last_k >= factory_api.MAX_PARALLEL_TOOL_CALLS * 2


def test_compact_digest_retains_deduplicated_tool_path_line_refs():
    dar, _ = _load_deep_agent_runtime()
    msgs: list[dict[str, Any]] = [
        {'role': 'system', 'content': 'sys'},
        {'role': 'user', 'content': 'task'},
    ]
    filler = 'R' * 1700
    for i in range(90):
        if i < 4:
            args = {'path': 'ggml/src/ggml-cuda/mmvq.cu', 'literal': '', 'start_line': 1613}
        elif i == 4:
            args = {'path': 'src/llama-context.cpp', 'literal': '', 'start_line': 185}
        else:
            args = {'path': f'src/mod_{i}.cpp', 'literal': '', 'start_line': i * 10}
        cid = f'ref_{i:03d}'
        msgs.append({
            'role': 'assistant',
            'content': '',
            'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': 'cc_source_find', 'arguments': json.dumps(args)}}],
        })
        msgs.append({'role': 'tool', 'tool_call_id': cid, 'content': json.dumps({'ok': True, 'data': filler})})

    assert _wire_bytes(msgs) > 160_000
    compacted = dar.compact_messages_to_budget(msgs, 60_000)
    assert _wire_bytes(compacted) <= 60_000
    _assert_valid_tool_call_pairs(compacted)
    digest = next(m['content'] for m in compacted if isinstance(m.get('content'), str) and '[context_compacted:' in m['content'])
    assert digest.count('cc_source_find(ggml/src/ggml-cuda/mmvq.cu:1613)') == 1
    assert 'cc_source_find(ggml/src/ggml-cuda/mmvq.cu:1613) x4' in digest
    assert 'cc_source_find(src/llama-context.cpp:185)' in digest
