"""Unit and loopback-HTTP tests for Task 3: complete Actor/Scheduler reasoning trace persistence."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest

from jiuwenswarm.factory import agent_runtime
from jiuwenswarm.factory.deep_agent_runtime import (
    FactoryDecisionWrapUpRail,
    FactoryDuplicateToolCallRail,
    FactoryTraceCaptureRail,
    TurnTraceRecorder,
    _TransportRetryModel,
    build_openai_model,
)


def test_resolve_trace_path_uses_sessions_task_trace_jsonl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv('FACTORY_TRACE_PATH', raising=False)
    path = agent_runtime._resolve_trace_path({
        'FACTORY_HOME': str(tmp_path),
        'FACTORY_TASK_ID': 'task-m3-001',
    })
    assert path == tmp_path.resolve() / 'sessions' / 'task-m3-001.trace.jsonl'

    override = tmp_path / 'custom.trace.jsonl'
    assert agent_runtime._resolve_trace_path({'FACTORY_TRACE_PATH': str(override)}) == override


def test_rails_and_transport_retry_record_interventions_to_trace_jsonl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    trace_path = tmp_path / 'sessions' / 'task-rails.trace.jsonl'
    secret = 'sk-super-secret-token-123456'
    recorder = TurnTraceRecorder(
        trace_path,
        metadata={'role': 'actor', 'task_id': 'task-rails', 'session_id': 'sess-1'},
        extra_secrets=(secret,),
    )

    # 1. Duplicate tool call rail intervention
    dup_rail = FactoryDuplicateToolCallRail(max_repeats=2, trace_recorder=recorder)

    # 2. Decision wrap-up rail intervention (both wrap_up and final_nudge)
    wrap_rail = FactoryDecisionWrapUpRail(role='scheduler', soft_budget=4, trace_recorder=recorder)

    # 3. Trace capture rail (intermediate assistant reasoning + tool calls)
    trace_rail = FactoryTraceCaptureRail(recorder)

    async def exercise_rails():
        for _ in range(3):
            inp = SimpleNamespace(
                tool_name='cc_call',
                tool_args={'cc': 'factory.source_workbench', 'secret': secret},
                tool_result='same',
                tool_msg=SimpleNamespace(content='same'),
            )
            await dup_rail.after_tool_call(SimpleNamespace(inputs=inp))

        msgs = [{'role': 'user', 'content': 'Decide binding'}]
        for _ in range(6):
            await wrap_rail.before_model_call(SimpleNamespace(inputs=SimpleNamespace(messages=msgs)))

        await trace_rail.before_model_call(SimpleNamespace(inputs=SimpleNamespace(
            messages=[{'role': 'system', 'content': 'sys'}, {'role': 'user', 'content': 'u'}],
            tools=['cc_call'],
        )))
        resp = SimpleNamespace(
            status_code=200,
            finish_reason='tool_calls',
            content='Intermediate reasoning: inspecting mmvq.cu before editing.',
            reasoning_content='Hidden chain step 1',
            tool_calls=[{'id': 'tc1', 'name': 'cc_call', 'arguments': '{"cc":"factory.source_workbench"}'}],
            usage={'prompt_tokens': 120, 'completion_tokens': 45, 'total_tokens': 165},
        )
        await trace_rail.after_model_call(SimpleNamespace(inputs=SimpleNamespace(response=resp)))

    asyncio.run(exercise_rails())

    # 4. _TransportRetryModel HTTP 500 retry intervention
    model = build_openai_model(
        api_key=secret,
        base_url='http://127.0.0.1:9999/v1',
        model_name='test-model',
        retry_transport=True,
        trace_recorder=recorder,
    )
    assert isinstance(model, _TransportRetryModel)

    import httpx
    import openai

    attempts = {'n': 0}

    async def fake_super_invoke(self, *args, **kwargs):
        attempts['n'] += 1
        if attempts['n'] == 1:
            req = httpx.Request('POST', 'http://127.0.0.1:9999/v1/chat/completions')
            resp = httpx.Response(500, request=req, text='failed to parse tool call arguments as json')
            raise openai.InternalServerError(
                f'HTTP 500 failed to parse tool call arguments as json key={secret}',
                response=resp,
                body=None,
            )
        return SimpleNamespace(content='Recovered after 500', kwargs=kwargs, args=args)

    from openjiuwen.core.foundation.llm import Model
    monkeypatch.setattr(Model, 'invoke', fake_super_invoke)
    real_sleep = asyncio.sleep
    monkeypatch.setattr('jiuwenswarm.factory.transport.asyncio.sleep', lambda _s: real_sleep(0))

    async def exercise_retry():
        return await model.invoke([{'role': 'user', 'content': 'edit'}])

    recovered = asyncio.run(exercise_retry())
    assert recovered.content == 'Recovered after 500'
    assert recovered.kwargs.get('temperature') == 0.2

    raw_text = trace_path.read_text(encoding='utf-8')
    assert secret not in raw_text, 'Secret leaked into trace.jsonl'
    rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    by_type = {}
    for row in rows:
        by_type.setdefault(row['event_type'], []).append(row)

    assert len(by_type['rail.duplicate_tool_call']) == 1
    assert by_type['rail.duplicate_tool_call'][0]['repeat_count'] == 3

    wrap_kinds = [e['kind'] for e in by_type['rail.decision_wrap_up']]
    assert wrap_kinds == ['wrap_up', 'final_nudge']

    assert len(by_type['model.call']) == 1
    assert by_type['model.call'][0]['response_summary']['status_code'] == 200
    assert by_type['model.call'][0]['request_summary']['message_count'] == 2

    assert len(by_type['assistant.message']) == 1
    assert 'inspecting mmvq.cu' in by_type['assistant.message'][0]['content']
    assert by_type['assistant.message'][0]['reasoning_content'] == 'Hidden chain step 1'

    assert len(by_type['model.transport_retry']) == 1
    retry_ev = by_type['model.transport_retry'][0]
    assert retry_ev['status_code'] == 500
    assert retry_ev['recovery_hint_injected'] is True
    assert retry_ev['temperature_override'] == 0.2


def test_invoke_agent_persists_full_multi_step_trace_over_loopback_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from mcp.types import CallToolResult, TextContent

    calls = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append(req)
            if len(calls) == 1:
                msg = {
                    'role': 'assistant',
                    'content': 'Step 1 thought: call cc_call to inspect status.',
                    'tool_calls': [{
                        'id': 'call_1',
                        'type': 'function',
                        'function': {
                            'name': 'cc_call',
                            'arguments': json.dumps({'cc': 'fixture.cc', 'capability': 'status', 'inputs': {}}),
                        },
                    }],
                }
                finish = 'tool_calls'
            else:
                msg = {'role': 'assistant', 'content': 'Step 2 final answer: inspection complete.'}
                finish = 'stop'
            body = json.dumps({
                'id': f'resp-{len(calls)}',
                'object': 'chat.completion',
                'created': 1,
                'model': req['model'],
                'choices': [{'index': 0, 'finish_reason': finish, 'message': msg}],
                'usage': {'prompt_tokens': 50, 'completion_tokens': 20, 'total_tokens': 70},
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(('127.0.0.1', 0), Endpoint) as server:
        port = server.server_port
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            trace_path = tmp_path / 'sessions' / 'task-e2e.trace.jsonl'

            async def call_tool(name, arguments):
                return CallToolResult(content=[TextContent(type='text', text='{"ok": true}')])

            async def run():
                events = asyncio.Queue()
                definition = SimpleNamespace(
                    name='cc_call',
                    description='Invoke CC',
                    inputSchema={'type': 'object', 'properties': {
                        'cc': {'type': 'string'}, 'capability': {'type': 'string'}, 'inputs': {'type': 'object'},
                    }},
                )
                return await agent_runtime._invoke_agent(
                    ('sk-loopback-secret', f'http://127.0.0.1:{port}/v1', 'actor-model'),
                    'actor',
                    'SYSTEM_PROMPT_EXACT_MARKER',
                    4,
                    SimpleNamespace(call_tool=call_tool),
                    [definition],
                    'USER_QUERY_EXACT_MARKER',
                    'sess-e2e',
                    events,
                    10,
                    trace_path=trace_path,
                    trace_meta={'task_id': 'task-e2e', 'node_id': 'n1', 'turn': '1'},
                )

            answer = asyncio.run(run())
        finally:
            server.shutdown()
            thread.join()

    assert answer['result_type'] == 'answer'
    assert trace_path.is_file()
    raw = trace_path.read_text(encoding='utf-8')
    assert 'sk-loopback-secret' not in raw
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    event_types = [r['event_type'] for r in rows]
    assert event_types[0] == 'turn.start'
    assert event_types[-1] == 'turn.end'
    assert rows[0]['system_prompt'] == 'SYSTEM_PROMPT_EXACT_MARKER'
    assert rows[0]['query'] == 'USER_QUERY_EXACT_MARKER'
    assert rows[0]['task_id'] == 'task-e2e'

    model_calls = [r for r in rows if r['event_type'] == 'model.call']
    assert len(model_calls) == 2
    assert all(mc['response_summary']['status_code'] == 200 for mc in model_calls)

    assistant_msgs = [r for r in rows if r['event_type'] == 'assistant.message']
    assert len(assistant_msgs) == 2
    assert 'Step 1 thought' in (assistant_msgs[0]['content'] or '')
    assert assistant_msgs[0]['tool_calls'][0]['name'] == 'cc_call'
    assert 'Step 2 final answer' in (assistant_msgs[1]['content'] or '')

    assert rows[-1]['result_type'] == 'answer'
    assert rows[-1]['model_calls'] == 2
