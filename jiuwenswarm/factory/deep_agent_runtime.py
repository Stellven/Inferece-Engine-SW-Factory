"""Canonical Software Factory agent runtime built on `openjiuwen.harness.deep_agent.DeepAgent`.

Architectural Rules (enforced by CI in `tests/factory/test_openjiuwen_deep_agent_architecture_guard.py`):
1. All Factory agents (Scheduler, Actor, Checker, CC Factory) run on `openjiuwen`'s `DeepAgent`
   harness (`create_deep_agent` + rails + context compaction), NEVER bare `ReActAgent`.
2. Model calls use OpenAI-compatible completions endpoints ONLY (`FACTORY_*_OPENAI_BASE_URL`);
   Codex is strictly a loopback `/v1/chat/completions` stand-in, NEVER an agent runtime.
3. Tool outputs are bounded to 8192 bytes. Digests retain receipt references, and
   scoped agents can page the redacted receipt when they need more detail.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from openjiuwen.core.foundation.llm import Model, ModelClientConfig, ModelRequestConfig
from openjiuwen.core.single_agent import AgentCard
from openjiuwen.harness import create_deep_agent
from openjiuwen.harness.deep_agent import DeepAgent
from openjiuwen.harness.rails.base import AgentCallbackContext, DeepAgentRail

from .agent_runtime import MAX_TOOL_OUTPUT_BYTES as DEFAULT_MAX_TOOL_OUTPUT_BYTES
from .redact import sanitize
from .transport import is_server_500_error, retry_model_call
SCHEDULER_SOFT_BUDGET = 12
SCHEDULER_HARD_BUDGET = 24
ACTOR_SOFT_BUDGET = 54
ACTOR_HARD_BUDGET = 64
DEFAULT_MODEL_TIMEOUT_S = 180.0


def _env_bool(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {'0', 'false', 'no', 'off'}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, default=str, separators=(',', ':'))


def _byte_length(text: str) -> int:
    return len(text.encode('utf-8', errors='replace'))


def tool_payload_text(payload: Any) -> str:
    return payload if isinstance(payload, str) else _json(payload)


_PRIORITY_FIELDS = (
    '_compacted', '_original_bytes', '_receipt_ref', 'workbench',
    'receipt_path', 'receipt_id', 'artifact_id', 'evidence_id', 'evidence_ids',
    'ok', 'state', 'status', 'verdict', 'passed', 'admitted', 'node_id', 'task_id',
    'workspace', 'checkout', 'instructions', 'objective', 'callable_tools',
    'request_id', 'package_id', 'attempt_id', 'call', 'key', 'release', 'capability',
    'error', 'reason', 'result', 'preliminary', 'draft_final', 'outputs', 'brief',
    'assessment', 'findings', 'failures', 'problems', 'summary', 'missing', 'inputs',
    'actor_kits', 'eligible_ccs', 'criteria', 'node',
)


def _agy_delta_sessions_enabled() -> bool:
    return os.environ.get('FACTORY_AGY_DELTA_SESSIONS', '').strip().lower() in ('1', 'true', 'yes')


def _is_agy_route(model_name: str) -> bool:
    provider = os.environ.get('FACTORY_PINNED_PROVIDER', '').strip().lower()
    if provider == 'agy':
        return True
    return isinstance(model_name, str) and model_name.strip().lower().startswith('agy/')


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value >= 0 and value == value and value != float('inf') else None
    return None


def _usage_mapping(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    for method_name in ('model_dump', 'dict'):
        fn = getattr(raw, method_name, None)
        if callable(fn):
            try:
                dumped = fn()
                if isinstance(dumped, dict):
                    return dumped
            except Exception:
                pass
    attrs: dict[str, Any] = {}
    for key in (
        'input_tokens', 'prompt_tokens',
        'output_tokens', 'completion_tokens',
        'total_tokens',
        'cached_input_tokens', 'cached_tokens', 'cache_tokens',
        'cache_read_input_tokens', 'cache_read_tokens',
        'prompt_tokens_details', 'input_tokens_details', 'input_token_details',
        'completion_tokens_details', 'output_tokens_details', 'output_token_details',
        'model_extra',
    ):
        val = getattr(raw, key, None)
        if val is not None:
            attrs[key] = val
    return attrs or None


def _extract_response_usage(ctx: Any) -> dict[str, Any] | None:
    inputs = getattr(ctx, 'inputs', None)
    response = (
        getattr(inputs, 'response', None)
        or getattr(inputs, 'model_response', None)
        or getattr(ctx, 'response', None)
    )
    candidates: list[Any] = []
    if response is not None:
        if isinstance(response, dict):
            candidates.extend((response.get('usage_metadata'), response.get('usage')))
        else:
            candidates.append(getattr(response, 'usage_metadata', None))
            candidates.append(getattr(response, 'usage', None))
            raw_resp = getattr(response, 'raw', None)
            if raw_resp is not None:
                candidates.append(getattr(raw_resp, 'usage', None))
    if inputs is not None:
        candidates.extend((getattr(inputs, 'usage_metadata', None), getattr(inputs, 'usage', None)))
    for candidate in candidates:
        mapped = _usage_mapping(candidate)
        if mapped:
            return mapped
    return None


def _preview(text: str, budget: int) -> str:
    """Fit a string prefix including the cost of JSON escaping."""
    low, high = 0, min(len(text), budget)
    while low < high:
        mid = (low + high + 1) // 2
        if len(_json(text[:mid] + '...')) <= budget:
            low = mid
        else:
            high = mid - 1
    return text[:low] + '...'


def _fit_value(value: Any, budget: int, depth: int = 0) -> Any:
    encoded = _json(value)
    if len(encoded) <= budget:
        return value
    if depth >= 5 or not isinstance(value, (dict, list)):
        return _preview(value if isinstance(value, str) else encoded, budget)

    # Preserve structured children and reserve space for sibling fields.
    remaining = budget - 2  # braces or brackets
    if isinstance(value, dict):
        result = {}
        field_limit = budget // 2 if len(value) > 1 else budget
        for key in dict.fromkeys((*_PRIORITY_FIELDS, *value)):
            if key not in value:
                continue
            overhead = len(_json(key)) + 1 + bool(result)
            available = min(remaining - overhead, field_limit)
            if available >= 16:
                child = _fit_value(value[key], available, depth + 1)
                result[key] = child
                remaining -= overhead + len(_json(child))
        return result

    result = []
    for item in value:
        available = remaining - bool(result)
        if available < 16:
            break
        child = _fit_value(item, available, depth + 1)
        remaining = available - len(_json(child))
        result.append(child)
    return result


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return text


def compact_text_payload(
    payload: str | dict | list, *, max_bytes: int = DEFAULT_MAX_TOOL_OUTPUT_BYTES,
    receipt_ref: str | None = None, receipt_path: str | None = None,
) -> str:
    """Keep decision fields and a receipt reference within a serialized byte budget."""
    text = tool_payload_text(payload)
    original_bytes = _byte_length(text)
    if original_bytes <= max_bytes:
        return text

    summary: dict[str, Any] = {'_compacted': True, '_original_bytes': original_bytes}
    if receipt_ref is not None:
        summary['_receipt_ref'] = {'tool_call_id': receipt_ref}
        if receipt_path is not None:
            summary.update(receipt_id=receipt_ref, receipt_path=receipt_path)
    if len(_json(summary)) > max_bytes:
        return '{}' if max_bytes >= 2 else ''

    obj = _parse_json(payload) if isinstance(payload, str) else payload
    # MCP can return JSON as a single text content block instead of structuredContent.
    if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
        block = obj[0]
        if block.get('type') == 'text' and isinstance(block.get('text'), str):
            obj = _parse_json(block['text'])

    fields = obj if isinstance(obj, dict) else {'preview': obj}
    return _json(_fit_value({**fields, **summary}, max_bytes))


class FactoryReceiptCompactionRail(DeepAgentRail):
    """Bound both the tool result and the ToolMessage already constructed by DeepAgent."""

    def __init__(self, *, max_output_bytes: int = DEFAULT_MAX_TOOL_OUTPUT_BYTES):
        super().__init__()
        self.max_output_bytes = min(max(int(max_output_bytes), 1024), DEFAULT_MAX_TOOL_OUTPUT_BYTES)
        self.compacted_count = 0

    async def after_tool_call(self, ctx: AgentCallbackContext) -> None:
        inputs = getattr(ctx, 'inputs', None)
        result = getattr(inputs, 'tool_result', None)
        message = getattr(inputs, 'tool_msg', None)
        content = getattr(message, 'content', None)
        if not isinstance(result, (dict, list, str)):
            result = content
        if not isinstance(result, (dict, list, str)):
            return
        if (_byte_length(tool_payload_text(result)) <= self.max_output_bytes
                and (content is None or _byte_length(tool_payload_text(content)) <= self.max_output_bytes)):
            return

        compacted = compact_text_payload(result, max_bytes=self.max_output_bytes)
        inputs.tool_result = compacted
        if message is not None:
            message.content = compacted
        self.compacted_count += 1


def _extract_http_status_code(obj: Any) -> int | None:
    """Best-effort extraction of an HTTP status code from a response or exception."""
    if obj is None:
        return None
    for attr in ('status_code', 'http_status', 'status'):
        val = getattr(obj, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    resp = getattr(obj, 'response', None)
    if resp is not None and resp is not obj:
        code = _extract_http_status_code(resp)
        if code is not None:
            return code
    if isinstance(obj, dict):
        for key in ('status_code', 'http_status', 'status'):
            val = obj.get(key)
            if isinstance(val, int) and 100 <= val <= 599:
                return val
    cause = getattr(obj, '__cause__', None)
    if cause is not None and cause is not obj:
        return _extract_http_status_code(cause)
    return None


def _summarize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, (list, tuple)):
        return []
    summarized: list[dict[str, Any]] = []
    for call in raw_calls:
        if isinstance(call, dict):
            fn = call.get('function') if isinstance(call.get('function'), dict) else {}
            name = call.get('name') or fn.get('name')
            args = call.get('arguments') if 'arguments' in call else fn.get('arguments')
            call_id = call.get('id')
        else:
            fn = getattr(call, 'function', None)
            name = getattr(call, 'name', None) or (getattr(fn, 'name', None) if fn is not None else None)
            args = getattr(call, 'arguments', None)
            if args is None and fn is not None:
                args = getattr(fn, 'arguments', None)
            call_id = getattr(call, 'id', None)
        args_text = args if isinstance(args, str) else _json(args)
        summarized.append({
            'id': call_id,
            'name': name,
            'arguments_chars': len(args_text),
            'arguments_preview': args_text[:1000],
        })
    return summarized


def _extract_model_response_fields(ctx: Any) -> dict[str, Any]:
    """Extract normalized assistant reasoning text, tool calls, finish reason, and status code."""
    inputs = getattr(ctx, 'inputs', None)
    response = (
        getattr(inputs, 'response', None)
        or getattr(inputs, 'model_response', None)
        or getattr(inputs, 'output', None)
        or getattr(ctx, 'response', None)
        or getattr(ctx, 'output', None)
    )
    if response is None:
        return {'status_code': None, 'finish_reason': None, 'content': None,
                'reasoning_content': None, 'tool_calls': []}
    status_code = _extract_http_status_code(response) or 200
    content = getattr(response, 'content', None) if not isinstance(response, dict) else response.get('content')
    reasoning = (
        getattr(response, 'reasoning_content', None)
        if not isinstance(response, dict)
        else response.get('reasoning_content')
    )
    tool_calls = (
        getattr(response, 'tool_calls', None)
        if not isinstance(response, dict)
        else response.get('tool_calls')
    )
    finish_reason = (
        getattr(response, 'finish_reason', None)
        if not isinstance(response, dict)
        else response.get('finish_reason')
    )
    if finish_reason is None:
        extra = getattr(response, 'model_extra', None)
        if isinstance(extra, dict):
            finish_reason = extra.get('finish_reason')
            if reasoning is None:
                reasoning = extra.get('reasoning_content')
    # Fallback for OpenAI-like choices container
    choices = getattr(response, 'choices', None) if not isinstance(response, dict) else response.get('choices')
    if isinstance(choices, list) and choices:
        first = choices[0]
        msg = first.get('message') if isinstance(first, dict) else getattr(first, 'message', None)
        if finish_reason is None:
            finish_reason = first.get('finish_reason') if isinstance(first, dict) else getattr(first, 'finish_reason', None)
        if msg is not None:
            if content is None:
                content = msg.get('content') if isinstance(msg, dict) else getattr(msg, 'content', None)
            if reasoning is None:
                reasoning = msg.get('reasoning_content') if isinstance(msg, dict) else getattr(msg, 'reasoning_content', None)
            if not tool_calls:
                tool_calls = msg.get('tool_calls') if isinstance(msg, dict) else getattr(msg, 'tool_calls', None)
    return {
        'status_code': status_code,
        'finish_reason': finish_reason,
        'content': content if isinstance(content, str) else (None if content is None else str(content)),
        'reasoning_content': reasoning if isinstance(reasoning, str) else (None if reasoning is None else str(reasoning)),
        'tool_calls': _summarize_tool_calls(tool_calls),
    }


def _summarize_request_messages(messages: Any) -> dict[str, Any]:
    if not isinstance(messages, list):
        return {'message_count': 0, 'roles': [], 'last_message_role': None, 'last_message_chars': 0}
    roles: list[str] = []
    last_chars = 0
    for msg in messages:
        role = msg.get('role') if isinstance(msg, dict) else getattr(msg, 'role', None)
        roles.append(str(role or 'unknown'))
    if messages:
        last = messages[-1]
        last_content = last.get('content') if isinstance(last, dict) else getattr(last, 'content', '')
        last_chars = len(last_content) if isinstance(last_content, str) else len(str(last_content or ''))
    return {
        'message_count': len(messages),
        'roles': roles,
        'last_message_role': roles[-1] if roles else None,
        'last_message_chars': last_chars,
    }


class TurnTraceRecorder:
    """Append-only, redacted JSONL recorder for full Actor/Scheduler turn reasoning traces."""

    def __init__(
        self,
        trace_path: str | Path | None = None,
        *,
        metadata: dict[str, Any] | None = None,
        extra_secrets: tuple[str, ...] = (),
    ):
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.metadata = dict(metadata or {})
        self._extra_secrets = tuple(s for s in extra_secrets if s and s != 'not-required')
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []

    def record(self, event_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        entry = {
            'schema': 'factory.turn-trace/1',
            'ts': time.time(),
            **self.metadata,
            'event_type': event_type,
            **(payload or {}),
        }
        cleaned = sanitize(entry, extra_secrets=self._extra_secrets, encoding_errors='backslashreplace')
        with self._lock:
            self.events.append(cleaned)
            if self.trace_path is not None:
                try:
                    self.trace_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.trace_path.open('a', encoding='utf-8') as out:
                        out.write(json.dumps(cleaned, ensure_ascii=False, default=str) + '\n')
                        out.flush()
                except OSError:
                    pass
        return cleaned


class FactoryTraceCaptureRail(DeepAgentRail):
    """Capture per-step model request/response summaries and intermediate assistant reasoning."""

    def __init__(self, recorder: TurnTraceRecorder):
        super().__init__()
        self.recorder = recorder
        self.model_calls = 0
        self._pending_started: float | None = None
        self._pending_request: dict[str, Any] | None = None

    async def before_model_call(self, ctx: AgentCallbackContext) -> None:
        self.model_calls += 1
        self._pending_started = time.monotonic()
        inputs = getattr(ctx, 'inputs', None)
        msgs = getattr(inputs, 'messages', None) if inputs is not None else None
        tools = getattr(inputs, 'tools', None) if inputs is not None else None
        self._pending_request = {
            'call_index': self.model_calls,
            **_summarize_request_messages(msgs),
            'tool_count': len(tools) if isinstance(tools, (list, tuple)) else None,
        }

    async def after_model_call(self, ctx: AgentCallbackContext) -> None:
        latency_ms = round((time.monotonic() - self._pending_started) * 1000.0, 2) if self._pending_started is not None else None
        req = self._pending_request or {'call_index': self.model_calls}
        self._pending_started = None
        self._pending_request = None
        resp = _extract_model_response_fields(ctx)
        usage = _extract_response_usage(ctx)
        self.recorder.record('model.call', {
            'call_index': req.get('call_index', self.model_calls),
            'request_summary': req,
            'response_summary': {
                'status_code': resp['status_code'],
                'finish_reason': resp['finish_reason'],
                'content_chars': len(resp['content']) if isinstance(resp['content'], str) else 0,
                'reasoning_chars': len(resp['reasoning_content']) if isinstance(resp['reasoning_content'], str) else 0,
                'tool_call_count': len(resp['tool_calls']),
                'tool_calls': resp['tool_calls'],
                'usage': usage,
                'latency_ms': latency_ms,
            },
        })
        if resp['content'] or resp['reasoning_content'] or resp['tool_calls']:
            self.recorder.record('assistant.message', {
                'call_index': req.get('call_index', self.model_calls),
                'content': resp['content'],
                'reasoning_content': resp['reasoning_content'],
                'tool_calls': resp['tool_calls'],
                'finish_reason': resp['finish_reason'],
            })


class FactoryDuplicateToolCallRail(DeepAgentRail):
    """Nudge a looping model only while identical calls return the same result."""

    def __init__(self, *, max_repeats: int | None = None, trace_recorder: TurnTraceRecorder | None = None):
        super().__init__()
        if max_repeats is None:
            try:
                max_repeats = int(os.environ.get('FACTORY_MAX_DUPLICATE_TOOL_CALLS', '3'))
            except ValueError:
                max_repeats = 3
        self.max_repeats = max(int(max_repeats), 2)
        self._seen_counts: dict[str, tuple[bytes, int]] = {}
        self.triggered_count = 0
        self.trace_recorder = trace_recorder

    async def before_invoke(self, ctx: AgentCallbackContext) -> None:
        self._seen_counts.clear()

    @staticmethod
    def _fingerprint(inputs) -> str | None:
        call = getattr(inputs, 'tool_call', None)
        name = getattr(inputs, 'tool_name', None) or (
            call.get('name') if isinstance(call, dict) else getattr(call, 'name', None)
        )
        args = getattr(inputs, 'tool_args', None)
        if args is None:
            args = (
                call.get('arguments') if isinstance(call, dict) else getattr(call, 'arguments', None)
            )
        if not name:
            return None
        try:
            args_key = json.dumps(args, sort_keys=True, default=str) if not isinstance(args, str) else args
        except Exception:
            args_key = str(args)
        return f'{name}:{args_key}'

    async def after_tool_call(self, ctx: AgentCallbackContext) -> None:
        inputs = getattr(ctx, 'inputs', None)
        if inputs is None:
            return
        fp = self._fingerprint(inputs)
        if fp is None:
            return
        # A status poll, read after edit or retry can return new evidence.
        message = getattr(inputs, 'tool_msg', None)
        result = getattr(inputs, 'tool_result', None)
        content = getattr(message, 'content', None)
        digest = hashlib.sha256(_json([result, content]).encode()).digest()
        previous, repeats = self._seen_counts.get(fp, (None, 0))
        count = repeats + 1 if digest == previous else 1
        self._seen_counts[fp] = (digest, count)
        if count <= self.max_repeats:
            return
        self.triggered_count += 1
        notice = (
            f'[FactoryDuplicateToolCallRail] Identical tool call repeated {count} times in this turn. '
            'You already have this result in context. Do NOT repeat it again: proceed to edit files, '
            'submit your patch / node_check, or commit your final response now.'
        )
        inputs.tool_result = notice
        if message is not None:
            message.content = notice
        if self.trace_recorder is not None:
            self.trace_recorder.record('rail.duplicate_tool_call', {
                'fingerprint': fp[:500],
                'repeat_count': count,
                'max_repeats': self.max_repeats,
                'notice': notice,
            })


class FactoryUsageCaptureRail(DeepAgentRail):
    """Accumulate normalized token usage across model calls from OpenAI and Codex schemas."""

    def __init__(self):
        super().__init__()
        self.input_tokens = 0
        self.output_tokens = 0
        self.cached_input_tokens = 0
        self.total_tokens = 0
        self.model_calls = 0
        self._observed = False

    async def after_model_call(self, ctx: AgentCallbackContext) -> None:
        raw = _extract_response_usage(ctx)
        if not raw:
            return
        extra = raw.get('model_extra') if isinstance(raw.get('model_extra'), dict) else {}
        data = {**extra, **raw} if extra else raw

        in_tok = _nonneg_int(data.get('input_tokens'))
        if in_tok is None:
            in_tok = _nonneg_int(data.get('prompt_tokens'))
        out_tok = _nonneg_int(data.get('output_tokens'))
        if out_tok is None:
            out_tok = _nonneg_int(data.get('completion_tokens'))
        tot_tok = _nonneg_int(data.get('total_tokens'))

        in_details = (
            _usage_mapping(data.get('prompt_tokens_details'))
            or _usage_mapping(data.get('input_tokens_details'))
            or _usage_mapping(data.get('input_token_details'))
            or {}
        )
        cached_tok = None
        for val in (
            data.get('cached_input_tokens'),
            data.get('cached_tokens'),
            data.get('cache_read_input_tokens'),
            data.get('cache_read_tokens'),
            data.get('cache_tokens'),
            in_details.get('cached_tokens'),
            in_details.get('cached_input_tokens'),
            in_details.get('cache_read_tokens'),
            in_details.get('cache_read_input_tokens'),
        ):
            parsed = _nonneg_int(val)
            if parsed is not None:
                cached_tok = parsed
                break

        if in_tok is None and out_tok is None and tot_tok is None and cached_tok is None:
            return

        self._observed = True
        self.model_calls += 1
        self.input_tokens += in_tok or 0
        self.output_tokens += out_tok or 0
        self.cached_input_tokens += cached_tok or 0
        self.total_tokens += tot_tok if tot_tok is not None else ((in_tok or 0) + (out_tok or 0))

    def summary(self) -> dict[str, int]:
        if not self._observed:
            return {}
        return {
            'input_tokens': self.input_tokens,
            'output_tokens': self.output_tokens,
            'cached_input_tokens': self.cached_input_tokens,
            'total_tokens': self.total_tokens,
        }


class FactoryDecisionWrapUpRail(DeepAgentRail):
    """Soft step budget rail that nudges the agent to commit its decision before hitting max_iterations."""

    def __init__(self, *, role: str, soft_budget: int, trace_recorder: TurnTraceRecorder | None = None):
        super().__init__()
        self.role = role
        self.soft_budget = max(int(soft_budget), 2)
        self.model_calls = 0
        self.wrap_up_injected = False
        self.final_nudge_injected = False
        self.trace_recorder = trace_recorder

    async def before_model_call(self, ctx: AgentCallbackContext) -> None:
        self.model_calls += 1
        remaining = self.soft_budget - self.model_calls
        if remaining <= 2 and not self.wrap_up_injected:
            self.wrap_up_injected = True
            nudge = (
                f'[FactoryDecisionWrapUpRail] You have {max(remaining, 1)} soft-budget step(s) left in this {self.role} turn. '
                + ('Stop exploring. Submit the Scheduler decision with the appropriate tool now. For initial '
                   'binding-only proposals send final with only ccs. Use remaining calls to repair any refusal.'
                   if self.role == 'scheduler' else
                   'Stop exploratory searches, publish your gathered evidence, submit required node_check calls, '
                   'and commit your final response now.')
            )
            inputs = getattr(ctx, 'inputs', None)
            msgs = getattr(inputs, 'messages', None) if inputs is not None else None
            if isinstance(msgs, list):
                msgs.append(_system_message_for(msgs, nudge))
            if self.trace_recorder is not None:
                self.trace_recorder.record('rail.decision_wrap_up', {
                    'kind': 'wrap_up',
                    'role': self.role,
                    'model_calls': self.model_calls,
                    'soft_budget': self.soft_budget,
                    'remaining': remaining,
                    'notice': nudge,
                })
        elif remaining <= -2 and not self.final_nudge_injected:
            self.final_nudge_injected = True
            nudge = (
                f'[FactoryDecisionWrapUpRail] CRITICAL: This {self.role} turn is about to hit its hard iteration limit. '
                'Do NOT call any more search/read tools. Immediately emit your final structured decision now.'
            )
            inputs = getattr(ctx, 'inputs', None)
            msgs = getattr(inputs, 'messages', None) if inputs is not None else None
            if isinstance(msgs, list):
                msgs.append(_system_message_for(msgs, nudge))
            if self.trace_recorder is not None:
                self.trace_recorder.record('rail.decision_wrap_up', {
                    'kind': 'final_nudge',
                    'role': self.role,
                    'model_calls': self.model_calls,
                    'soft_budget': self.soft_budget,
                    'remaining': remaining,
                    'notice': nudge,
                })


_TOOL_CALL_500_RECOVERY_HINT = (
    '[FactoryToolCallRecovery] The previous model response failed with HTTP 500 during server-side '
    'response/tool-call parsing (commonly caused by embedding a large or multi-line markdown/code '
    'document inside a single JSON tool-call string argument). Keep every JSON tool-call string '
    'argument short and concise (< 1,500 chars) without raw multi-line markdown or code blocks. '
    'Without a file writer use compact single-paragraph inline JSON and escape quotes and newlines. '
    'If a file writer is available, write large reports inside FACTORY_WORKSPACE first and '
    'publish it by path with factory.evidence.publish(type="artifact", record={"path": "<file>", '
    '"media_type": "text/markdown"}). For node evidence, link the artifact in an observation with '
    'values.node_id and source_artifacts=[artifact_id], then cite its obs_id in refs.evidence_ids.'
)


def _system_message_for(messages: list[Any], content: str) -> Any:
    """Create a system message matching the element type of ``messages`` (BaseMessage vs dict)."""
    if messages and not isinstance(messages[0], dict):
        try:
            from openjiuwen.core.foundation.llm.schema.message import SystemMessage
            return SystemMessage(content=content)
        except Exception:
            pass
    return {'role': 'system', 'content': content}


def _append_recovery_message(messages: Any, hint: str) -> Any:
    """Return a copy of messages with a recovery system hint appended (without mutating caller state)."""
    if isinstance(messages, str):
        return f'{messages}\n\n{hint}'
    if isinstance(messages, list):
        updated = list(messages)
        updated.append(_system_message_for(updated, hint))
        return updated
    return messages


class _TransportRetryModel(Model):
    _trace_recorder: TurnTraceRecorder | None = None

    async def invoke(self, *args, **kwargs):
        invoke = super().invoke
        call_args = list(args)
        call_kwargs = dict(kwargs)
        injected_recovery = False
        recorder = getattr(self, '_trace_recorder', None)

        def _on_retry(attempt: int, exc: BaseException) -> None:
            nonlocal injected_recovery
            did_inject = False
            temp_override = None
            if not injected_recovery and is_server_500_error(exc):
                injected_recovery = True
                did_inject = True
                if call_args:
                    call_args[0] = _append_recovery_message(call_args[0], _TOOL_CALL_500_RECOVERY_HINT)
                elif 'messages' in call_kwargs:
                    call_kwargs['messages'] = _append_recovery_message(
                        call_kwargs['messages'], _TOOL_CALL_500_RECOVERY_HINT
                    )
                # Nudge temperature slightly above 0 on retry so greedy decoding does not repeat the exact
                # same malformed/oversized tool call.
                current_temp = call_kwargs.get('temperature')
                if current_temp is None or (isinstance(current_temp, (int, float)) and current_temp < 0.2):
                    call_kwargs['temperature'] = 0.2
                    temp_override = 0.2
            if recorder is not None:
                recorder.record('model.transport_retry', {
                    'attempt': attempt,
                    'error_type': type(exc).__name__,
                    'status_code': _extract_http_status_code(exc),
                    'error_detail': str(exc)[:500],
                    'recovery_hint_injected': did_inject,
                    'temperature_override': temp_override,
                })

        try:
            return await retry_model_call(lambda: invoke(*call_args, **call_kwargs), on_retry=_on_retry)
        except Exception as exc:
            if recorder is not None:
                recorder.record('model.call_error', {
                    'error_type': type(exc).__name__,
                    'status_code': _extract_http_status_code(exc),
                    'error_detail': str(exc)[:500],
                })
            raise


def build_openai_model(
    api_key: str,
    base_url: str,
    model_name: str,
    *,
    temperature: float | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    use_shared_http_client: bool = True,
    retry_transport: bool = False,
    trace_recorder: TurnTraceRecorder | None = None,
) -> Model:
    """Build an openjiuwen Model pointing strictly at an OpenAI-compatible completions endpoint."""
    client_kwargs: dict[str, Any] = dict(
        client_id=f'factory-openai-{uuid.uuid4().hex[:8]}',
        client_provider='OpenAI',
        api_key=api_key,
        api_base=base_url,
        verify_ssl=True,
        # The SDK client cache keys on endpoint and credentials, without retry policy.
        use_shared_llm_http_client=use_shared_http_client and not retry_transport,
    )
    if timeout is not None:
        client_kwargs['timeout'] = float(timeout)
    else:
        client_kwargs['timeout'] = DEFAULT_MODEL_TIMEOUT_S
    if retry_transport:
        # The Factory owns this retry budget, including connection and timeout failures.
        client_kwargs['max_retries'] = 0
    elif max_retries is not None:
        client_kwargs['max_retries'] = int(max_retries)
    req_kwargs: dict[str, Any] = dict(model=model_name)
    if temperature is not None:
        req_kwargs['temperature'] = float(temperature)
    model_type = _TransportRetryModel if retry_transport else Model
    instance = model_type(
        model_client_config=ModelClientConfig(**client_kwargs),
        model_config=ModelRequestConfig(**req_kwargs),
    )
    if retry_transport and trace_recorder is not None:
        object.__setattr__(instance, '_trace_recorder', trace_recorder)
    return instance


def build_factory_deep_agent(
    *,
    role: str,
    api_key: str,
    base_url: str,
    model_name: str,
    system_prompt: str,
    tools: list[Any] | None = None,
    max_iterations: int | None = None,
    soft_budget: int | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    use_shared_http_client: bool = True,
    retry_transport: bool = False,
    max_tool_output_bytes: int = DEFAULT_MAX_TOOL_OUTPUT_BYTES,
    agent_id: str | None = None,
    enable_task_planning: bool | None = None,
    progressive_tool_enabled: bool = False,
    parallel_tool_calls: bool | None = None,
    delta_sessions_active: bool | None = None,
    trace_recorder: TurnTraceRecorder | None = None,
) -> tuple[DeepAgent, list[DeepAgentRail]]:
    """Construct a configured `openjiuwen.harness.deep_agent.DeepAgent` for any Factory role."""
    model = build_openai_model(
        api_key,
        base_url,
        model_name,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        use_shared_http_client=use_shared_http_client,
        retry_transport=retry_transport,
        trace_recorder=trace_recorder,
    )
    if max_iterations is None:
        if role == 'actor':
            max_iterations = ACTOR_HARD_BUDGET
        elif role == 'scheduler':
            max_iterations = SCHEDULER_HARD_BUDGET
        else:
            max_iterations = 8
    if soft_budget is None:
        if role == 'actor':
            soft_budget = ACTOR_SOFT_BUDGET
        elif role == 'scheduler':
            soft_budget = SCHEDULER_SOFT_BUDGET
        else:
            soft_budget = max(max_iterations - 1, 2)
    if int(max_iterations) >= 8:
        soft_budget = min(int(soft_budget), max(int(max_iterations) - 6, 2))

    compaction_rail = FactoryReceiptCompactionRail(max_output_bytes=max_tool_output_bytes)
    wrap_up_rail = FactoryDecisionWrapUpRail(role=role, soft_budget=soft_budget, trace_recorder=trace_recorder)
    dup_rail = FactoryDuplicateToolCallRail(trace_recorder=trace_recorder)
    usage_rail = FactoryUsageCaptureRail()
    rails: list[DeepAgentRail] = [compaction_rail, dup_rail, wrap_up_rail, usage_rail]
    if trace_recorder is not None:
        rails.append(FactoryTraceCaptureRail(trace_recorder))
    use_delta_sessions = (
        delta_sessions_active is True
        or (delta_sessions_active is None and _agy_delta_sessions_enabled() and _is_agy_route(model_name))
    )
    if role in ('scheduler', 'actor') and not use_delta_sessions:
        from openjiuwen.core.context_engine import ToolResultWindowProcessorConfig
        from openjiuwen.harness.rails.context_engineer import ContextProcessorRail

        # Bound accumulated reads, including parallel batches. Factory owns the
        # receipts, so keep min_offload_chars strictly above max_output_bytes so
        # openjiuwen's ToolResultWindowProcessor takes _compact_small_result
        # (in-memory trim to small_result_trim_size=480) instead of writing
        # second workspace offload files.
        window = ToolResultWindowProcessorConfig(
            tool_names=[
                'cc_call', 'cc_describe', 'cc_source_find', 'cc_source_recheck_ranges',
                'cc_read_receipt', 'cc_list',
                'cc_material', 'cc_source_edit', 'cc_source_apply_input', 'cc_artifact',
            ],
            keep_last_k=4,
            min_offload_chars=max(compaction_rail.max_output_bytes, DEFAULT_MAX_TOOL_OUTPUT_BYTES) + 1,
            small_result_trim_size=480,
        )
        rails.append(ContextProcessorRail(preset=False, processors=('ToolResultWindowProcessor', window)))

    card = AgentCard(id=agent_id or f'factory-{role}-{uuid.uuid4().hex[:12]}', name=role)
    planning_on = bool(enable_task_planning) if enable_task_planning is not None else False
    use_parallel = _env_bool('FACTORY_PARALLEL_TOOL_CALLS', default=True) if parallel_tool_calls is None else bool(parallel_tool_calls)
    agent = create_deep_agent(
        model,
        card=card,
        system_prompt=system_prompt,
        tools=list(tools or ()),
        rails=rails,
        max_iterations=int(max_iterations),
        enable_task_planning=planning_on,
        enable_read_image_multimodal=False,
        parallel_tool_calls=use_parallel,
        enable_security_rail=False,
        enable_model_anomaly_detection_rail=True,
        enable_tool_resilience_rail=True,
        # Factory roles get their tool authority from the host-issued CC catalog.
        enable_sys_operation=False,
        progressive_tool_enabled=bool(progressive_tool_enabled and tools and len(tools) > 10),
        auto_create_workspace=False,
    )
    return agent, rails


async def invoke_factory_deep_agent(
    *,
    role: str,
    api_key: str,
    base_url: str,
    model_name: str,
    system_prompt: str,
    query: str,
    session_id: str,
    tools: list[Any] | None = None,
    max_iterations: int | None = None,
    soft_budget: int | None = None,
    temperature: float | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    use_shared_http_client: bool = True,
    retry_transport: bool = False,
    max_tool_output_bytes: int = DEFAULT_MAX_TOOL_OUTPUT_BYTES,
    agent_id: str | None = None,
    parallel_tool_calls: bool | None = None,
    delta_sessions_active: bool | None = None,
    trace_path: str | Path | None = None,
    trace_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build, invoke, and cleanly dispose a `DeepAgent` for a single Factory turn."""
    recorder: TurnTraceRecorder | None = None
    if trace_path is not None:
        meta = {
            'role': role,
            'session_id': session_id,
            'model_name': model_name,
            'base_url': base_url,
            **(trace_meta or {}),
        }
        recorder = TurnTraceRecorder(
            trace_path,
            metadata=meta,
            extra_secrets=(api_key,) if api_key and api_key != 'not-required' else (),
        )
    agent, rails = build_factory_deep_agent(
        role=role,
        api_key=api_key,
        base_url=base_url,
        model_name=model_name,
        system_prompt=system_prompt,
        tools=tools,
        max_iterations=max_iterations,
        soft_budget=soft_budget,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        use_shared_http_client=use_shared_http_client,
        retry_transport=retry_transport,
        max_tool_output_bytes=max_tool_output_bytes,
        agent_id=agent_id,
        parallel_tool_calls=parallel_tool_calls,
        delta_sessions_active=delta_sessions_active,
        trace_recorder=recorder,
    )
    if role == 'scheduler':
        bounded_query = compact_text_payload(query, max_bytes=max(max_tool_output_bytes * 2, 16384))
    elif role == 'actor':
        bounded_query = compact_text_payload(query, max_bytes=max(max_tool_output_bytes * 4, 32768))
    else:
        bounded_query = query
    dup_rail = next((r for r in rails if isinstance(r, FactoryDuplicateToolCallRail)), None)
    wrap_rail = next((r for r in rails if isinstance(r, FactoryDecisionWrapUpRail)), None)
    usage_rail = next((r for r in rails if isinstance(r, FactoryUsageCaptureRail)), None)
    trace_rail = next((r for r in rails if isinstance(r, FactoryTraceCaptureRail)), None)
    if recorder is not None:
        tool_names = [
            getattr(getattr(t, 'card', None), 'name', None) or getattr(t, 'name', None) or str(t)
            for t in (tools or ())
        ]
        recorder.record('turn.start', {
            'system_prompt': system_prompt,
            'query': query,
            'bounded_query': bounded_query,
            'query_compacted': bounded_query != query,
            'max_iterations': max_iterations,
            'soft_budget': wrap_rail.soft_budget if wrap_rail is not None else soft_budget,
            'tool_names': tool_names,
        })
    started = time.monotonic()
    result: Any = None
    turn_error: str | None = None
    try:
        result = await agent.invoke({'query': bounded_query, 'conversation_id': session_id})
    except Exception as exc:
        turn_error = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        if recorder is not None:
            usage_summary = usage_rail.summary() if usage_rail is not None else {}
            recorder.record('turn.end', {
                'result_type': result.get('result_type') if isinstance(result, dict) else None,
                'output': result.get('output') if isinstance(result, dict) else None,
                'usage': usage_summary or None,
                'error': turn_error,
                'model_calls': trace_rail.model_calls if trace_rail is not None else 0,
                'duplicate_rail_triggers': dup_rail.triggered_count if dup_rail is not None else 0,
                'wrap_up_injected': wrap_rail.wrap_up_injected if wrap_rail is not None else False,
                'final_nudge_injected': wrap_rail.final_nudge_injected if wrap_rail is not None else False,
                'elapsed_s': round(time.monotonic() - started, 3),
            })
    if isinstance(result, dict) and usage_rail is not None:
        usage = usage_rail.summary()
        if usage:
            result = {**result, 'usage': usage}
    return result
