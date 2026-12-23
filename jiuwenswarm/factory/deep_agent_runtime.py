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

from collections import Counter
from collections.abc import Mapping
import copy
import dataclasses
import json
import os
from typing import Any
import uuid

from openjiuwen.core.foundation.llm import Model, ModelClientConfig, ModelRequestConfig
from openjiuwen.core.single_agent import AgentCard
from openjiuwen.harness import create_deep_agent
from openjiuwen.harness.deep_agent import DeepAgent
from openjiuwen.harness.rails.base import AgentCallbackContext, DeepAgentRail

from .agent_runtime import MAX_TOOL_OUTPUT_BYTES as DEFAULT_MAX_TOOL_OUTPUT_BYTES
from .transport import is_server_500_error, retry_model_call
SCHEDULER_SOFT_BUDGET = 12
SCHEDULER_HARD_BUDGET = 24
ACTOR_SOFT_BUDGET = 54
ACTOR_HARD_BUDGET = 64
DEFAULT_MODEL_TIMEOUT_S = 180.0
# Safe decoded-UTF-8 `messages` byte cap for `agy.exe 1.6.2` (~192 KiB CLI wall;
# `agy_relay.py` enforces 176,000 B total prompt, leaving ~40 KiB headroom for tools).
DEFAULT_AGY_MAX_REQUEST_BYTES = 135_000
AGY_TOTAL_ENVELOPE_BYTES = 174_000
# Non-budget-managed fallback window must stay strictly above parallel tool batches
# (`factory_api.MAX_PARALLEL_TOOL_CALLS == 8`) so current-turn results are never evicted pre-read.
DEFAULT_TOOL_WINDOW_KEEP_LAST_K = 16
_MAX_DIGEST_REFS = 16
_MAX_DIGEST_REF_CHARS = 72
_REF_FIELD_NAMES = ('receipt_id', 'receipt_path', 'artifact_id', 'evidence_id', 'node_id', 'path', 'file')
_CALL_PATH_KEYS = ('path', 'file', 'rel_path', 'filename')
_CALL_LINE_KEYS = ('start_line', 'line', 'offset')
_CALL_QUERY_KEYS = ('literal', 'query', 'pattern', 'symbol', 'key')


class RequestBudgetExceededError(ValueError):
    """Raised when pinned messages/tools or the latest exchange cannot fit the request byte budget."""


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
    'request_id', 'package_id', 'attempt_id', 'call', 'key', 'release', 'capability',
    'result', 'error', 'reason', 'objective', 'preliminary', 'draft_final', 'outputs', 'brief',
    'assessment', 'findings', 'failures', 'problems', 'summary', 'missing', 'inputs',
    'actor_kits', 'eligible_ccs', 'criteria', 'node',
)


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


class FactoryDecisionWrapUpRail(DeepAgentRail):
    """Soft step budget rail that nudges the agent to commit its decision before hitting max_iterations."""

    def __init__(self, *, role: str, soft_budget: int):
        super().__init__()
        self.role = role
        self.soft_budget = max(int(soft_budget), 2)
        self.model_calls = 0
        self.wrap_up_injected = False
        self.final_nudge_injected = False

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
                msgs.append({'role': 'system', 'content': nudge})
        elif remaining <= -2 and not self.final_nudge_injected:
            self.final_nudge_injected = True
            nudge = (
                f'[FactoryDecisionWrapUpRail] CRITICAL: This {self.role} turn is about to hit its hard iteration limit. '
                'Do NOT call any more search/read tools. Immediately emit your final structured decision now.'
            )
            inputs = getattr(ctx, 'inputs', None)
            msgs = getattr(inputs, 'messages', None) if inputs is not None else None
            if isinstance(msgs, list):
                msgs.append({'role': 'system', 'content': nudge})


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


def _utf8_json_bytes(value: Any) -> int:
    """Measure UTF-8 bytes matching `factory_api.py`'s `json.dumps(..., ensure_ascii=False)`."""
    return len(json.dumps(value, ensure_ascii=False, default=str).encode('utf-8'))


def _is_agy_route(model_name: str | None, source: Mapping[str, str]) -> bool:
    pinned = (source.get('FACTORY_PINNED_PROVIDER') or '').strip().lower()
    model = (model_name or source.get('FACTORY_AGENT_MODEL') or '').strip().lower()
    return pinned == 'agy' or model.startswith('agy/')


def resolve_max_request_bytes(
    model_name: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> int | None:
    """Resolve outbound serialized-message UTF-8 byte cap (`None` leaves non-agy routes unbounded)."""
    source = os.environ if env is None else env
    raw = source.get('FACTORY_AGENT_MAX_REQUEST_BYTES')
    if raw is not None and raw.strip():
        try:
            value = int(raw.strip())
        except ValueError as exc:
            raise ValueError(f'FACTORY_AGENT_MAX_REQUEST_BYTES must be a positive integer, got {raw!r}') from exc
        if value <= 0:
            raise ValueError(f'FACTORY_AGENT_MAX_REQUEST_BYTES must be positive, got {value}')
        return value
    if _is_agy_route(model_name, source):
        return DEFAULT_AGY_MAX_REQUEST_BYTES
    return None


def _tool_to_dict(tool: Any) -> dict[str, Any]:
    if isinstance(tool, dict):
        return tool
    params = getattr(tool, 'parameters', {})
    if hasattr(params, 'model_dump'):
        params = params.model_dump()
    return {
        'type': getattr(tool, 'type', 'function'),
        'function': {
            'name': getattr(tool, 'name', ''),
            'description': getattr(tool, 'description', ''),
            'parameters': params,
        },
    }


def _tool_call_to_dict(tc: Any) -> dict[str, Any]:
    if isinstance(tc, dict):
        return tc
    return {
        'id': getattr(tc, 'id', ''),
        'type': getattr(tc, 'type', 'function'),
        'function': {
            'name': getattr(tc, 'name', ''),
            'arguments': getattr(tc, 'arguments', ''),
        },
    }


def _msg_role(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get('role') or '').strip().lower()
    return str(getattr(msg, 'role', '') or '').strip().lower()


def _msg_content(msg: Any) -> Any:
    return msg.get('content') if isinstance(msg, dict) else getattr(msg, 'content', '')


def _msg_tool_calls(msg: Any) -> list[dict[str, Any]]:
    raw = msg.get('tool_calls') if isinstance(msg, dict) else getattr(msg, 'tool_calls', None)
    if not raw:
        return []
    return [_tool_call_to_dict(tc) for tc in raw]


def _msg_tool_call_id(msg: Any) -> str | None:
    raw = msg.get('tool_call_id') if isinstance(msg, dict) else getattr(msg, 'tool_call_id', None)
    return str(raw) if raw is not None else None


def _msg_to_dict(msg: Any) -> dict[str, Any]:
    if isinstance(msg, dict):
        return msg
    role = _msg_role(msg)
    out: dict[str, Any] = {'role': role, 'content': getattr(msg, 'content', '')}
    tcs = _msg_tool_calls(msg)
    if tcs:
        out['tool_calls'] = tcs
        reasoning = getattr(msg, 'reasoning_content', None)
        if reasoning:
            out['reasoning_content'] = reasoning
    if role == 'tool':
        out['tool_call_id'] = getattr(msg, 'tool_call_id', None)
    return out


def _clone_with_content(msg: Any, content: str) -> Any:
    if isinstance(msg, dict):
        return {**msg, 'content': content}
    if hasattr(msg, 'model_copy'):
        return msg.model_copy(update={'content': content})
    if dataclasses.is_dataclass(msg) and not isinstance(msg, type):
        return dataclasses.replace(msg, content=content)
    cloned = copy.copy(msg)
    setattr(cloned, 'content', content)
    return cloned


def _make_digest_message(sample: Any, text: str) -> Any:
    if isinstance(sample, dict):
        return {'role': 'user', 'content': text}
    try:
        from openjiuwen.core.foundation.llm.schema.message import UserMessage
        return UserMessage(content=text)
    except Exception:
        pass
    if dataclasses.is_dataclass(sample) and not isinstance(sample, type):
        return type(sample)(role='user', content=text)
    cloned = copy.copy(sample)
    setattr(cloned, 'role', 'user')
    setattr(cloned, 'content', text)
    if hasattr(cloned, 'tool_calls'):
        setattr(cloned, 'tool_calls', [])
    if hasattr(cloned, 'tool_call_id'):
        setattr(cloned, 'tool_call_id', None)
    return cloned


def _extract_refs_from_obj(obj: Any, refs: list[str], seen: set[str]) -> None:
    if len(refs) >= _MAX_DIGEST_REFS or not isinstance(obj, dict):
        return
    for key in _REF_FIELD_NAMES:
        val = obj.get(key)
        if isinstance(val, str):
            item = val.strip()
            if item and len(item) <= _MAX_DIGEST_REF_CHARS and item not in seen:
                seen.add(item)
                refs.append(f'{key}={item}')
                if len(refs) >= _MAX_DIGEST_REFS:
                    return


def _format_call_ref(tool_name: str, obj: Any) -> str | None:
    """Format a compact, general `(tool, path[:line]|query)` locator from parsed tool arguments."""
    if not isinstance(obj, dict):
        return None
    path_val = next(
        (str(obj[k]).strip() for k in _CALL_PATH_KEYS if isinstance(obj.get(k), str) and obj[k].strip()),
        '',
    )
    line_val = next(
        (
            str(obj[k])
            for k in _CALL_LINE_KEYS
            if isinstance(obj.get(k), int) and not isinstance(obj.get(k), bool) and obj[k] >= 0
        ),
        '',
    )
    query_val = next(
        (str(obj[k]).strip() for k in _CALL_QUERY_KEYS if isinstance(obj.get(k), str) and obj[k].strip()),
        '',
    )
    if not path_val and not query_val:
        return None
    parts: list[str] = []
    if path_val:
        parts.append(f'{path_val}:{line_val}' if line_val else path_val)
    if query_val:
        parts.append(f'q={query_val}')
    label = f'{tool_name}({",".join(parts)})'
    if len(label) > _MAX_DIGEST_REF_CHARS:
        label = label[: _MAX_DIGEST_REF_CHARS - 3] + '...'
    return label


def _format_compaction_digest(
    dropped_exchanges: list[list[Any]],
    budget_bytes: int,
    *,
    include_refs: bool = True,
) -> str:
    tool_counts: Counter[str] = Counter()
    call_ref_counts: Counter[str] = Counter()
    call_ref_order: list[str] = []
    result_refs: list[str] = []
    seen_result_refs: set[str] = set()
    omitted_msgs = 0

    for exchange in dropped_exchanges:
        omitted_msgs += len(exchange)
        for msg in exchange:
            for tc in _msg_tool_calls(msg):
                fn = tc.get('function') if isinstance(tc.get('function'), dict) else {}
                name = str(fn.get('name') or tc.get('name') or 'unknown')
                tool_counts[name] += 1
                if include_refs:
                    raw_args = fn.get('arguments')
                    parsed_args = _parse_json(raw_args) if isinstance(raw_args, str) else raw_args
                    call_ref = _format_call_ref(name, parsed_args)
                    if call_ref is not None:
                        if call_ref not in call_ref_counts:
                            call_ref_order.append(call_ref)
                        call_ref_counts[call_ref] += 1
                    elif len(result_refs) < _MAX_DIGEST_REFS:
                        _extract_refs_from_obj(parsed_args, result_refs, seen_result_refs)
            if include_refs and len(result_refs) < _MAX_DIGEST_REFS and _msg_role(msg) == 'tool':
                content = _msg_content(msg)
                parsed = _parse_json(content) if isinstance(content, str) else content
                _extract_refs_from_obj(parsed, result_refs, seen_result_refs)

    combined_refs: list[str] = []
    if include_refs:
        # Prioritize repeated/distinct call locators first so the model avoids re-reading unchanged ranges.
        for ref in call_ref_order[:_MAX_DIGEST_REFS]:
            hits = call_ref_counts[ref]
            combined_refs.append(f'{ref} x{hits}' if hits > 1 else ref)
        for rref in result_refs:
            if len(combined_refs) >= _MAX_DIGEST_REFS:
                break
            combined_refs.append(rref)

    total_calls = sum(tool_counts.values())
    if total_calls:
        counts_str = ', '.join(
            f'{name} x{count}'
            for name, count in sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        )
        if len(tool_counts) > 12:
            counts_str += f', +{len(tool_counts) - 12} more'
        refs_part = f'; refs: {", ".join(combined_refs)}' if combined_refs else ''
        return (
            f'[context_compacted: {len(dropped_exchanges)} older tool exchanges '
            f'({total_calls} calls: {counts_str}; omitted_messages={omitted_msgs}) '
            f'omitted to fit {budget_bytes}B request budget{refs_part}. '
            'Use receipts or narrower queries rather than repeating identical broad searches.]'
        )
    return (
        f'[context_compacted: {len(dropped_exchanges)} older exchanges '
        f'(omitted_messages={omitted_msgs}) omitted to fit {budget_bytes}B request budget. '
        'Use concise queries or retained receipts/artifacts.]'
    )


def _group_exchanges(messages: list[Any]) -> tuple[list[list[Any]], list[Any]]:
    """Split non-pinned messages into atomic exchanges (preserving assistant+tool pairs) and system notes."""
    exchanges: list[list[Any]] = []
    system_notes: list[Any] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        role = _msg_role(msg)
        if role in ('system', 'developer'):
            system_notes.append(msg)
            i += 1
            continue
        if role == 'assistant' and _msg_tool_calls(msg):
            group = [msg]
            i += 1
            while i < n and _msg_role(messages[i]) == 'tool':
                group.append(messages[i])
                i += 1
            exchanges.append(group)
            continue
        exchanges.append([msg])
        i += 1
    return exchanges, system_notes


def _trim_tool_content_to_wire_delta(msg: Any, max_wire_delta: int) -> Any:
    """Trim a single tool message's content so its serialized JSON overhead fits `max_wire_delta`."""
    content = tool_payload_text(_msg_content(msg))
    empty_bytes = _utf8_json_bytes(_msg_to_dict(_clone_with_content(msg, '')))
    receipt_ref = _msg_tool_call_id(msg)
    if max_wire_delta <= 0:
        return _clone_with_content(msg, '{}')
    cap = min(_byte_length(content), max_wire_delta)
    while cap >= 2:
        compacted = compact_text_payload(content, max_bytes=cap, receipt_ref=receipt_ref)
        candidate = _clone_with_content(msg, compacted)
        delta = _utf8_json_bytes(_msg_to_dict(candidate)) - empty_bytes
        if delta <= max_wire_delta:
            return candidate
        next_cap = cap - max(64, (delta - max_wire_delta)) if cap > 128 else cap // 2
        cap = min(next_cap, cap - 1)
    return _clone_with_content(msg, '{}')


def _tighten_exchange_tool_results(
    pinned_head: list[Any],
    digest_msgs: list[Any],
    exchange: list[Any],
    tail_notes: list[Any],
    effective_budget: int,
) -> list[Any] | None:
    """Smoothly trim oversized tool results inside the latest exchange while preserving tool_call_id pairs."""
    tool_indices = [idx for idx, msg in enumerate(exchange) if _msg_role(msg) == 'tool']
    if not tool_indices:
        return None
    skeleton = list(exchange)
    for idx in tool_indices:
        skeleton[idx] = _clone_with_content(exchange[idx], '')
    base_bytes = _utf8_json_bytes([_msg_to_dict(m) for m in (*pinned_head, *digest_msgs, *skeleton, *tail_notes)])
    remaining = effective_budget - base_bytes
    if remaining < len(tool_indices) * 2:
        return None

    deltas = []
    for idx in tool_indices:
        msg = exchange[idx]
        empty_b = _utf8_json_bytes(_msg_to_dict(skeleton[idx]))
        full_b = _utf8_json_bytes(_msg_to_dict(msg))
        deltas.append((full_b - empty_b, idx))

    new_exchange = list(exchange)
    deltas.sort(key=lambda item: (item[0], item[1]))
    left = len(deltas)
    for delta, idx in deltas:
        share = remaining // left
        if delta <= share:
            remaining -= delta
        else:
            trimmed = _trim_tool_content_to_wire_delta(exchange[idx], share)
            trimmed_delta = (
                _utf8_json_bytes(_msg_to_dict(trimmed))
                - _utf8_json_bytes(_msg_to_dict(skeleton[idx]))
            )
            new_exchange[idx] = trimmed
            remaining -= trimmed_delta
        left -= 1

    assembled = [*pinned_head, *digest_msgs, *new_exchange, *tail_notes]
    if _utf8_json_bytes([_msg_to_dict(m) for m in assembled]) <= effective_budget:
        return assembled
    return None


def compact_messages_to_budget(
    messages: Any,
    max_request_bytes: int,
    *,
    keep_recent_exchanges: int = 1,
    tools: Any = None,
    max_total_bytes: int | None = None,
) -> Any:
    """Bound serialized `messages` JSON to UTF-8 byte budget without mutating caller inputs or orphaning tool pairs."""
    if max_request_bytes <= 0:
        raise ValueError(f'max_request_bytes must be positive, got {max_request_bytes}')

    tools_bytes = 0
    effective_budget = int(max_request_bytes)
    if max_total_bytes is not None:
        if tools:
            tools_bytes = _utf8_json_bytes([_tool_to_dict(t) for t in tools])
        remaining_for_messages = int(max_total_bytes) - tools_bytes
        if remaining_for_messages <= 2:
            raise RequestBudgetExceededError(
                f'Serialized tools ({tools_bytes}B) leave no room inside {max_total_bytes}B total request budget'
            )
        effective_budget = min(effective_budget, remaining_for_messages)

    if isinstance(messages, str):
        actual = _utf8_json_bytes(messages)
        if actual <= effective_budget:
            return messages
        raise RequestBudgetExceededError(
            f'Serialized prompt ({actual}B) exceeds {effective_budget}B request budget (tools={tools_bytes}B)'
        )
    if not isinstance(messages, list):
        return messages

    msg_dicts = [_msg_to_dict(m) for m in messages]
    if _utf8_json_bytes(msg_dicts) <= effective_budget:
        return list(messages)

    idx = 0
    while idx < len(messages) and _msg_role(messages[idx]) in ('system', 'developer'):
        idx += 1
    pinned_head = list(messages[:idx])
    if idx < len(messages) and _msg_role(messages[idx]) == 'user':
        pinned_head.append(messages[idx])
        idx += 1

    exchanges, tail_notes = _group_exchanges(messages[idx:])
    sample = messages[0] if messages else {}
    if not exchanges:
        pinned_bytes = _utf8_json_bytes([_msg_to_dict(m) for m in (*pinned_head, *tail_notes)])
        raise RequestBudgetExceededError(
            f'Pinned system/task messages ({pinned_bytes}B) exceed {effective_budget}B request budget '
            f'(tools={tools_bytes}B)'
        )

    # Precompute serialized byte lengths so scanning drop counts stays O(N).
    pinned_bytes = _utf8_json_bytes([_msg_to_dict(m) for m in (*pinned_head, *tail_notes)])
    exchange_inner_bytes = [
        sum(_utf8_json_bytes(d) for d in (_msg_to_dict(m) for m in ex)) + max(0, len(ex) - 1) * 2
        for ex in exchanges
    ]
    suffix_bytes = [0] * (len(exchanges) + 1)
    for pos in range(len(exchanges) - 1, -1, -1):
        extra = 2 if pos < len(exchanges) - 1 else 0
        suffix_bytes[pos] = exchange_inner_bytes[pos] + extra + suffix_bytes[pos + 1]

    min_keep = min(max(1, int(keep_recent_exchanges)), len(exchanges))
    max_drop = len(exchanges) - 1
    for drop_count in range(1, max_drop + 1):
        if len(exchanges) - drop_count < min_keep and drop_count < max_drop:
            # Prefer honoring keep_recent_exchanges before dropping down to the latest single exchange.
            continue
        digest_text = _format_compaction_digest(exchanges[:drop_count], effective_budget, include_refs=True)
        digest_msg = _make_digest_message(sample, digest_text)
        est = pinned_bytes + _utf8_json_bytes(_msg_to_dict(digest_msg)) + suffix_bytes[drop_count] + 4
        if est <= effective_budget + 128:
            candidate = [*pinned_head, digest_msg, *sum(exchanges[drop_count:], []), *tail_notes]
            if _utf8_json_bytes([_msg_to_dict(m) for m in candidate]) <= effective_budget:
                return candidate

    # If drop_count with keep_recent_exchanges didn't fit, allow dropping down to the single latest exchange.
    if min_keep > 1:
        for drop_count in range(len(exchanges) - min_keep + 1, max_drop + 1):
            digest_text = _format_compaction_digest(exchanges[:drop_count], effective_budget, include_refs=True)
            digest_msg = _make_digest_message(sample, digest_text)
            candidate = [*pinned_head, digest_msg, *sum(exchanges[drop_count:], []), *tail_notes]
            if _utf8_json_bytes([_msg_to_dict(m) for m in candidate]) <= effective_budget:
                return candidate

    # Still over budget with only the latest exchange kept: drop digest refs, then trim oversized tool results.
    dropped = exchanges[:-1]
    latest = exchanges[-1]
    digest_variants: list[list[Any]] = []
    if dropped:
        digest_variants.append([_make_digest_message(sample, _format_compaction_digest(dropped, effective_budget, include_refs=True))])
        digest_variants.append([_make_digest_message(sample, _format_compaction_digest(dropped, effective_budget, include_refs=False))])
    else:
        digest_variants.append([])

    for digest_msgs in digest_variants:
        candidate = [*pinned_head, *digest_msgs, *latest, *tail_notes]
        if _utf8_json_bytes([_msg_to_dict(m) for m in candidate]) <= effective_budget:
            return candidate
        tightened = _tighten_exchange_tool_results(pinned_head, digest_msgs, latest, tail_notes, effective_budget)
        if tightened is not None:
            return tightened

    actual_bytes = _utf8_json_bytes([_msg_to_dict(m) for m in (*pinned_head, *digest_variants[-1], *latest, *tail_notes)])
    latest_bytes = _utf8_json_bytes([_msg_to_dict(m) for m in latest])
    raise RequestBudgetExceededError(
        f'Request payload ({actual_bytes}B) exceeds {effective_budget}B budget even after compacting older '
        f'history and trimming tool results (pinned={pinned_bytes}B, latest_exchange={latest_bytes}B, tools={tools_bytes}B)'
    )


def _append_recovery_message(messages: Any, hint: str) -> Any:
    """Return a copy of messages with a recovery system hint appended (without mutating caller state)."""
    if isinstance(messages, str):
        return f'{messages}\n\n{hint}'
    if isinstance(messages, list):
        updated = list(messages)
        if updated and not isinstance(updated[0], dict):
            try:
                from openjiuwen.core.foundation.llm.schema.message import SystemMessage
                updated.append(SystemMessage(content=hint))
                return updated
            except Exception:
                pass
        updated.append({'role': 'system', 'content': hint})
        return updated
    return messages


class _RequestBudgetModel(Model):
    """Compact outbound request messages to a configured UTF-8 byte budget without mutating caller history."""

    def __init__(
        self,
        *args,
        max_request_bytes: int | None = None,
        max_total_bytes: int | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._max_request_bytes = max_request_bytes
        self._max_total_bytes = max_total_bytes

    def _apply_request_budget(
        self,
        call_args: list[Any],
        call_kwargs: dict[str, Any],
    ) -> tuple[list[Any], dict[str, Any]]:
        budget = getattr(self, '_max_request_bytes', None)
        if budget is None:
            return call_args, call_kwargs
        total_cap = getattr(self, '_max_total_bytes', None)
        tools = call_kwargs.get('tools')
        if call_args:
            new_args = list(call_args)
            new_args[0] = compact_messages_to_budget(
                call_args[0], budget, tools=tools, max_total_bytes=total_cap,
            )
            return new_args, call_kwargs
        if 'messages' in call_kwargs:
            new_kwargs = dict(call_kwargs)
            new_kwargs['messages'] = compact_messages_to_budget(
                call_kwargs['messages'], budget, tools=tools, max_total_bytes=total_cap,
            )
            return call_args, new_kwargs
        return call_args, call_kwargs

    async def invoke(self, *args, **kwargs):
        call_args, call_kwargs = self._apply_request_budget(list(args), dict(kwargs))
        return await super().invoke(*call_args, **call_kwargs)

    async def stream(self, *args, **kwargs):
        call_args, call_kwargs = self._apply_request_budget(list(args), dict(kwargs))
        async for chunk in super().stream(*call_args, **call_kwargs):
            yield chunk


class _TransportRetryModel(_RequestBudgetModel):
    async def invoke(self, *args, **kwargs):
        invoke = super().invoke
        call_args = list(args)
        call_kwargs = dict(kwargs)
        injected_recovery = False

        def _on_retry(_attempt: int, exc: BaseException) -> None:
            nonlocal injected_recovery
            if injected_recovery or not is_server_500_error(exc):
                return
            injected_recovery = True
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

        return await retry_model_call(lambda: invoke(*call_args, **call_kwargs), on_retry=_on_retry)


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
    max_request_bytes: int | None = None,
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
    explicit_env_budget = bool((os.environ.get('FACTORY_AGENT_MAX_REQUEST_BYTES') or '').strip())
    effective_budget = max_request_bytes if max_request_bytes is not None else resolve_max_request_bytes(model_name)
    max_total_bytes = (
        AGY_TOTAL_ENVELOPE_BYTES
        if (max_request_bytes is None and not explicit_env_budget and effective_budget is not None and _is_agy_route(model_name, os.environ))
        else None
    )
    model_type: type[Model] = _TransportRetryModel if retry_transport else (_RequestBudgetModel if effective_budget is not None else Model)
    model_kwargs: dict[str, Any] = dict(
        model_client_config=ModelClientConfig(**client_kwargs),
        model_config=ModelRequestConfig(**req_kwargs),
    )
    if issubclass(model_type, _RequestBudgetModel):
        model_kwargs['max_request_bytes'] = effective_budget
        model_kwargs['max_total_bytes'] = max_total_bytes
    return model_type(**model_kwargs)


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
    wrap_up_rail = FactoryDecisionWrapUpRail(role=role, soft_budget=soft_budget)
    rails: list[DeepAgentRail] = [compaction_rail, wrap_up_rail]
    budget_managed = getattr(model, '_max_request_bytes', None) is not None
    if role in ('scheduler', 'actor') and not budget_managed:
        from openjiuwen.core.context_engine import ToolResultWindowProcessorConfig
        from openjiuwen.harness.rails.context_engineer import ContextProcessorRail

        # Non-budget-managed fallback: keep strictly more results than a parallel batch
        # so ToolResultWindowProcessor never trims current-turn outputs before the model reads them.
        # When `_RequestBudgetModel` owns the total byte budget, it is the sole context trimmer.
        window = ToolResultWindowProcessorConfig(
            tool_names=['cc_call', 'cc_describe', 'cc_source_find', 'cc_source_recheck_ranges',
                        'cc_read_receipt', 'cc_list'],
            keep_last_k=DEFAULT_TOOL_WINDOW_KEEP_LAST_K, min_offload_chars=DEFAULT_MAX_TOOL_OUTPUT_BYTES + 1,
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
) -> dict[str, Any]:
    """Build, invoke, and cleanly dispose a `DeepAgent` for a single Factory turn."""
    agent, _rails = build_factory_deep_agent(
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
    )
    bounded_query = compact_text_payload(query, max_bytes=max(max_tool_output_bytes * 2, 16384)) if role == 'scheduler' else query
    return await agent.invoke({'query': bounded_query, 'conversation_id': session_id})
