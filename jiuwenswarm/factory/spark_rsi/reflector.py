"""Post-wave attribution & hardware tactic extractor (AGT_WAVE_REFLECTOR).

Consumes ``WaveAttributionCard`` ONLY (enforcing ``<= 8KB`` input ceiling, F12).
Validates 1-3 ``HardwareTacticEntry`` items for legal ``polarity`` and real
``evidence_node_ids`` present in ``card.valid_evidence_ids``. Retries malformed/
hallucinated LLM output at most once, failing closed (``REJECTED``) if still invalid.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Callable

from .contracts import (
    DEFAULT_DEMO_CAPSULES,
    HardwareTacticEntry,
    OutboxAckStatus,
    OutboxCommandType,
    TacticPolarity,
    WAVE_ATTRIBUTION_MAX_BYTES,
    WaveAttributionCard,
)

LlmExtractFn = Callable[[str, str | None], str | list[dict[str, Any]] | dict[str, Any]]
_FENCED_JSON = re.compile(r'```(?:json)?\s*(.*?)```', re.DOTALL)


@dataclass(frozen=True)
class ReflectionResult:
    status: str
    tactics: tuple[HardwareTacticEntry, ...]
    outbox_cmd_type: str | None
    tactic_write_payload: dict[str, Any] | None
    attempts: int
    error: str = ''


def _parse_raw_tactics(raw: str | list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = raw.get('tactics') if isinstance(raw.get('tactics'), list) else [raw]
    elif isinstance(raw, str):
        text = raw.strip()
        match = _FENCED_JSON.search(text)
        if match:
            text = match.group(1).strip()
        parsed = json.loads(text)
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get('tactics'), list):
            items = parsed['tactics']
        elif isinstance(parsed, dict):
            items = [parsed]
        else:
            raise ValueError('Reflector output JSON must be a list or object with "tactics"')
    else:
        raise TypeError('Unsupported reflector output type')

    if not 1 <= len(items) <= 3:
        raise ValueError(f'Reflector must produce 1..3 tactics, got {len(items)}')
    if not all(isinstance(x, dict) for x in items):
        raise ValueError('Each tactic entry must be a JSON object')
    return list(items)


def _validate_entries(
    raw_items: list[dict[str, Any]],
    *,
    wave_id: str,
    valid_evidence_ids: set[str],
) -> tuple[HardwareTacticEntry, ...]:
    if not valid_evidence_ids:
        raise ValueError('WaveAttributionCard contains zero valid_evidence_ids; cannot ground tactics')
    validated: list[HardwareTacticEntry] = []
    for idx, item in enumerate(raw_items):
        pol = str(item.get('polarity') or '').strip().upper()
        if pol not in {TacticPolarity.DO.value, TacticPolarity.AVOID.value, TacticPolarity.CONSTRAINT.value}:
            raise ValueError(f'Invalid polarity {pol!r} at index {idx}')
        ev_raw = item.get('evidence_node_ids') or item.get('evidence_ids')
        if not isinstance(ev_raw, (list, tuple)) or not ev_raw:
            raise ValueError(f'Missing evidence_node_ids at index {idx}')
        ev_ids = tuple(str(e).strip() for e in ev_raw if str(e).strip())
        if not ev_ids:
            raise ValueError(f'Empty evidence_node_ids at index {idx}')
        hallucinated = [e for e in ev_ids if e not in valid_evidence_ids]
        if hallucinated:
            raise ValueError(f'Hallucinated evidence_node_ids not in WaveAttributionCard: {hallucinated}')
        lesson = str(item.get('lesson') or '').strip()
        if not lesson:
            raise ValueError(f'Empty lesson at index {idx}')
        capsule_id = str(item.get('capsule_id') or item.get('cc') or DEFAULT_DEMO_CAPSULES[0]).strip()
        digest = hashlib.sha256(f'{wave_id}:{idx}:{pol}:{capsule_id}:{lesson}'.encode('utf-8')).hexdigest()[:10]
        tactic_id = str(item.get('tactic_id') or f'tactic-{wave_id}-{digest}')
        validated.append(
            HardwareTacticEntry(
                tactic_id=tactic_id,
                polarity=pol,
                capsule_id=capsule_id,
                hypothesis=str(item.get('hypothesis') or ''),
                lesson=lesson,
                evidence_node_ids=ev_ids,
                confidence=float(item.get('confidence', 0.9)),
                outcome=str(item.get('outcome') or ('promoted' if pol == 'DO' else 'gate_failed')),
                measured_tok_s=(
                    float(item['measured_tok_s'])
                    if item.get('measured_tok_s') is not None
                    else None
                ),
            )
        )
    return tuple(validated)


def _deterministic_card_distillation(card: WaveAttributionCard) -> list[dict[str, Any]]:
    """Deterministic fallback distillation grounded strictly on ``card`` facts."""
    items: list[dict[str, Any]] = []
    valid_set = set(card.valid_evidence_ids)
    for s in card.slot_outcomes:
        cid = str(s.get('candidate_id') or '')
        if cid not in valid_set:
            continue
        cc = str(s.get('capsule_id') or DEFAULT_DEMO_CAPSULES[0])
        if s.get('l3_status') == 'L3_PASS':
            spd = s.get('speedup_ratio')
            tok = s.get('candidate_tok_s')
            items.append(
                {
                    'polarity': TacticPolarity.DO.value,
                    'capsule_id': cc,
                    'hypothesis': f'Promote verified SM121 candidate {cid} on {cc}',
                    'lesson': (
                        f'Candidate {cid} passed L3 oracle on GB10 SM121 '
                        f'(speedup={spd}x, tok_s={tok}). Build incremental children on this branch.'
                    ),
                    'evidence_node_ids': [cid],
                    'outcome': 'promoted',
                    'measured_tok_s': tok,
                }
            )
        if len(items) >= 3:
            return items

    for f in card.failure_summaries:
        ev = next(
            (
                str(f.get(k))
                for k in ('diag_id', 'candidate_id', 'parent_id')
                if f.get(k) and str(f.get(k)) in valid_set
            ),
            None,
        )
        if ev is None:
            continue
        stage = str(f.get('stage') or 'FAIL')
        cc = str(f.get('capsule_id') or DEFAULT_DEMO_CAPSULES[0])
        summary = str(f.get('error_summary') or 'candidate rejected')
        items.append(
            {
                'polarity': TacticPolarity.AVOID.value,
                'capsule_id': cc,
                'hypothesis': f'Avoid repeating {stage} failure pattern on {cc}',
                'lesson': f'{stage} on {cc}: {summary}',
                'evidence_node_ids': [ev],
                'outcome': 'build_failed' if 'BUILD' in stage else 'gate_failed',
            }
        )
        if len(items) >= 3:
            break
    return items


def distill_wave_tactics(
    card: WaveAttributionCard,
    *,
    llm_extract_fn: LlmExtractFn | None = None,
    max_llm_retries: int = 1,
) -> ReflectionResult:
    """Distill 1-3 evidence-verified ``HardwareTacticEntry`` items from ``card`` (<= 8KB)."""
    card_json = card.to_json()
    raw_bytes = len(card_json.encode('utf-8'))
    if raw_bytes > WAVE_ATTRIBUTION_MAX_BYTES:
        raise ValueError(
            f'WaveAttributionCard size {raw_bytes} exceeds {WAVE_ATTRIBUTION_MAX_BYTES} byte limit'
        )

    valid_ids = set(card.valid_evidence_ids)
    if not valid_ids:
        return ReflectionResult(
            status=OutboxAckStatus.REJECTED.value,
            tactics=(),
            outbox_cmd_type=None,
            tactic_write_payload=None,
            attempts=0,
            error='WaveAttributionCard has no valid_evidence_ids',
        )

    if llm_extract_fn is None:
        synthesized = _deterministic_card_distillation(card)
        if not synthesized:
            return ReflectionResult(
                status=OutboxAckStatus.REJECTED.value,
                tactics=(),
                outbox_cmd_type=None,
                tactic_write_payload=None,
                attempts=1,
                error='No actionable outcomes in WaveAttributionCard',
            )
        entries = _validate_entries(synthesized, wave_id=card.wave_id, valid_evidence_ids=valid_ids)
        payload = {
            'wave_id': card.wave_id,
            'tactics': [e.to_dict() for e in entries],
        }
        return ReflectionResult(
            status=OutboxAckStatus.APPLIED.value,
            tactics=entries,
            outbox_cmd_type=OutboxCommandType.TACTIC_WRITE.value,
            tactic_write_payload=payload,
            attempts=1,
        )

    last_error = ''
    feedback: str | None = None
    max_attempts = 1 + max(0, int(max_llm_retries))
    for attempt in range(1, max_attempts + 1):
        try:
            raw_out = llm_extract_fn(card_json, feedback)
            parsed_items = _parse_raw_tactics(raw_out)
            entries = _validate_entries(parsed_items, wave_id=card.wave_id, valid_evidence_ids=valid_ids)
            payload = {
                'wave_id': card.wave_id,
                'tactics': [e.to_dict() for e in entries],
            }
            return ReflectionResult(
                status=OutboxAckStatus.APPLIED.value,
                tactics=entries,
                outbox_cmd_type=OutboxCommandType.TACTIC_WRITE.value,
                tactic_write_payload=payload,
                attempts=attempt,
            )
        except (KeyError, TypeError, ValueError) as exc:
            last_error = str(exc)
            feedback = (
                f'Validation error: {last_error}. Output JSON list of 1..3 tactics using ONLY '
                f'polarity in [DO, AVOID, CONSTRAINT] and evidence_node_ids from {sorted(valid_ids)}.'
            )

    return ReflectionResult(
        status=OutboxAckStatus.REJECTED.value,
        tactics=(),
        outbox_cmd_type=None,
        tactic_write_payload=None,
        attempts=max_attempts,
        error=last_error,
    )
