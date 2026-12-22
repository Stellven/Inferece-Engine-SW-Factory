"""Headless prompt assembly, reference caching, and delta turns for the Intent Compiler.

Keeps ``system-ontology/compiler/SKILL.md`` and reference schemas untouched on disk for CLI
agents while exposing compact, cache-backed prompt builders for headless orchestration.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import inspect
import json
from pathlib import Path
import re
import threading
from typing import Any

import yaml

# Lock-protected, bounded reference cache keyed by (resolved_path, sha256_hex, variant).
_REF_CACHE_LOCK = threading.Lock()
_REF_CACHE_MAX = 64
_REF_CACHE: OrderedDict[tuple[str, str, str], str] = OrderedDict()

DEFAULT_TOOL_CONTEXT_CHARS = 48000

_HEADER_CHECKS = '## Closed Vocabularies & Rules (references/checks.yaml)'
_HEADER_DECISION_SCHEMA = '## Decision Schema (references/decision.schema.json)'
_HEADER_GROUND = '## Grounding Packet (ground.yaml)'
_HEADER_TYPES = '## Verbatim Candidate Node Type Definitions (`intent_compile.py type`)'
_HEADER_DIGEST_SCHEMA = '## Resource Digest Schema (references/resource-digest.schema.json)'

# Host-only regexes, metadata, and exact duplicates of decision.schema.json enums.
# Concise natural-language reminders for comparable/tautological/vague/forbidden are derived back
# from checks.yaml in project_checks_headless() so no semantic guardrail is lost.
_CHECKS_DROP_KEYS = (
    'format',
    'roles',
    'origins',
    'need_kinds',
    'comparable',
    'tautological_settings_patterns',
    'vague_settings_patterns',
    'forbidden_in_a_contract',
)


def _read_cached(path: Path, variant: str, transform=None) -> str:
    resolved = str(path.resolve())
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    key = (resolved, digest, variant)
    with _REF_CACHE_LOCK:
        cached = _REF_CACHE.get(key)
        if cached is not None:
            _REF_CACHE.move_to_end(key)
            return cached
    raw = raw_bytes.decode('utf-8').replace('\r\n', '\n')
    value = transform(raw) if transform is not None else raw
    with _REF_CACHE_LOCK:
        _REF_CACHE[key] = value
        _REF_CACHE.move_to_end(key)
        while len(_REF_CACHE) > _REF_CACHE_MAX:
            _REF_CACHE.popitem(last=False)
    return value


def _extract_between(text: str, start_anchor: str, end_anchor: str, *, label: str) -> str:
    start = text.find(start_anchor)
    if start < 0:
        raise ValueError(f'SKILL.md missing required start anchor for {label}: {start_anchor!r}')
    end = text.find(end_anchor, start)
    if end < 0:
        raise ValueError(f'SKILL.md missing required end anchor for {label}: {end_anchor!r}')
    return text[start:end].strip()


def project_skill_headless(skill_text: str, *, chunked_docs: bool) -> str:
    """Project ``SKILL.md`` for headless delivery without dropping any semantic or digest rule."""
    text = skill_text.replace('\r\n', '\n')
    no_hand_copy = _extract_between(
        text,
        'You do **not** hand-copy',
        '\n\n---',
        label='no-hand-copy contract',
    )
    decision_rules = _extract_between(
        text,
        '## Decision Rules (What the Agent Must Get Right)',
        '\n\n---\n\n## Headless Factory Invocation',
        label='decision rules',
    )
    doc_section = _extract_between(
        text,
        '#### Documents: Tier 0 inline vs Tier 1 chunked',
        '\n\n### Step 2',
        label='chunked document rules',
    )
    hint_lines = [ln for ln in doc_section.splitlines() if ln.lstrip().startswith('- `document_type_hints`')]
    if not hint_lines:
        raise ValueError('SKILL.md missing required document_type_hints recall-aid line')

    sections = [no_hand_copy]
    if chunked_docs:
        # Strip only the CLI-specific intro lines and fenced bash blocks so any rule inserted
        # between headings or bullets stays intact.
        lines = doc_section.splitlines()
        cleaned: list[str] = []
        in_bash = False
        for ln in lines:
            stripped = ln.strip()
            if stripped.startswith('```bash'):
                in_bash = True
                continue
            if in_bash:
                if stripped == '```':
                    in_bash = False
                continue
            if stripped.startswith('- **Read on demand**'):
                continue
            ln = re.sub(r'\s+Then validate all digests in one call:\s*$', '', ln)
            cleaned.append(ln)
        if in_bash:
            raise ValueError('SKILL.md chunked-doc section has an unclosed bash fence')
        doc_clean = '\n'.join(cleaned)
        if '```bash' in doc_clean:
            raise ValueError('SKILL.md chunked-doc projection retained an unexpected bash CLI block')
        sections.append(doc_clean.strip())
    else:
        sections.append('\n'.join(hint_lines))
    sections.append(decision_rules)
    return '\n\n'.join(sections)


def _strip_regex_word_bounds(pattern: str) -> str:
    return re.sub(r'\\b', '', str(pattern)).strip()


def project_checks_headless(checks_text: str) -> str:
    """Emit compact flow YAML for ``checks.yaml`` with concise reminders instead of host regexes."""
    data = yaml.safe_load(checks_text)
    if not isinstance(data, dict):
        raise ValueError('checks.yaml must parse to a mapping')

    comparable = [str(item['id']) for item in (data.get('comparable') or []) if isinstance(item, dict) and item.get('id')]
    avoid_settings = [
        _strip_regex_word_bounds(p)
        for p in [*(data.get('tautological_settings_patterns') or []), *(data.get('vague_settings_patterns') or [])]
        if str(p).strip()
    ]
    forbidden = [
        f"{item['id']} ({item['what']})"
        for item in (data.get('forbidden_in_a_contract') or [])
        if isinstance(item, dict) and item.get('id') and item.get('what')
    ]

    for key in _CHECKS_DROP_KEYS:
        data.pop(key, None)

    constraints: dict[str, Any] = {}
    if comparable:
        constraints['comparable_requires'] = comparable
    if avoid_settings:
        constraints['avoid_in_arm_settings'] = avoid_settings
    if forbidden:
        constraints['forbidden_in_authored_fields'] = forbidden
    if constraints:
        data['constraints'] = constraints

    return yaml.safe_dump(
        data,
        default_flow_style=None,
        sort_keys=False,
        allow_unicode=True,
        width=10000,
    ).strip()


def compact_json_schema(schema_text: str) -> str:
    """Minify a JSON schema without altering any key, field, or constraint."""
    return json.dumps(json.loads(schema_text), separators=(',', ':'), ensure_ascii=False)


def extracted_type_definitions(inspected_types_yaml: str) -> dict[str, dict[str, Any]]:
    """Return ``{node_type_id: definition_dict}`` parsed across ``---`` YAML documents."""
    defs: dict[str, dict[str, Any]] = {}
    if not inspected_types_yaml.strip():
        return defs
    try:
        for doc in yaml.safe_load_all(inspected_types_yaml):
            if not isinstance(doc, dict):
                continue
            for item in (doc.get('types') or []):
                if isinstance(item, dict) and item.get('id'):
                    defs[str(item['id'])] = item
    except yaml.YAMLError:
        return {}
    return defs


def _canonical_outcomes_suffix_matches(description: str, outcomes: list[Any]) -> bool:
    """Match ONLY the exact suffix produced by ``ground_core.normalize_request``."""
    clean = [str(item).strip() for item in outcomes if isinstance(item, str) and str(item).strip()]
    if not clean or len(clean) != len(outcomes):
        return False
    suffix = 'Desired outcomes: ' + '; '.join(clean)
    desc = description.rstrip()
    if desc == suffix:
        return True
    if not desc.endswith(suffix):
        return False
    prefix = desc[:-len(suffix)]
    return prefix.endswith(('. ', '! ', '? '))


def project_ground_headless(ground_yaml_text: str, inspected_types_yaml: str) -> str:
    """Losslessly deduplicate ``ground.yaml`` against ``inspected_types_yaml`` and itself."""
    try:
        data = yaml.safe_load(ground_yaml_text)
    except yaml.YAMLError:
        return ground_yaml_text
    if not isinstance(data, dict):
        return ground_yaml_text

    changed = False
    # E5: drop internal sha256 digests and draft marker while keeping target_spec/target_checked.
    pins = data.get('pins')
    if isinstance(pins, dict):
        for k in list(pins):
            if k.endswith('_sha256') or k == 'node_types_draft':
                pins.pop(k, None)
                changed = True
        if not pins:
            data.pop('pins', None)
            changed = True

    # E2-lossless & E3: drop ONLY verified exact duplicates, preserving id/format/note and identity hashes.
    req_sec = data.get('request')
    user_res = data.get('user_resources') if isinstance(data.get('user_resources'), dict) else {}
    if isinstance(req_sec, dict):
        desc = req_sec.get('description')
        outcomes = req_sec.get('desired_outcomes')
        if isinstance(desc, str) and isinstance(outcomes, list) and _canonical_outcomes_suffix_matches(desc, outcomes):
            req_sec.pop('desired_outcomes', None)
            changed = True
        ws_res = req_sec.get('workspace_resources')
        if isinstance(ws_res, dict):
            for bucket in ('documents', 'datasets'):
                entries = ws_res.get(bucket)
                if not isinstance(entries, list):
                    continue
                by_id = {
                    str(u['id']): u
                    for u in (user_res.get(bucket) or [])
                    if isinstance(u, dict) and u.get('id')
                }
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    match = by_id.get(str(entry.get('id') or ''))
                    if match is None:
                        continue
                    for k in list(entry):
                        if k in ('id', 'format', 'note'):
                            continue
                        if k in match and entry[k] == match[k]:
                            entry.pop(k, None)
                            changed = True

    # Dedup requirement workload ONLY on exact equality with target.workload.value.
    target_sec = data.get('target')
    if isinstance(target_sec, dict):
        tw = target_sec.get('workload')
        tw_val = tw.get('value') if isinstance(tw, dict) else None
        if isinstance(tw_val, str) and tw_val:
            for req_item in (target_sec.get('requirements') or []):
                if not isinstance(req_item, dict):
                    continue
                wl = req_item.get('workload')
                if isinstance(wl, str) and wl and wl == tw_val:
                    req_item['workload'] = '(see target.workload)'
                    changed = True

    # E4-stub: retain negative-eligibility signal plus canonical N-mech-* / precondition cues.
    mechs = data.get('mechanisms')
    if isinstance(mechs, list):
        compact_mechs: list[Any] = []
        for m in mechs:
            if isinstance(m, dict) and m.get('on_this_target') == 'does not apply' and m.get('id'):
                stub: dict[str, Any] = {'id': m['id'], 'on_this_target': m['on_this_target']}
                cues = [
                    {k: u[k] for k in ('canonical_need_id', 'property') if u.get(k)}
                    for u in (m.get('unknown_preconditions') or [])
                    if isinstance(u, dict) and (u.get('canonical_need_id') or u.get('property'))
                ]
                if cues:
                    stub['unknown_preconditions'] = cues
                compact_mechs.append(stub)
                changed = True
            else:
                compact_mechs.append(m)
        data['mechanisms'] = compact_mechs

    # E1: drop menu prose ONLY when the inspected definition carries matching substantive fields.
    inspected_defs = extracted_type_definitions(inspected_types_yaml)
    menu = data.get('node_types_menu')
    if inspected_defs and isinstance(menu, list):
        for entry in menu:
            if not isinstance(entry, dict):
                continue
            insp = inspected_defs.get(str(entry.get('id') or ''))
            if insp is None:
                continue
            for field in ('summary', 'needed_when'):
                val = entry.get(field)
                if isinstance(val, str) and insp.get(field) == val:
                    entry.pop(field, None)
                    changed = True

    if not changed:
        return ground_yaml_text

    return yaml.safe_dump(
        data,
        default_flow_style=None,
        sort_keys=False,
        allow_unicode=True,
        width=10000,
    ).strip()


def _resolve_onto(onto: Path | None) -> Path:
    if onto is not None:
        return Path(onto).expanduser().resolve()
    from .intent_compiler import ontology_root
    return ontology_root(None)


def load_reference_bundle(onto: Path | None = None, *, chunked_docs: bool = False) -> dict[str, str]:
    """Load headless-projected compiler references using a SHA-256 content-keyed cache."""
    base = _resolve_onto(onto)
    refs = base / 'compiler' / 'references'
    skill_variant = 'headless-chunked' if chunked_docs else 'headless'
    bundle = {
        'skill': _read_cached(
            base / 'compiler' / 'SKILL.md',
            skill_variant,
            lambda raw: project_skill_headless(raw, chunked_docs=chunked_docs),
        ),
        'checks': _read_cached(refs / 'checks.yaml', 'headless', project_checks_headless),
        'decision_schema': _read_cached(refs / 'decision.schema.json', 'compact', compact_json_schema),
    }
    if chunked_docs:
        bundle['digest_schema'] = _read_cached(
            refs / 'resource-digest.schema.json', 'compact', compact_json_schema
        )
    return bundle


def invoke_supports_session(invoke: Any) -> bool:
    """Strict opt-in check requiring keyword-bindable ``session_id`` and ``is_delta``."""
    supports = getattr(invoke, 'supports_session', None)
    if supports is False:
        return False
    try:
        params = inspect.signature(invoke).parameters
    except (TypeError, ValueError):
        return False
    kw_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if supports is True:
        if has_var_kw:
            return True
    p_sid = params.get('session_id')
    p_delta = params.get('is_delta')
    return (
        p_sid is not None and p_sid.kind in kw_kinds
        and p_delta is not None and p_delta.kind in kw_kinds
    )


def clamp_tool_message(message: str, limit: int = DEFAULT_TOOL_CONTEXT_CHARS) -> str:
    """Truncate a single tool message to ``limit`` chars with an explicit omitted-char count."""
    if len(message) <= limit:
        return message
    notice = (
        f'\n[Tool context truncated: kept {{kept}} of {len(message)} chars. '
        'Request a smaller range for omitted text.]'
    )
    kept = max(0, limit - len(notice.format(kept=limit)))
    return message[:kept] + notice.format(kept=kept)


def format_eviction_notice(evicted_summaries: list[str]) -> str:
    """Format an explicit notice listing earlier tool outputs omitted by the context budget."""
    unique = list(dict.fromkeys(s for s in evicted_summaries if s))
    joined = '; '.join(unique[:16]) + (f'; +{len(unique) - 16} more' if len(unique) > 16 else '')
    return (
        f'## Tool context notice — {len(evicted_summaries)} earlier tool output(s) omitted '
        f'to stay within {DEFAULT_TOOL_CONTEXT_CHARS} chars ({joined}). '
        'Re-request any needed chunk or slice before citing it.'
    )


def bound_tool_messages(messages: list[str], limit: int = DEFAULT_TOOL_CONTEXT_CHARS) -> tuple[list[str], list[str]]:
    """Enforce a hard total-char ``limit`` on ``messages``, returning ``(kept, evicted_headers)``."""
    if not messages:
        return [], []
    clamped = [clamp_tool_message(m, limit=limit) for m in messages]
    total = sum(len(m) for m in clamped) + 2 * (len(clamped) - 1)
    if total <= limit:
        return clamped, []

    def _label(msg: str) -> str:
        first = msg.splitlines()[0].strip() if msg else 'tool output'
        return first.removeprefix('## Tool result — ').strip()[:80] or 'tool output'

    kept = list(clamped)
    evicted: list[str] = []
    while len(kept) > 1:
        evict_idx = 1 if len(kept) > 2 and kept[0].startswith('## User resource notes') else 0
        evicted.append(_label(kept.pop(evict_idx)))
        notice = format_eviction_notice(evicted)
        if sum(len(m) for m in kept) + len(notice) + 2 * len(kept) <= limit:
            return [notice, *kept], evicted
    # Only one message left plus notice: trim the single newest message to fit with notice.
    notice = format_eviction_notice(evicted)
    room = max(0, limit - len(notice) - 2)
    return [notice, clamp_tool_message(kept[0], limit=room)], evicted


def _format_feedback(feedback: dict[str, Any], *, include_previous_yaml: bool = True) -> str:
    errors = str(feedback.get('errors') or '').strip()[:12000]
    body = (
        '## Previous `decision.yaml` failed independent 16-check verification\n'
        'Fix every finding below and reply with the complete corrected `intent.decision/1` YAML.\n\n'
        f'Verifier output:\n```\n{errors}\n```'
    )
    if include_previous_yaml and feedback.get('previous_yaml'):
        prev = str(feedback['previous_yaml'])[:16000]
        body += f'\n\nYour previous decision.yaml:\n```yaml\n{prev}\n```'
    return body


def build_prompt(
    ground_yaml_text: str,
    inspected_types_yaml: str,
    *,
    onto: Path | None = None,
    feedback: dict[str, Any] | None = None,
    tool_context: list[str] | None = None,
    chunked_docs: bool = False,
    ref_bundle: dict[str, str] | None = None,
    evicted_tool_summaries: list[str] | None = None,
) -> str:
    """Build a full self-contained headless prompt for Turn 0 or stateless invocations."""
    refs = ref_bundle if ref_bundle is not None else load_reference_bundle(onto, chunked_docs=chunked_docs)
    ground_projected = project_ground_headless(ground_yaml_text, inspected_types_yaml)
    parts = [
        refs['skill'].strip(),
        f'{_HEADER_CHECKS}\n```yaml\n{refs["checks"].strip()}\n```',
        f'{_HEADER_DECISION_SCHEMA}\n```json\n{refs["decision_schema"].strip()}\n```',
        f'{_HEADER_GROUND}\n```yaml\n{ground_projected.strip()}\n```',
        f'{_HEADER_TYPES}\n```yaml\n{inspected_types_yaml.strip()}\n```',
    ]
    if chunked_docs:
        parts.append(f'{_HEADER_DIGEST_SCHEMA}\n{refs["digest_schema"].strip()}')
    if evicted_tool_summaries:
        parts.append(format_eviction_notice(evicted_tool_summaries))
    if tool_context:
        parts.extend(tool_context)
    if feedback:
        parts.append(_format_feedback(feedback, include_previous_yaml=True))
    return '\n\n'.join(parts)


def build_delta_prompt(
    *,
    new_tool_messages: list[str] | None = None,
    new_inspected_yaml: str = '',
    feedback: dict[str, Any] | None = None,
    include_previous_yaml: bool = False,
    tool_char_limit: int = DEFAULT_TOOL_CONTEXT_CHARS,
) -> str:
    """Build a budget-bounded incremental follow-up turn for a resumed session."""
    parts: list[str] = []
    if new_inspected_yaml.strip():
        parts.append(
            f'## Newly Inspected Node Type Definitions (`intent_compile.py type`)\n```yaml\n{new_inspected_yaml.strip()}\n```'
        )
    if new_tool_messages:
        bounded, _ = bound_tool_messages(new_tool_messages, limit=tool_char_limit)
        parts.extend(bounded)
    if feedback:
        parts.append(_format_feedback(feedback, include_previous_yaml=include_previous_yaml))
    if not parts:
        return 'Continue and reply with the complete `intent.decision/1` YAML document.'
    parts.append('Continue using the pinned instructions and packet already in this session.')
    return '\n\n'.join(parts)
