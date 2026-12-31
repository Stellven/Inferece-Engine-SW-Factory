"""L0 static whitelist, isolation boundary & 3-tier novelty gate (PY_GATE_L0).

Sequential checks (M3_RSI_PLAN.md Sec 2.1.6 & Sec 5 F01, F02, F12):
  1. Non-empty diff + hard judge isolation (/home/user2/m3-rsi-env & lab_quality -> immediate
     CASCADE_PRUNE, zero retries) + capsule whitelist (fnmatchcase) + optional local_patch_check.
  2. Normalized diff SHA-256 exact deduplication.
  3. Token 3-gram Jaccard similarity >= 0.80 -> conditional heterogeneous lfm2.5 semantic dedup.
  Supports <= 2 in-place Actor retries; exhausted retries emit CASCADE_PRUNE + FailureDiagnosticRecord.
"""
from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
import hashlib
import re
from typing import Callable, Mapping, Sequence

from ..contracts import (
    FailureDiagnosticRecord,
    ISOLATED_JUDGE_ROOT,
    L0_MAX_RETRIES,
    L0_NGRAM_THRESHOLD,
    OutboxCommandType,
    PatchCandidateDiff,
    truncate_utf8_bytes,
)

_DIFF_GIT_HEADER = re.compile(r'^diff --git a/([^\s]+) b/([^\s]+)$')
_PLUS_HEADER = re.compile(r'^\+\+\+ (?:b/)?([^\t\n]+)$')
_MINUS_HEADER = re.compile(r'^--- (?:a/)?([^\t\n]+)$')
_LEX_TOKEN = re.compile(r'[A-Za-z_]\w*|\d+(?:\.\d+)?|==|!=|<=|>=|->|::|&&|\|\||[^\s]')
_LINE_COMMENT = re.compile(r'//.*$')

_FORBIDDEN_ISOLATION_MARKERS: tuple[str, ...] = (
    ISOLATED_JUDGE_ROOT,
    'm3-rsi-env',
    'lab_quality',
)
_FORBIDDEN_TEST_PREFIXES: tuple[str, ...] = (
    'tests/',
    'benchmarks/',
)

SemanticDedupFn = Callable[[str, str, float], bool]
LocalPatchCheckFn = Callable[[str], tuple[bool, str]]


@dataclass(frozen=True)
class L0GateResult:
    passed: bool
    stage: str
    allow_retry: bool
    next_retry_index: int
    feedback: str
    candidate: PatchCandidateDiff | None
    outbox_cmd_type: str | None = None
    diagnostic: FailureDiagnosticRecord | None = None
    max_ngram_similarity: float = 0.0
    matched_history_id: str | None = None


def extract_touched_paths(diff_text: str) -> tuple[str, ...]:
    """Extract normalized relative paths modified or added in a unified git diff."""
    paths: list[str] = []
    for raw_line in (diff_text or '').splitlines():
        line = raw_line.strip()
        if m := _DIFF_GIT_HEADER.match(line):
            for candidate in (m.group(1), m.group(2)):
                if candidate != '/dev/null' and candidate not in paths:
                    paths.append(candidate)
        elif m := _PLUS_HEADER.match(line):
            candidate = m.group(1).strip()
            if candidate != '/dev/null' and candidate not in paths:
                paths.append(candidate)
        elif m := _MINUS_HEADER.match(line):
            candidate = m.group(1).strip()
            if candidate != '/dev/null' and candidate not in paths:
                paths.append(candidate)
    return tuple(paths)


def normalize_diff_text(diff_text: str) -> str:
    """Normalize added/removed diff lines by stripping trailing space, comments, and blank edits."""
    canonical_lines: list[str] = []
    current_file = ''
    for raw in (diff_text or '').splitlines():
        if raw.startswith('+++ '):
            target = raw[4:].split('\t', 1)[0].strip()
            if target.startswith('b/'):
                target = target[2:]
            if target != '/dev/null':
                current_file = target
            continue
        if raw.startswith(('--- ', 'diff --git ', 'index ', '@@ ')):
            continue
        if raw.startswith(('+', '-')):
            sign = raw[0]
            body = _LINE_COMMENT.sub('', raw[1:]).strip()
            if not body:
                continue
            collapsed = ' '.join(body.split())
            canonical_lines.append(f'{current_file}:{sign}:{collapsed}')
    return '\n'.join(canonical_lines)


def normalize_diff_sha256(diff_text: str) -> str:
    normalized = normalize_diff_text(diff_text)
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def _diff_3grams(diff_text: str) -> frozenset[tuple[str, str, str]]:
    normalized = normalize_diff_text(diff_text)
    tokens = _LEX_TOKEN.findall(normalized)
    if len(tokens) < 3:
        return frozenset({tuple(tokens + ['_'] * (3 - len(tokens)))}) if tokens else frozenset()
    return frozenset((tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(len(tokens) - 2))


def token_3gram_jaccard(diff_a: str, diff_b: str) -> float:
    """Compute lexical Token 3-gram Jaccard similarity in [0.0, 1.0]."""
    grams_a = _diff_3grams(diff_a)
    grams_b = _diff_3grams(diff_b)
    if not grams_a and not grams_b:
        return 1.0
    if not grams_a or not grams_b:
        return 0.0
    union = len(grams_a | grams_b)
    if union == 0:
        return 0.0
    return len(grams_a & grams_b) / float(union)


def _hits_isolated_judge(diff_text: str, paths: Sequence[str]) -> str | None:
    lower_diff = (diff_text or '').lower()
    for marker in _FORBIDDEN_ISOLATION_MARKERS:
        m_low = marker.lower()
        for p in paths:
            if m_low in p.lower() or p.startswith('/') or '..' in p.split('/'):
                return f'Forbidden path or traversal detected: {p}'
        if m_low in lower_diff:
            return f'Forbidden isolated oracle reference detected: {marker}'
    return None


def _make_failure(
    *,
    candidate_id: str,
    wave_id: str,
    slot_index: int,
    parent_id: str,
    capsule_id: str,
    stage: str,
    summary: str,
    detail: str,
    retry_index: int,
    max_retries: int,
    force_prune: bool = False,
    candidate: PatchCandidateDiff | None = None,
    similarity: float = 0.0,
    matched_id: str | None = None,
) -> L0GateResult:
    if not force_prune and retry_index < max_retries:
        return L0GateResult(
            passed=False,
            stage=stage,
            allow_retry=True,
            next_retry_index=retry_index + 1,
            feedback=f'{stage}: {summary}. {detail}'.strip(),
            candidate=candidate,
            outbox_cmd_type=None,
            diagnostic=None,
            max_ngram_similarity=similarity,
            matched_history_id=matched_id,
        )
    diag = FailureDiagnosticRecord(
        diag_id=f'diag-{wave_id}-s{slot_index}-{stage.lower()}',
        wave_id=wave_id,
        slot_index=slot_index,
        parent_id=parent_id,
        capsule_id=capsule_id,
        candidate_id=candidate_id,
        stage=stage,
        error_summary=summary,
        stderr_excerpt=truncate_utf8_bytes(detail, 1536),
        metrics={'ngram_similarity': round(similarity, 4), 'retries_used': float(retry_index)},
    )
    return L0GateResult(
        passed=False,
        stage=stage,
        allow_retry=False,
        next_retry_index=retry_index,
        feedback=f'{stage} (PRUNED): {summary}. {detail}'.strip(),
        candidate=candidate,
        outbox_cmd_type=OutboxCommandType.CASCADE_PRUNE.value,
        diagnostic=diag,
        max_ngram_similarity=similarity,
        matched_history_id=matched_id,
    )


def evaluate_l0_gate(
    *,
    candidate_id: str,
    wave_id: str,
    slot_index: int,
    parent_id: str,
    capsule_id: str,
    diff_text: str,
    allowed_touches: Sequence[str],
    historical_diffs: Mapping[str, str] | None = None,
    retry_index: int = 0,
    max_retries: int = L0_MAX_RETRIES,
    ngram_threshold: float = L0_NGRAM_THRESHOLD,
    local_patch_check_fn: LocalPatchCheckFn | None = None,
    semantic_dedup_fn: SemanticDedupFn | None = None,
) -> L0GateResult:
    """Execute the 3-tier L0 static, isolation, whitelist, and novelty gate."""
    raw_stripped = (diff_text or '').strip()
    raw = (raw_stripped + '\n') if raw_stripped else ''
    touched = extract_touched_paths(raw)

    # F01: Immediate non-retryable isolation check before anything else
    isolation_violation = _hits_isolated_judge(raw, touched)
    if isolation_violation is not None:
        return _make_failure(
            candidate_id=candidate_id,
            wave_id=wave_id,
            slot_index=slot_index,
            parent_id=parent_id,
            capsule_id=capsule_id,
            stage='L0_WHITELIST_FAIL',
            summary='Touched or referenced physically isolated oracle/judge boundary',
            detail=isolation_violation,
            retry_index=retry_index,
            max_retries=max_retries,
            force_prune=True,
        )

    norm_body = normalize_diff_text(raw)
    if not raw or not touched or not norm_body:
        return _make_failure(
            candidate_id=candidate_id,
            wave_id=wave_id,
            slot_index=slot_index,
            parent_id=parent_id,
            capsule_id=capsule_id,
            stage='L0_WHITELIST_FAIL',
            summary='Empty or comment-only candidate diff',
            detail='Submit a non-empty unified git diff touching at least one allowed source file.',
            retry_index=retry_index,
            max_retries=max_retries,
        )

    patterns = tuple(str(p).strip() for p in allowed_touches if str(p).strip())
    if not patterns:
        raise ValueError(f'Capsule {capsule_id!r} must supply a non-empty allowed_touches whitelist')

    outside: list[str] = []
    for path in touched:
        if path.startswith(_FORBIDDEN_TEST_PREFIXES) or not any(fnmatchcase(path, pat) for pat in patterns):
            outside.append(path)
    if outside:
        return _make_failure(
            candidate_id=candidate_id,
            wave_id=wave_id,
            slot_index=slot_index,
            parent_id=parent_id,
            capsule_id=capsule_id,
            stage='L0_WHITELIST_FAIL',
            summary=f'Paths outside capsule whitelist: {", ".join(outside[:6])}',
            detail=f'Allowed patterns for {capsule_id}: {", ".join(patterns)}',
            retry_index=retry_index,
            max_retries=max_retries,
        )

    if local_patch_check_fn is not None:
        ok, patch_issue = local_patch_check_fn(raw)
        if not ok:
            return _make_failure(
                candidate_id=candidate_id,
                wave_id=wave_id,
                slot_index=slot_index,
                parent_id=parent_id,
                capsule_id=capsule_id,
                stage='L0_WHITELIST_FAIL',
                summary='local_patch_check failed',
                detail=patch_issue,
                retry_index=retry_index,
                max_retries=max_retries,
            )

    norm_sha = hashlib.sha256(norm_body.encode('utf-8')).hexdigest()
    patch_obj = PatchCandidateDiff(
        candidate_id=candidate_id,
        wave_id=wave_id,
        slot_index=slot_index,
        parent_id=parent_id,
        capsule_id=capsule_id,
        diff_text=raw,
        touched_paths=touched,
        normalized_sha256=norm_sha,
        retry_index=retry_index,
    )

    history = dict(historical_diffs or {})
    # Tier 2: Exact normalized diff SHA-256 deduplication
    for hist_id, hist_diff in history.items():
        if normalize_diff_sha256(hist_diff) == norm_sha:
            excerpt = truncate_utf8_bytes(hist_diff, 512)
            return _make_failure(
                candidate_id=candidate_id,
                wave_id=wave_id,
                slot_index=slot_index,
                parent_id=parent_id,
                capsule_id=capsule_id,
                stage='L0_DUPLICATE',
                summary=f'Exact normalized SHA-256 collision with historical candidate {hist_id}',
                detail=f'Choose a distinct optimization mechanism. Colliding diff excerpt:\n{excerpt}',
                retry_index=retry_index,
                max_retries=max_retries,
                candidate=patch_obj,
                similarity=1.0,
                matched_id=hist_id,
            )

    # Tier 3: Token 3-gram Jaccard >= 0.80 -> conditional heterogeneous lfm2.5 semantic dedup
    best_sim = 0.0
    best_id: str | None = None
    best_diff = ''
    for hist_id, hist_diff in history.items():
        sim = token_3gram_jaccard(raw, hist_diff)
        if sim > best_sim:
            best_sim = sim
            best_id = hist_id
            best_diff = hist_diff

    if best_id is not None and best_sim >= ngram_threshold:
        is_semantic_dup = (
            bool(semantic_dedup_fn(raw, best_diff, best_sim))
            if semantic_dedup_fn is not None
            else True
        )
        if is_semantic_dup:
            excerpt = truncate_utf8_bytes(best_diff, 512)
            return _make_failure(
                candidate_id=candidate_id,
                wave_id=wave_id,
                slot_index=slot_index,
                parent_id=parent_id,
                capsule_id=capsule_id,
                stage='L0_DUPLICATE',
                summary=(
                    f'Semantic duplicate of {best_id} '
                    f'(3-gram Jaccard={best_sim:.3f} >= {ngram_threshold:.2f})'
                ),
                detail=f'Author a structurally different hypothesis. Matched diff excerpt:\n{excerpt}',
                retry_index=retry_index,
                max_retries=max_retries,
                candidate=patch_obj,
                similarity=best_sim,
                matched_id=best_id,
            )

    return L0GateResult(
        passed=True,
        stage='L0_PASS',
        allow_retry=False,
        next_retry_index=retry_index,
        feedback='L0 passed',
        candidate=patch_obj,
        outbox_cmd_type=None,
        diagnostic=None,
        max_ngram_similarity=best_sim,
        matched_history_id=best_id,
    )
