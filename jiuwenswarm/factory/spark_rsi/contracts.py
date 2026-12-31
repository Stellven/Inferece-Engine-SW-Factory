"""Frozen M3 Spark RSI contracts, gate thresholds, Outbox command enums, and 15 canonical schemas."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
import time
from typing import Any

# ============================================================================
# Frozen Hardware, Cascade Gate & Scoring Constants (M3_RSI_PLAN.md Sec 2.1)
# ============================================================================
BASELINE_COMMIT = '9048bad8d'
BASELINE_NODE_ID = 'baseline_9048bad8d'
TARGET_PROFILE_SPARK = 'spark-gb10'
ISOLATED_JUDGE_ROOT = '/home/user2/m3-rsi-env'

MEM_AVAILABLE_MIN_GIB = 108.0
PHASE_A_MIN_BUILD_MEM_GIB = 18.0
ACTIVE_GPU_PROCS_REQUIRED = 0

L0_NGRAM_THRESHOLD = 0.80
L0_MAX_RETRIES = 2

L1_STDERR_MAX_BYTES = 1536
L1_CU_FAIL_STOPLOSS = 3
L1_BUILD_TIMEOUT_S = 600
L1_CMAKE_BUILD_PARALLEL_LEVEL = 6

L2_MIN_SPEEDUP = 1.005
L2_BENCH_TIMEOUT_S = 300

L3_MIN_GSM8K = 368
L3_MAX_DROP_PP = 1.0

STAGNATION_WAVES = 2
DEFAULT_LAMBDA = 20.0

PROMPT_CHAR_BUDGET_MIN = 16000
PROMPT_CHAR_BUDGET_MAX = 24000
WORKER_LOG_TAIL_MAX_LINES = 200
WORKER_LOG_TAIL_MAX_BYTES = 16384
WAVE_ATTRIBUTION_MAX_BYTES = 8192

DEFAULT_CONTROL_TASK_ID = 'spark_rsi_control'
DEFAULT_SPARK_DISPATCH_DB_NAME = 'spark-rsi-dispatch.sqlite'
LEGACY_DISPATCH_DB_NAME = 'lab-dispatch.sqlite'
OUTBOX_OBS_CMD_KIND = 'rsi_broadcast_cmd'
OUTBOX_OBS_ACK_KIND = 'rsi_broadcast_ack'
LINEAGE_OBS_KIND = 'rsi_lineage_node'
DIAGNOSTIC_OBS_KIND = 'rsi_failure_diagnostic'
RECEIPT_OBS_KIND = 'rsi_verification_receipt'
WAVE_SLOT_OBS_KIND = 'rsi_wave_slot_state'
SCORECARD_STATE_OBS_KIND = 'rsi_capsule_state'
PLAN_PATCH_OBS_KIND = 'rsi_plan_patch_state'
ALL_SPARK_RSI_OBS_KINDS: tuple[str, ...] = (
    OUTBOX_OBS_CMD_KIND,
    OUTBOX_OBS_ACK_KIND,
    LINEAGE_OBS_KIND,
    DIAGNOSTIC_OBS_KIND,
    RECEIPT_OBS_KIND,
    WAVE_SLOT_OBS_KIND,
    SCORECARD_STATE_OBS_KIND,
    PLAN_PATCH_OBS_KIND,
)

DEFAULT_DEMO_CAPSULES: tuple[str, ...] = (
    'backend.build_quantized_matmul_kernel',
    'backend.build_cuda_decode_optimizer',
)

ALLOWED_OUTBOX_ISSUERS: frozenset[str] = frozenset({
    'UI_COCKPIT_RSI_TAB',
    'PY_WAVE_EXECUTOR',
    'PY_CONTROLLER',
    'PY_SCHEDULER',
    'PY_GATE_L0',
    'PY_BUILDER_L1',
    'PY_BENCH_L2',
    'PY_ORACLE_L3',
    'AGT_WAVE_REFLECTOR',
    'OPERATOR_CLI',
})


# ============================================================================
# Canonical Enumerations
# ============================================================================
class OutboxCommandType(str, Enum):
    PHASE_SWITCH = 'PHASE_SWITCH'
    CASCADE_PRUNE = 'CASCADE_PRUNE'
    STOP_LOSS_FALLBACK = 'STOP_LOSS_FALLBACK'
    TACTIC_WRITE = 'TACTIC_WRITE'
    PLAN_PATCH = 'PLAN_PATCH'
    HARD_STOP = 'HARD_STOP'


class OutboxAckStatus(str, Enum):
    APPLIED = 'APPLIED'
    REJECTED = 'REJECTED'
    EXPIRED = 'EXPIRED'


class RsiPhase(str, Enum):
    IDLE = 'IDLE'
    PHASE_A = 'PHASE_A'
    PHASE_B = 'PHASE_B'
    HW_GATE_BLOCKED = 'HW_GATE_BLOCKED'
    STOPPED = 'STOPPED'


class NodeVerdict(str, Enum):
    BASELINE = 'BASELINE'
    L3_PASS = 'L3_PASS'
    L3_FAIL = 'L3_FAIL'
    PRUNED = 'PRUNED'


class TacticPolarity(str, Enum):
    DO = 'DO'
    AVOID = 'AVOID'
    CONSTRAINT = 'CONSTRAINT'


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a non-empty string')
    return value.strip()


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'{name} must be a finite int or float, got {type(value).__name__}')
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return fval


def truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    """Deterministically truncate ``text`` so its UTF-8 byte length is ``<= max_bytes``."""
    raw = (text or '').encode('utf-8')
    if len(raw) <= max_bytes:
        return text or ''
    return raw[:max_bytes].decode('utf-8', errors='ignore')


# ============================================================================
# Helper Value Objects for Deterministic Scoring & Slot Display
# ============================================================================
@dataclass(frozen=True)
class ParentScoreDetail:
    node_id: str
    fitness: float
    alpha_0: float
    s_i: float
    trial_count: int
    h_i: float
    w_i: float

    def __post_init__(self) -> None:
        _require_nonempty_str(self.node_id, 'node_id')
        for fname in ('fitness', 'alpha_0', 's_i', 'h_i', 'w_i'):
            object.__setattr__(self, fname, _require_finite_float(getattr(self, fname), fname))
        if isinstance(self.trial_count, bool) or not isinstance(self.trial_count, int) or self.trial_count < 0:
            raise ValueError('trial_count must be a non-negative integer')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SlotAllocation:
    slot_index: int
    wave_id: str
    parent_id: str
    capsule_id: str
    selection_score: ParentScoreDetail
    fallback_cpp_only: bool = False
    anti_stagnation_forced: bool = False
    reason: str = ''

    def __post_init__(self) -> None:
        if isinstance(self.slot_index, bool) or not isinstance(self.slot_index, int) or self.slot_index < 0:
            raise ValueError('slot_index must be a non-negative integer')
        _require_nonempty_str(self.wave_id, 'wave_id')
        _require_nonempty_str(self.parent_id, 'parent_id')
        _require_nonempty_str(self.capsule_id, 'capsule_id')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WaveSlotStatus:
    slot_index: int
    candidate_id: str
    parent_id: str
    capsule_id: str
    l0_status: str = 'PENDING'
    l1_status: str = 'PENDING'
    l2_status: str = 'PENDING'
    l3_status: str = 'PENDING'
    speedup_ratio: float | None = None
    candidate_tok_s: float | None = None
    binary_sha256: str | None = None
    prune_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WaveSlotStatus:
        return cls(
            slot_index=int(data['slot_index']),
            candidate_id=str(data['candidate_id']),
            parent_id=str(data['parent_id']),
            capsule_id=str(data['capsule_id']),
            l0_status=str(data.get('l0_status', 'PENDING')),
            l1_status=str(data.get('l1_status', 'PENDING')),
            l2_status=str(data.get('l2_status', 'PENDING')),
            l3_status=str(data.get('l3_status', 'PENDING')),
            speedup_ratio=float(data['speedup_ratio']) if data.get('speedup_ratio') is not None else None,
            candidate_tok_s=float(data['candidate_tok_s']) if data.get('candidate_tok_s') is not None else None,
            binary_sha256=str(data['binary_sha256']) if data.get('binary_sha256') else None,
            prune_reason=str(data['prune_reason']) if data.get('prune_reason') else None,
        )


# ============================================================================
# 15 Canonical M3 Blueprint Schemas (M3_RSI_BLUEPRINT.md SPEC v1.0)
# ============================================================================

# 1. OutboxCommand
@dataclass(frozen=True)
class OutboxCommand:
    cmd_seq: int
    idem_key: str
    issuer: str
    cmd_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    ttl_s: float = 600.0
    issued_at: float = field(default_factory=time.time)
    task_id: str = DEFAULT_CONTROL_TASK_ID

    def __post_init__(self) -> None:
        if isinstance(self.cmd_seq, bool) or not isinstance(self.cmd_seq, int) or self.cmd_seq < 1:
            raise ValueError('cmd_seq must be a positive integer')
        object.__setattr__(self, 'idem_key', _require_nonempty_str(self.idem_key, 'idem_key'))
        issuer = _require_nonempty_str(self.issuer, 'issuer')
        if issuer not in ALLOWED_OUTBOX_ISSUERS:
            raise ValueError(f'Unauthorized Outbox issuer: {issuer!r}')
        object.__setattr__(self, 'issuer', issuer)
        try:
            ctype = OutboxCommandType(self.cmd_type).value
        except ValueError as exc:
            raise ValueError(f'Unsupported OutboxCommandType: {self.cmd_type!r}') from exc
        object.__setattr__(self, 'cmd_type', ctype)
        if not isinstance(self.payload, dict):
            raise TypeError('OutboxCommand.payload must be a dict')
        ttl = _require_finite_float(self.ttl_s, 'ttl_s')
        if ttl <= 0:
            raise ValueError('ttl_s must be positive')
        object.__setattr__(self, 'ttl_s', ttl)
        object.__setattr__(self, 'issued_at', _require_finite_float(self.issued_at, 'issued_at'))
        object.__setattr__(self, 'task_id', _require_nonempty_str(self.task_id, 'task_id'))

    @property
    def expires_at(self) -> float:
        return self.issued_at + self.ttl_s

    def is_expired(self, now_ts: float | None = None) -> bool:
        check_ts = time.time() if now_ts is None else now_ts
        return check_ts > self.expires_at

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['expires_at'] = self.expires_at
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutboxCommand:
        return cls(
            cmd_seq=int(data['cmd_seq']),
            idem_key=str(data['idem_key']),
            issuer=str(data['issuer']),
            cmd_type=str(data['cmd_type']),
            payload=dict(data.get('payload') or {}),
            ttl_s=float(data.get('ttl_s', 600.0)),
            issued_at=float(data.get('issued_at', time.time())),
            task_id=str(data.get('task_id') or DEFAULT_CONTROL_TASK_ID),
        )


# 2. OutboxAck
@dataclass(frozen=True)
class OutboxAck:
    cmd_seq: int
    idem_key: str
    consumer: str
    status: str
    detail: str = ''
    acked_at: float = field(default_factory=time.time)
    task_id: str = DEFAULT_CONTROL_TASK_ID

    def __post_init__(self) -> None:
        if isinstance(self.cmd_seq, bool) or not isinstance(self.cmd_seq, int) or self.cmd_seq < 1:
            raise ValueError('cmd_seq must be a positive integer')
        object.__setattr__(self, 'idem_key', _require_nonempty_str(self.idem_key, 'idem_key'))
        object.__setattr__(self, 'consumer', _require_nonempty_str(self.consumer, 'consumer'))
        try:
            st = OutboxAckStatus(self.status).value
        except ValueError as exc:
            raise ValueError(f'Unsupported OutboxAckStatus: {self.status!r}') from exc
        object.__setattr__(self, 'status', st)
        object.__setattr__(self, 'acked_at', _require_finite_float(self.acked_at, 'acked_at'))
        object.__setattr__(self, 'task_id', _require_nonempty_str(self.task_id, 'task_id'))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutboxAck:
        return cls(
            cmd_seq=int(data['cmd_seq']),
            idem_key=str(data['idem_key']),
            consumer=str(data['consumer']),
            status=str(data['status']),
            detail=str(data.get('detail') or ''),
            acked_at=float(data.get('acked_at', time.time())),
            task_id=str(data.get('task_id') or DEFAULT_CONTROL_TASK_ID),
        )


# 3. LineageNodeRecord (scores: dict[str, float] strictly split from flags: dict[str, bool])
@dataclass(frozen=True)
class LineageNodeRecord:
    node_id: str
    parent_id: str | None
    wave_id: str
    capsule_id: str
    commit_or_tree: str
    verdict: str
    scores: dict[str, float] = field(default_factory=dict)
    flags: dict[str, bool] = field(default_factory=dict)
    trial_count: int = 0
    diff_sha256: str = ''
    diff_excerpt: str = ''
    binary_sha256: str = ''
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'node_id', _require_nonempty_str(self.node_id, 'node_id'))
        if self.parent_id is not None:
            object.__setattr__(self, 'parent_id', _require_nonempty_str(self.parent_id, 'parent_id'))
        object.__setattr__(self, 'wave_id', _require_nonempty_str(self.wave_id, 'wave_id'))
        object.__setattr__(self, 'capsule_id', _require_nonempty_str(self.capsule_id, 'capsule_id'))
        object.__setattr__(self, 'commit_or_tree', _require_nonempty_str(self.commit_or_tree, 'commit_or_tree'))
        try:
            verd = NodeVerdict(self.verdict).value
        except ValueError as exc:
            raise ValueError(f'Unsupported NodeVerdict: {self.verdict!r}') from exc
        object.__setattr__(self, 'verdict', verd)

        if not isinstance(self.scores, dict):
            raise TypeError('LineageNodeRecord.scores must be dict[str, float]')
        clean_scores: dict[str, float] = {}
        for key, val in self.scores.items():
            if not isinstance(key, str) or not key:
                raise TypeError('LineageNodeRecord.scores keys must be non-empty strings')
            if isinstance(val, bool):
                raise TypeError(
                    f'Boolean value {val!r} is forbidden in LineageNodeRecord.scores[{key!r}]; '
                    'store booleans in flags: dict[str, bool]'
                )
            clean_scores[key] = _require_finite_float(val, f'scores[{key!r}]')
        object.__setattr__(self, 'scores', clean_scores)

        if not isinstance(self.flags, dict):
            raise TypeError('LineageNodeRecord.flags must be dict[str, bool]')
        clean_flags: dict[str, bool] = {}
        for key, val in self.flags.items():
            if not isinstance(key, str) or not key:
                raise TypeError('LineageNodeRecord.flags keys must be non-empty strings')
            if not isinstance(val, bool):
                raise TypeError(
                    f'Non-boolean value {val!r} is forbidden in LineageNodeRecord.flags[{key!r}]'
                )
            clean_flags[key] = val
        object.__setattr__(self, 'flags', clean_flags)

        if isinstance(self.trial_count, bool) or not isinstance(self.trial_count, int) or self.trial_count < 0:
            raise ValueError('trial_count must be a non-negative integer')
        object.__setattr__(self, 'created_at', _require_finite_float(self.created_at, 'created_at'))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LineageNodeRecord:
        return cls(
            node_id=str(data['node_id']),
            parent_id=data.get('parent_id'),
            wave_id=str(data.get('wave_id') or 'wave_0'),
            capsule_id=str(data.get('capsule_id') or 'baseline'),
            commit_or_tree=str(data.get('commit_or_tree') or BASELINE_COMMIT),
            verdict=str(data['verdict']),
            scores=dict(data.get('scores') or {}),
            flags=dict(data.get('flags') or {}),
            trial_count=int(data.get('trial_count', 0)),
            diff_sha256=str(data.get('diff_sha256') or ''),
            diff_excerpt=str(data.get('diff_excerpt') or ''),
            binary_sha256=str(data.get('binary_sha256') or ''),
            created_at=float(data.get('created_at', time.time())),
        )


# 4. FailureDiagnosticRecord (<= 1.5KB facts)
@dataclass(frozen=True)
class FailureDiagnosticRecord:
    diag_id: str
    wave_id: str
    slot_index: int
    parent_id: str
    capsule_id: str
    candidate_id: str
    stage: str
    error_summary: str
    stderr_excerpt: str = ''
    metrics: dict[str, float] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'diag_id', _require_nonempty_str(self.diag_id, 'diag_id'))
        object.__setattr__(self, 'wave_id', _require_nonempty_str(self.wave_id, 'wave_id'))
        object.__setattr__(self, 'parent_id', _require_nonempty_str(self.parent_id, 'parent_id'))
        object.__setattr__(self, 'capsule_id', _require_nonempty_str(self.capsule_id, 'capsule_id'))
        object.__setattr__(self, 'candidate_id', _require_nonempty_str(self.candidate_id, 'candidate_id'))
        object.__setattr__(self, 'stage', _require_nonempty_str(self.stage, 'stage'))
        object.__setattr__(self, 'error_summary', truncate_utf8_bytes(str(self.error_summary or 'failure'), 512))
        object.__setattr__(
            self,
            'stderr_excerpt',
            truncate_utf8_bytes(str(self.stderr_excerpt or ''), L1_STDERR_MAX_BYTES),
        )
        clean_metrics: dict[str, float] = {}
        for k, v in (self.metrics or {}).items():
            if isinstance(v, bool):
                raise TypeError(f'Boolean value forbidden in FailureDiagnosticRecord.metrics[{k!r}]')
            clean_metrics[str(k)] = _require_finite_float(v, f'metrics[{k!r}]')
        object.__setattr__(self, 'metrics', clean_metrics)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FailureDiagnosticRecord:
        return cls(
            diag_id=str(data['diag_id']),
            wave_id=str(data['wave_id']),
            slot_index=int(data.get('slot_index', 0)),
            parent_id=str(data['parent_id']),
            capsule_id=str(data['capsule_id']),
            candidate_id=str(data['candidate_id']),
            stage=str(data['stage']),
            error_summary=str(data.get('error_summary') or 'failure'),
            stderr_excerpt=str(data.get('stderr_excerpt') or ''),
            metrics=dict(data.get('metrics') or {}),
            created_at=float(data.get('created_at', time.time())),
        )


# 5. VerificationReceipt
@dataclass(frozen=True)
class VerificationReceipt:
    receipt_id: str
    candidate_id: str
    parent_id: str
    wave_id: str
    capsule_id: str
    binary_sha256: str
    verdict: str
    gsm8k_cases: int
    gsm8k_drop_pp: float
    ppl_ratio: float
    candidate_tok_s: float
    parent_tok_s: float
    speedup_ratio: float
    created_at: float = field(default_factory=time.time)
    gsm8k_accuracy: float | None = None
    gsm8k_ref_accuracy: float | None = None
    ci_low_pp: float | None = None
    ci_high_pp: float | None = None
    ppl: float | None = None
    ref_ppl: float | None = None
    ppl_tokens: int | None = None
    receipt_sha256: str = ''
    prefill_tok_s: float | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    peak_mem_mib: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'receipt_id', _require_nonempty_str(self.receipt_id, 'receipt_id'))
        object.__setattr__(self, 'candidate_id', _require_nonempty_str(self.candidate_id, 'candidate_id'))
        object.__setattr__(self, 'parent_id', _require_nonempty_str(self.parent_id, 'parent_id'))
        object.__setattr__(self, 'wave_id', _require_nonempty_str(self.wave_id, 'wave_id'))
        object.__setattr__(self, 'capsule_id', _require_nonempty_str(self.capsule_id, 'capsule_id'))
        object.__setattr__(self, 'binary_sha256', _require_nonempty_str(self.binary_sha256, 'binary_sha256'))
        if self.verdict not in {NodeVerdict.L3_PASS.value, NodeVerdict.L3_FAIL.value, NodeVerdict.BASELINE.value}:
            raise ValueError(f'Invalid VerificationReceipt verdict: {self.verdict!r}')

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationReceipt:
        def _opt_float(key: str) -> float | None:
            val = data.get(key)
            if val is None or isinstance(val, bool):
                return None
            return float(val)

        def _opt_int(key: str) -> int | None:
            val = data.get(key)
            if val is None or isinstance(val, bool):
                return None
            return int(val)

        return cls(
            receipt_id=str(data['receipt_id']),
            candidate_id=str(data['candidate_id']),
            parent_id=str(data['parent_id']),
            wave_id=str(data['wave_id']),
            capsule_id=str(data['capsule_id']),
            binary_sha256=str(data['binary_sha256']),
            verdict=str(data['verdict']),
            gsm8k_cases=int(data.get('gsm8k_cases', 0)),
            gsm8k_drop_pp=float(data.get('gsm8k_drop_pp', 0.0)),
            ppl_ratio=float(data.get('ppl_ratio', 1.0)),
            candidate_tok_s=float(data.get('candidate_tok_s', 0.0)),
            parent_tok_s=float(data.get('parent_tok_s', 0.0)),
            speedup_ratio=float(data.get('speedup_ratio', 0.0)),
            created_at=float(data.get('created_at', time.time())),
            gsm8k_accuracy=_opt_float('gsm8k_accuracy'),
            gsm8k_ref_accuracy=_opt_float('gsm8k_ref_accuracy'),
            ci_low_pp=_opt_float('ci_low_pp'),
            ci_high_pp=_opt_float('ci_high_pp'),
            ppl=_opt_float('ppl'),
            ref_ppl=_opt_float('ref_ppl'),
            ppl_tokens=_opt_int('ppl_tokens'),
            receipt_sha256=str(data.get('receipt_sha256') or ''),
            prefill_tok_s=_opt_float('prefill_tok_s'),
            ttft_ms=_opt_float('ttft_ms'),
            tpot_ms=_opt_float('tpot_ms'),
            peak_mem_mib=_opt_float('peak_mem_mib'),
        )


# 6. HardwareTacticEntry
@dataclass(frozen=True)
class HardwareTacticEntry:
    tactic_id: str
    polarity: str
    capsule_id: str
    hypothesis: str
    lesson: str
    evidence_node_ids: tuple[str, ...]
    confidence: float = 1.0
    outcome: str = 'neutral'
    measured_tok_s: float | None = None
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'tactic_id', _require_nonempty_str(self.tactic_id, 'tactic_id'))
        try:
            pol = TacticPolarity(self.polarity).value
        except ValueError as exc:
            raise ValueError(f'Invalid HardwareTacticEntry polarity: {self.polarity!r}') from exc
        object.__setattr__(self, 'polarity', pol)
        object.__setattr__(self, 'capsule_id', _require_nonempty_str(self.capsule_id, 'capsule_id'))
        object.__setattr__(self, 'lesson', _require_nonempty_str(self.lesson, 'lesson'))
        ev = tuple(str(e).strip() for e in (self.evidence_node_ids or ()) if str(e).strip())
        if not ev:
            raise ValueError('HardwareTacticEntry requires at least one evidence_node_id')
        object.__setattr__(self, 'evidence_node_ids', ev)
        object.__setattr__(self, 'confidence', _require_finite_float(self.confidence, 'confidence'))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['evidence_node_ids'] = list(self.evidence_node_ids)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HardwareTacticEntry:
        return cls(
            tactic_id=str(data['tactic_id']),
            polarity=str(data['polarity']),
            capsule_id=str(data.get('capsule_id') or data.get('cc') or 'general'),
            hypothesis=str(data.get('hypothesis') or ''),
            lesson=str(data['lesson']),
            evidence_node_ids=tuple(data.get('evidence_node_ids') or data.get('evidence_ids') or ()),
            confidence=float(data.get('confidence', 1.0)),
            outcome=str(data.get('outcome') or 'neutral'),
            measured_tok_s=(
                float(data['measured_tok_s'])
                if data.get('measured_tok_s') is not None
                else (
                    float(data['measured_decode_tok_s'])
                    if data.get('measured_decode_tok_s') is not None
                    else None
                )
            ),
            created_at=float(data.get('created_at', time.time())),
        )


# 7. CapsuleScorecard
@dataclass(frozen=True)
class CapsuleScorecard:
    capsule_id: str
    release: str = ''
    state: str = 'experimental'
    dispatches: int = 0
    build_pass_rate: float | None = None
    l3_pass_count: int = 0
    best_speedup: float | None = None
    consecutive_cu_failures: int = 0
    fallback_cpp_active: bool = False
    allowed_touches: tuple[str, ...] = ()
    fallback_cpp_touches: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['allowed_touches'] = list(self.allowed_touches)
        d['fallback_cpp_touches'] = list(self.fallback_cpp_touches)
        return d


# 8. GpuLeaseRecord
@dataclass(frozen=True)
class GpuLeaseRecord:
    target_id: str = TARGET_PROFILE_SPARK
    gpu_id: str = '0'
    job_id: str | None = None
    holder: str | None = None
    phase: str = RsiPhase.IDLE.value
    pgid: int | None = None
    mem_available_gib: float | None = None
    active_gpu_procs: int | None = None
    clear_out_passed: bool = False
    hw_gate_alert: str | None = None
    updated_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# 9. PatchCandidateDiff
@dataclass(frozen=True)
class PatchCandidateDiff:
    candidate_id: str
    wave_id: str
    slot_index: int
    parent_id: str
    capsule_id: str
    diff_text: str
    touched_paths: tuple[str, ...]
    normalized_sha256: str
    retry_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['touched_paths'] = list(self.touched_paths)
        return d


# 10. CompiledCandidateBinary
@dataclass(frozen=True)
class CompiledCandidateBinary:
    candidate_id: str
    wave_id: str
    slot_index: int
    parent_id: str
    capsule_id: str
    binary_path: str
    binary_sha256: str
    diff_sha256: str
    tree_sha: str = ''
    build_elapsed_s: float = 0.0
    cache_hit: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, 'candidate_id', _require_nonempty_str(self.candidate_id, 'candidate_id'))
        object.__setattr__(self, 'binary_path', _require_nonempty_str(self.binary_path, 'binary_path'))
        object.__setattr__(self, 'binary_sha256', _require_nonempty_str(self.binary_sha256, 'binary_sha256'))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# 11. LiveWorkerStream
@dataclass(frozen=True)
class LiveWorkerStream:
    log_path: str | None
    exists: bool
    lines: tuple[str, ...] = ()
    byte_length: int = 0
    truncated: bool = False
    updated_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['lines'] = list(self.lines)
        return d


# 12. ActorExecutionTrace
@dataclass(frozen=True)
class ActorExecutionTrace:
    trace_path: str | None
    exists: bool
    turn_count: int = 0
    last_role: str | None = None
    last_tool_or_rail: str | None = None
    byte_size: int = 0
    updated_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# 13. PromptContextBundle
@dataclass(frozen=True)
class PromptContextBundle:
    wave_id: str
    slot_index: int
    parent_id: str
    capsule_id: str
    parent_tok_s: float | None
    parent_diff_excerpt: str
    cross_branch_ref_id: str | None
    cross_branch_ref_excerpt: str
    recent_failures: tuple[dict[str, Any], ...]
    hardware_tactics: tuple[dict[str, Any], ...]
    allowed_touches: tuple[str, ...]
    rendered_prompt: str
    char_count: int
    approx_tokens: int

    def __post_init__(self) -> None:
        if self.char_count > PROMPT_CHAR_BUDGET_MAX:
            raise ValueError(
                f'PromptContextBundle char_count={self.char_count} exceeds budget {PROMPT_CHAR_BUDGET_MAX}'
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d['recent_failures'] = list(self.recent_failures)
        d['hardware_tactics'] = list(self.hardware_tactics)
        d['allowed_touches'] = list(self.allowed_touches)
        return d


# 14. WaveAttributionCard (structured <= 8KB summary for AGT_WAVE_REFLECTOR)
@dataclass(frozen=True)
class WaveAttributionCard:
    wave_id: str
    baseline_commit: str
    surviving_l1_count: int
    l3_pass_count: int
    consecutive_zero_l3_waves: int
    slot_outcomes: tuple[dict[str, Any], ...]
    failure_summaries: tuple[dict[str, Any], ...]
    capsule_cu_failures: dict[str, int]
    valid_evidence_ids: tuple[str, ...]
    byte_size: int = 0

    def to_json(self) -> str:
        payload = {
            'wave_id': self.wave_id,
            'baseline_commit': self.baseline_commit,
            'surviving_l1_count': self.surviving_l1_count,
            'l3_pass_count': self.l3_pass_count,
            'consecutive_zero_l3_waves': self.consecutive_zero_l3_waves,
            'slot_outcomes': list(self.slot_outcomes),
            'failure_summaries': list(self.failure_summaries),
            'capsule_cu_failures': dict(self.capsule_cu_failures),
            'valid_evidence_ids': list(self.valid_evidence_ids),
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if len(encoded.encode('utf-8')) > WAVE_ATTRIBUTION_MAX_BYTES:
            raise ValueError(
                f'WaveAttributionCard serialized size exceeds {WAVE_ATTRIBUTION_MAX_BYTES} bytes'
            )
        return encoded

    def to_dict(self) -> dict[str, Any]:
        data = json.loads(self.to_json())
        data['byte_size'] = len(self.to_json().encode('utf-8'))
        return data


# 15. BlackboardSnapshot (5-Block 1:1 CQRS Read Model for UI_COCKPIT_RSI_TAB)
@dataclass(frozen=True)
class BlackboardSnapshot:
    block1_hw_phase: dict[str, Any]
    block2_lineage: dict[str, Any]
    block3_wave: dict[str, Any]
    block4_knowledge: dict[str, Any]
    block5_outbox: dict[str, Any]
    actor_traces: tuple[dict[str, Any], ...] = ()
    receipts: tuple[dict[str, Any], ...] = ()
    gain_breakdown: dict[str, Any] = field(default_factory=dict)
    generated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            'block1_hw_phase': self.block1_hw_phase,
            'block2_lineage': self.block2_lineage,
            'block3_wave': self.block3_wave,
            'block4_knowledge': self.block4_knowledge,
            'block5_outbox': self.block5_outbox,
            'hw_phase': self.block1_hw_phase,
            'lineage': self.block2_lineage,
            'wave': self.block3_wave,
            'knowledge': self.block4_knowledge,
            'outbox': self.block5_outbox,
            'actor_traces': list(self.actor_traces),
            'receipts': list(self.receipts),
            'gain_breakdown': self.gain_breakdown,
            'generated_at': self.generated_at,
        }
