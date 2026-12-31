"""Transactional Outbox router on factory.sqlite observations WAL (PY_OUTBOX_BUS).

Respects existing M2 ``store.py`` DDL and immutability triggers:
  - Zero new SQLite tables or columns.
  - Append-only writes into ``observations`` (and ``evidence`` if present).
  - Monotonic ``cmd_seq``, ``idem_key`` idempotent deduplication, ``issuer`` whitelist
    validation, TTL auto-expiration (``EXPIRED``), and ordered un-ACKed polling.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable

from .contracts import (
    ALLOWED_OUTBOX_ISSUERS,
    DEFAULT_CONTROL_TASK_ID,
    DIAGNOSTIC_OBS_KIND,
    LINEAGE_OBS_KIND,
    OUTBOX_OBS_ACK_KIND,
    OUTBOX_OBS_CMD_KIND,
    RECEIPT_OBS_KIND,
    SCORECARD_STATE_OBS_KIND,
    WAVE_SLOT_OBS_KIND,
    FailureDiagnosticRecord,
    LineageNodeRecord,
    OutboxAck,
    OutboxAckStatus,
    OutboxCommand,
    OutboxCommandType,
    VerificationReceipt,
    WaveSlotStatus,
)

# Exact M2 store.py observations & tasks fallback DDL used ONLY when opening a brand-new
# test directory before Store(home) has run; matches store.py TABLES 1:1.
_COMPAT_TASKS_DDL = (
    'CREATE TABLE IF NOT EXISTS tasks ('
    'task_id TEXT PRIMARY KEY, objective TEXT NOT NULL, constraints JSON NOT NULL, '
    'allowed_effects JSON NOT NULL, target JSON NOT NULL, budget JSON NOT NULL, '
    'revision INTEGER NOT NULL, current_decision_rev INTEGER NOT NULL, '
    'evidence_cursor INTEGER NOT NULL, created REAL NOT NULL)'
)
_COMPAT_OBSERVATIONS_DDL = (
    'CREATE TABLE IF NOT EXISTS observations ('
    'obs_id TEXT NOT NULL, task_id TEXT NOT NULL REFERENCES tasks(task_id), '
    'source_artifacts JSON NOT NULL, kind TEXT NOT NULL, "values" JSON NOT NULL, '
    'error JSON NOT NULL, host_run JSON NOT NULL, confidence REAL, '
    'limitations TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY(task_id, obs_id))'
)


def _json_encode(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


class OutboxBus:
    """Append-only transactional Outbox over ``<factory_home>/factory.sqlite``."""

    def __init__(self, factory_home: str | Path, *, default_task_id: str = DEFAULT_CONTROL_TASK_ID):
        self.home = Path(factory_home).expanduser().resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.db_path = self.home / 'factory.sqlite'
        self.default_task_id = default_task_id
        self._ensure_compatible_schema()

    @contextmanager
    def _connect_write(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute('PRAGMA synchronous=FULL')
            conn.execute('PRAGMA busy_timeout=30000')
            conn.execute('PRAGMA foreign_keys=ON')
            conn.execute('BEGIN IMMEDIATE')
            try:
                yield conn
                conn.commit()
            except Exception:
                if conn.in_transaction:
                    conn.rollback()
                raise
        finally:
            conn.close()

    @contextmanager
    def _connect_read(self):
        if not self.db_path.is_file():
            yield None
            return
        with closing(
            sqlite3.connect(self.db_path.as_uri() + '?mode=ro', uri=True, timeout=30.0)
        ) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute('PRAGMA busy_timeout=30000')
            conn.execute('PRAGMA query_only=ON')
            yield conn

    def _ensure_compatible_schema(self) -> None:
        with self._connect_write() as conn:
            conn.execute(_COMPAT_TASKS_DDL)
            conn.execute(_COMPAT_OBSERVATIONS_DDL)
            self._ensure_task_row(conn, self.default_task_id)

    @staticmethod
    def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        return row is not None

    @staticmethod
    def _ensure_task_row(conn: sqlite3.Connection, task_id: str) -> None:
        row = conn.execute('SELECT 1 FROM tasks WHERE task_id=?', (task_id,)).fetchone()
        if row is not None:
            return
        now_ts = time.time()
        conn.execute(
            'INSERT INTO tasks (task_id, objective, constraints, allowed_effects, target, '
            'budget, revision, current_decision_rev, evidence_cursor, created) '
            'VALUES (?, ?, ?, ?, ?, ?, 1, 0, 0, ?)',
            (
                task_id,
                'DGX Spark M3 RSI Control Plane',
                _json_encode({}),
                _json_encode([]),
                _json_encode({'profile': 'spark-gb10'}),
                _json_encode({}),
                now_ts,
            ),
        )

    def _append_observation_locked(
        self,
        conn: sqlite3.Connection,
        *,
        task_id: str,
        obs_id: str,
        kind: str,
        values: dict[str, Any],
        by: str,
        limitations: str,
        created: float,
    ) -> None:
        self._ensure_task_row(conn, task_id)
        host_run = {'by': by, 'module': 'jiuwenswarm.factory.spark_rsi.outbox'}
        conn.execute(
            'INSERT INTO observations '
            '(obs_id, task_id, source_artifacts, kind, "values", error, host_run, '
            'confidence, limitations, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                obs_id,
                task_id,
                _json_encode([]),
                kind,
                _json_encode(values),
                _json_encode({}),
                _json_encode(host_run),
                1.0,
                limitations,
                created,
            ),
        )
        if self._table_exists(conn, 'evidence'):
            record_obj = {
                'obs_id': obs_id,
                'task_id': task_id,
                'source_artifacts': [],
                'kind': kind,
                'values': values,
                'error': {},
                'host_run': host_run,
                'confidence': 1.0,
                'limitations': limitations,
                'created': created,
            }
            summary = _json_encode(values)[:300]
            cursor = conn.execute(
                'INSERT INTO evidence(task_id, id, type, kind, summary, created, record) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (task_id, obs_id, 'observation', kind, summary, created, _json_encode(record_obj)),
            ).lastrowid
            conn.execute('UPDATE tasks SET evidence_cursor=? WHERE task_id=?', (cursor, task_id))

    @staticmethod
    def _is_trusted_outbox_host_run(raw_host_run: Any) -> bool:
        if not raw_host_run:
            return False
        try:
            hr = json.loads(raw_host_run) if isinstance(raw_host_run, str) else raw_host_run
        except ValueError:
            return False
        return (
            isinstance(hr, dict)
            and hr.get('module') == 'jiuwenswarm.factory.spark_rsi.outbox'
            and bool(str(hr.get('by') or '').strip())
        )

    @staticmethod
    def _resolve_idempotent_obs_id_locked(
        conn: sqlite3.Connection,
        *,
        task_id: str,
        base_obs_id: str,
        values: dict[str, Any],
    ) -> str | None:
        """Return ``None`` if identical values already exist at ``base_obs_id`` (or retry slot), else next free ``obs_id``."""
        target_encoded = _json_encode(values)
        attempt = 1
        while True:
            cand_id = base_obs_id if attempt == 1 else f'{base_obs_id}:r{attempt}'
            row = conn.execute(
                'SELECT "values" FROM observations WHERE task_id=? AND obs_id=?',
                (task_id, cand_id),
            ).fetchone()
            if row is None:
                return cand_id
            try:
                existing_encoded = _json_encode(json.loads(row['values']))
            except ValueError:
                existing_encoded = str(row['values'] or '')
            if existing_encoded == target_encoded:
                return None
            attempt += 1

    @classmethod
    def _load_commands_locked(cls, conn: sqlite3.Connection, task_id: str | None = None) -> list[OutboxCommand]:
        sql = 'SELECT task_id, "values", host_run FROM observations WHERE kind=?'
        params: list[Any] = [OUTBOX_OBS_CMD_KIND]
        if task_id is not None:
            sql += ' AND task_id=?'
            params.append(task_id)
        sql += ' ORDER BY created ASC, rowid ASC'
        cmds: list[OutboxCommand] = []
        for row in conn.execute(sql, tuple(params)).fetchall():
            if not cls._is_trusted_outbox_host_run(row['host_run']):
                continue
            vals = json.loads(row['values'])
            vals.setdefault('task_id', row['task_id'])
            cmds.append(OutboxCommand.from_dict(vals))
        cmds.sort(key=lambda c: c.cmd_seq)
        return cmds

    @classmethod
    def _load_acks_locked(cls, conn: sqlite3.Connection, task_id: str | None = None) -> list[OutboxAck]:
        sql = 'SELECT task_id, "values", host_run FROM observations WHERE kind=?'
        params: list[Any] = [OUTBOX_OBS_ACK_KIND]
        if task_id is not None:
            sql += ' AND task_id=?'
            params.append(task_id)
        sql += ' ORDER BY created ASC, rowid ASC'
        acks: list[OutboxAck] = []
        for row in conn.execute(sql, tuple(params)).fetchall():
            if not cls._is_trusted_outbox_host_run(row['host_run']):
                continue
            vals = json.loads(row['values'])
            vals.setdefault('task_id', row['task_id'])
            acks.append(OutboxAck.from_dict(vals))
        acks.sort(key=lambda a: (a.cmd_seq, a.acked_at))
        return acks

    def publish(
        self,
        *,
        idem_key: str,
        issuer: str,
        cmd_type: str | OutboxCommandType,
        payload: dict[str, Any] | None = None,
        ttl_s: float = 600.0,
        issued_at: float | None = None,
        task_id: str | None = None,
    ) -> OutboxCommand:
        """Persist a monotonic, idempotent ``OutboxCommand`` into ``observations`` WAL."""
        if issuer not in ALLOWED_OUTBOX_ISSUERS:
            raise ValueError(f'Unauthorized Outbox issuer: {issuer!r}')
        ctype = cmd_type.value if isinstance(cmd_type, OutboxCommandType) else OutboxCommandType(cmd_type).value
        clean_payload = dict(payload or {})
        resolved_task = task_id or self.default_task_id
        now_ts = time.time() if issued_at is None else float(issued_at)

        with self._connect_write() as conn:
            existing_cmds = self._load_commands_locked(conn)
            for cmd in existing_cmds:
                if cmd.idem_key == idem_key:
                    if (
                        cmd.cmd_type != ctype
                        or cmd.issuer != issuer
                        or _json_encode(cmd.payload) != _json_encode(clean_payload)
                    ):
                        raise ValueError(
                            f'Conflicting OutboxCommand payload for existing idem_key={idem_key!r}'
                        )
                    return cmd

            next_seq = max((c.cmd_seq for c in existing_cmds), default=0) + 1
            command = OutboxCommand(
                cmd_seq=next_seq,
                idem_key=idem_key,
                issuer=issuer,
                cmd_type=ctype,
                payload=clean_payload,
                ttl_s=ttl_s,
                issued_at=now_ts,
                task_id=resolved_task,
            )
            idem_digest = hashlib.sha256(idem_key.encode('utf-8')).hexdigest()[:12]
            obs_id = f'rsi-cmd:{next_seq:08d}:{idem_digest}'
            self._append_observation_locked(
                conn,
                task_id=resolved_task,
                obs_id=obs_id,
                kind=OUTBOX_OBS_CMD_KIND,
                values=command.to_dict(),
                by=issuer,
                limitations='M3 Spark RSI transactional Outbox command.',
                created=now_ts,
            )
            return command

    def ack(
        self,
        cmd: OutboxCommand | int,
        *,
        consumer: str,
        status: str | OutboxAckStatus,
        detail: str = '',
        idem_key: str | None = None,
        acked_at: float | None = None,
        task_id: str | None = None,
    ) -> OutboxAck:
        """Append an idempotent ``OutboxAck`` record for ``cmd``."""
        st = status.value if isinstance(status, OutboxAckStatus) else OutboxAckStatus(status).value
        now_ts = time.time() if acked_at is None else float(acked_at)

        with self._connect_write() as conn:
            cmds_by_seq = {c.cmd_seq: c for c in self._load_commands_locked(conn)}
            cmd_seq = cmd.cmd_seq if isinstance(cmd, OutboxCommand) else int(cmd)
            target_cmd = cmds_by_seq.get(cmd_seq)
            if target_cmd is None:
                raise ValueError(f'Cannot ACK unknown OutboxCommand cmd_seq={cmd_seq}')
            resolved_idem = target_cmd.idem_key if idem_key is None else idem_key
            if resolved_idem != target_cmd.idem_key:
                raise ValueError('OutboxAck idem_key does not match target OutboxCommand')
            resolved_task = task_id or target_cmd.task_id

            for existing in self._load_acks_locked(conn):
                if existing.cmd_seq == cmd_seq and existing.consumer == consumer:
                    if existing.status != st:
                        raise ValueError(
                            f'Conflicting OutboxAck status for cmd_seq={cmd_seq}, consumer={consumer!r}: '
                            f'{existing.status} vs {st}'
                        )
                    return existing

            ack_obj = OutboxAck(
                cmd_seq=cmd_seq,
                idem_key=resolved_idem,
                consumer=consumer,
                status=st,
                detail=detail,
                acked_at=now_ts,
                task_id=resolved_task,
            )
            consumer_hash = hashlib.sha256(consumer.encode('utf-8')).hexdigest()[:10]
            obs_id = f'rsi-ack:{cmd_seq:08d}:{consumer_hash}'
            self._append_observation_locked(
                conn,
                task_id=resolved_task,
                obs_id=obs_id,
                kind=OUTBOX_OBS_ACK_KIND,
                values=ack_obj.to_dict(),
                by=consumer,
                limitations='M3 Spark RSI transactional Outbox acknowledgement.',
                created=now_ts,
            )
            return ack_obj

    def poll_unacked(
        self,
        *,
        consumer: str,
        cmd_types: Iterable[str | OutboxCommandType] | None = None,
        now_ts: float | None = None,
        task_id: str | None = None,
    ) -> list[OutboxCommand]:
        """Return un-ACKed commands in ``cmd_seq`` order, auto-marking expired commands ``EXPIRED``."""
        check_ts = time.time() if now_ts is None else float(now_ts)
        allowed_types: set[str] | None = None
        if cmd_types is not None:
            allowed_types = {
                t.value if isinstance(t, OutboxCommandType) else OutboxCommandType(t).value
                for t in cmd_types
            }

        with self._connect_write() as conn:
            commands = self._load_commands_locked(conn, task_id=task_id)
            acks = self._load_acks_locked(conn, task_id=task_id)
            acked_seqs = {a.cmd_seq for a in acks}

            pending: list[OutboxCommand] = []
            for cmd in commands:
                if allowed_types is not None and cmd.cmd_type not in allowed_types:
                    continue
                if cmd.cmd_seq in acked_seqs:
                    continue
                if cmd.is_expired(check_ts):
                    exp_ack = OutboxAck(
                        cmd_seq=cmd.cmd_seq,
                        idem_key=cmd.idem_key,
                        consumer=consumer,
                        status=OutboxAckStatus.EXPIRED.value,
                        detail=f'TTL {cmd.ttl_s}s expired before consumption',
                        acked_at=check_ts,
                        task_id=cmd.task_id,
                    )
                    consumer_hash = hashlib.sha256(consumer.encode('utf-8')).hexdigest()[:10]
                    obs_id = f'rsi-ack:{cmd.cmd_seq:08d}:{consumer_hash}'
                    self._append_observation_locked(
                        conn,
                        task_id=cmd.task_id,
                        obs_id=obs_id,
                        kind=OUTBOX_OBS_ACK_KIND,
                        values=exp_ack.to_dict(),
                        by=consumer,
                        limitations='Auto-expired stale Outbox command.',
                        created=check_ts,
                    )
                    acked_seqs.add(cmd.cmd_seq)
                    continue
                pending.append(cmd)
            return pending

    def list_commands(self, *, task_id: str | None = None) -> list[OutboxCommand]:
        with self._connect_read() as conn:
            if conn is None:
                return []
            return self._load_commands_locked(conn, task_id=task_id)

    def list_acks(self, *, task_id: str | None = None) -> list[OutboxAck]:
        with self._connect_read() as conn:
            if conn is None:
                return []
            return self._load_acks_locked(conn, task_id=task_id)

    # ------------------------------------------------------------------
    # Append-only single-source persistence helpers on observations WAL
    # ------------------------------------------------------------------
    def record_lineage_node(self, node: LineageNodeRecord, *, task_id: str | None = None) -> LineageNodeRecord:
        resolved_task = task_id or self.default_task_id
        base_obs_id = f'rsi-node:{node.node_id}:{int(node.created_at * 1000)}'
        values = node.to_dict()
        with self._connect_write() as conn:
            obs_id = self._resolve_idempotent_obs_id_locked(
                conn,
                task_id=resolved_task,
                base_obs_id=base_obs_id,
                values=values,
            )
            if obs_id is not None:
                self._append_observation_locked(
                    conn,
                    task_id=resolved_task,
                    obs_id=obs_id,
                    kind=LINEAGE_OBS_KIND,
                    values=values,
                    by='spark_rsi.lineage',
                    limitations='M3 Spark RSI lineage node snapshot.',
                    created=node.created_at,
                )
        return node

    def record_failure_diagnostic(
        self,
        diag: FailureDiagnosticRecord,
        *,
        task_id: str | None = None,
    ) -> FailureDiagnosticRecord:
        resolved_task = task_id or self.default_task_id
        base_obs_id = f'rsi-diag:{diag.diag_id}'
        values = diag.to_dict()
        with self._connect_write() as conn:
            obs_id = self._resolve_idempotent_obs_id_locked(
                conn,
                task_id=resolved_task,
                base_obs_id=base_obs_id,
                values=values,
            )
            if obs_id is not None:
                self._append_observation_locked(
                    conn,
                    task_id=resolved_task,
                    obs_id=obs_id,
                    kind=DIAGNOSTIC_OBS_KIND,
                    values=values,
                    by='spark_rsi.diagnostics',
                    limitations='M3 Spark RSI <=1.5KB failure diagnostic fact.',
                    created=diag.created_at,
                )
        return diag

    def record_verification_receipt(
        self,
        receipt: VerificationReceipt,
        *,
        task_id: str | None = None,
    ) -> VerificationReceipt:
        resolved_task = task_id or self.default_task_id
        base_obs_id = f'rsi-receipt:{receipt.receipt_id}'
        values = receipt.to_dict()
        with self._connect_write() as conn:
            obs_id = self._resolve_idempotent_obs_id_locked(
                conn,
                task_id=resolved_task,
                base_obs_id=base_obs_id,
                values=values,
            )
            if obs_id is not None:
                self._append_observation_locked(
                    conn,
                    task_id=resolved_task,
                    obs_id=obs_id,
                    kind=RECEIPT_OBS_KIND,
                    values=values,
                    by='PY_ORACLE_L3',
                    limitations='Immutable L3 verification receipt.',
                    created=receipt.created_at,
                )
        return receipt

    def record_wave_slot_status(
        self,
        wave_id: str,
        slot: WaveSlotStatus,
        *,
        task_id: str | None = None,
    ) -> WaveSlotStatus:
        resolved_task = task_id or self.default_task_id
        now_ts = time.time()
        obs_id = f'rsi-slot:{wave_id}:{slot.slot_index}:{int(now_ts * 1000000)}'
        payload = {'wave_id': wave_id, **slot.to_dict(), 'updated_at': now_ts}
        with self._connect_write() as conn:
            self._append_observation_locked(
                conn,
                task_id=resolved_task,
                obs_id=obs_id,
                kind=WAVE_SLOT_OBS_KIND,
                values=payload,
                by='PY_WAVE_EXECUTOR',
                limitations='Wave slot cascade state transition.',
                created=now_ts,
            )
        return slot

    def record_capsule_runtime_state(
        self,
        capsule_id: str,
        *,
        consecutive_cu_failures: int,
        fallback_cpp_active: bool,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_task = task_id or self.default_task_id
        now_ts = time.time()
        obs_id = f'rsi-cc-state:{capsule_id}:{int(now_ts * 1000000)}'
        payload = {
            'capsule_id': capsule_id,
            'consecutive_cu_failures': int(consecutive_cu_failures),
            'fallback_cpp_active': bool(fallback_cpp_active),
            'updated_at': now_ts,
        }
        with self._connect_write() as conn:
            self._append_observation_locked(
                conn,
                task_id=resolved_task,
                obs_id=obs_id,
                kind=SCORECARD_STATE_OBS_KIND,
                values=payload,
                by='PY_BUILDER_L1',
                limitations='Capsule .cu stop-loss runtime counter state.',
                created=now_ts,
            )
        return payload
