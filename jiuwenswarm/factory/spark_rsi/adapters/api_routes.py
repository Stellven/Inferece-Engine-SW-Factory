"""HTTP route handlers for ``GET /api/factory/cockpit/rsi/blackboard`` and ``POST /api/factory/cockpit/rsi/broadcast``."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..blackboard import BlackboardProjector
from ..contracts import ALLOWED_OUTBOX_ISSUERS, DEFAULT_SPARK_DISPATCH_DB_NAME, OutboxCommandType
from ..outbox import OutboxBus
from .m2_store import load_spark_capsule_specs

OPERATOR_UI_ALLOWED_COMMANDS: frozenset[str] = frozenset({
    OutboxCommandType.PLAN_PATCH.value,
    OutboxCommandType.STOP_LOSS_FALLBACK.value,
    OutboxCommandType.HARD_STOP.value,
})


def resolve_spark_rsi_home(cockpit_service: Any = None, explicit_home: str | Path | None = None) -> Path:
    """Resolve the active ``factory_home`` backing the Spark RSI Blackboard and Outbox."""
    if explicit_home is not None:
        return Path(explicit_home).expanduser().resolve()
    env_home = (os.environ.get('SPARK_RSI_HOME') or os.environ.get('FACTORY_HOME') or '').strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    if cockpit_service is not None:
        ra = getattr(cockpit_service, 'rsi_adapter', None)
        if ra is not None and hasattr(ra, 'resolved_home'):
            return Path(ra.resolved_home()).expanduser().resolve()
        fa = getattr(cockpit_service, 'factory_adapter', None)
        extra = getattr(fa, 'extra_store_dirs', None) or getattr(fa, '_extra_store_dirs', None)
        if extra:
            first = Path(extra[0]).expanduser().resolve()
            return first
    return (Path.home() / '.jiuwenswarm-factory').resolve()


def _resolve_aux_paths(
    home: Path,
    *,
    explicit_home_given: bool,
    dispatch_db_path: str | Path | None = None,
    worker_log_path: str | Path | None = None,
) -> tuple[Path, Path]:
    if dispatch_db_path is not None:
        dispatch_db = Path(dispatch_db_path)
    elif explicit_home_given:
        dispatch_db = home / DEFAULT_SPARK_DISPATCH_DB_NAME
    else:
        dispatch_db = Path(
            os.environ.get('SPARK_RSI_DISPATCH_DB') or (home / DEFAULT_SPARK_DISPATCH_DB_NAME)
        )

    if worker_log_path is not None:
        worker_log = Path(worker_log_path)
    elif explicit_home_given:
        worker_log = home / 'worker.log'
    else:
        worker_log = Path(os.environ.get('SPARK_RSI_WORKER_LOG') or (home / 'worker.log'))
    return dispatch_db.expanduser().resolve(), worker_log.expanduser().resolve()


def handle_get_blackboard(
    factory_home: str | Path | None = None,
    *,
    cockpit_service: Any = None,
    wave_id: str | None = None,
    dispatch_db_path: str | Path | None = None,
    worker_log_path: str | Path | None = None,
) -> dict[str, Any]:
    """Project read-only 5-block ``BlackboardSnapshot`` JSON ([E02])."""
    home = resolve_spark_rsi_home(cockpit_service, factory_home)
    dispatch_db, worker_log = _resolve_aux_paths(
        home,
        explicit_home_given=factory_home is not None,
        dispatch_db_path=dispatch_db_path,
        worker_log_path=worker_log_path,
    )
    projector = BlackboardProjector(
        home,
        dispatch_db_path=dispatch_db,
        worker_log_path=worker_log,
        capsule_specs=load_spark_capsule_specs(),
    )
    return projector.project(wave_id=wave_id).to_dict()


def handle_post_broadcast(
    payload: dict[str, Any],
    *,
    factory_home: str | Path | None = None,
    cockpit_service: Any = None,
    dispatch_db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and persist an ``OutboxCommand`` from Cockpit UI or authorized issuer ([E03], [E04])."""
    if not isinstance(payload, dict):
        raise ValueError('Broadcast request body must be a JSON object')
    issuer = str(payload.get('issuer') or 'UI_COCKPIT_RSI_TAB').strip()
    if issuer not in ALLOWED_OUTBOX_ISSUERS:
        raise ValueError(f'Unauthorized Outbox issuer: {issuer!r}')
    cmd_type = str(payload.get('cmd_type') or '').strip()
    if not cmd_type:
        raise ValueError('cmd_type is required')
    resolved_type = OutboxCommandType(cmd_type).value
    if issuer == 'UI_COCKPIT_RSI_TAB' and resolved_type not in OPERATOR_UI_ALLOWED_COMMANDS:
        raise ValueError(
            f'UI_COCKPIT_RSI_TAB may only broadcast {sorted(OPERATOR_UI_ALLOWED_COMMANDS)}, got {resolved_type}'
        )
    idem_key = str(payload.get('idem_key') or '').strip()
    if not idem_key:
        raise ValueError('idem_key is required for idempotent Outbox broadcast')
    cmd_payload = payload.get('payload')
    if cmd_payload is None:
        cmd_payload = {}
    if not isinstance(cmd_payload, dict):
        raise ValueError('payload must be a JSON object')
    ttl_s = float(payload.get('ttl_s', 600.0))

    home = resolve_spark_rsi_home(cockpit_service, factory_home)
    dispatch_db, _ = _resolve_aux_paths(
        home,
        explicit_home_given=factory_home is not None,
        dispatch_db_path=dispatch_db_path,
    )
    bus = OutboxBus(home)
    command = bus.publish(
        idem_key=idem_key,
        issuer=issuer,
        cmd_type=resolved_type,
        payload=cmd_payload,
        ttl_s=ttl_s,
    )

    immediate_ack = None
    if resolved_type == OutboxCommandType.HARD_STOP.value:
        from ..hooks import poll_controller_outbox

        acks = poll_controller_outbox(home, dispatch_db_path=dispatch_db)
        immediate_ack = next((a.to_dict() for a in acks if a.cmd_seq == command.cmd_seq), None)

    return {
        'ok': True,
        'command': command.to_dict(),
        'immediate_ack': immediate_ack,
    }
