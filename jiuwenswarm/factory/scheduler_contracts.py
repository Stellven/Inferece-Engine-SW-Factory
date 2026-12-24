"""Shared upstream boundary parsers for Scheduler task budgets and target profiles.

Single source of truth for resolving delivery/attempt budgets and hardware target
profiles across scheduler.py, scheduler_direct.py, variant_matrix.py, and
campaign_advisor.py.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

MAX_DELIVERIES = 4096


def _valid_budget(value: Any) -> int | None:
    if type(value) is int and 1 <= value <= MAX_DELIVERIES:
        return value
    return None


def _nonempty_str(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            return cleaned
    return None


def _mapping_sources(task: Any) -> list[Mapping[str, Any]]:
    if not isinstance(task, Mapping):
        return []
    sources: list[Mapping[str, Any]] = []
    seen: set[int] = set()
    for candidate in (task.get('constraints'), task.get('execution_constraints'), task):
        if isinstance(candidate, Mapping) and id(candidate) not in seen:
            seen.add(id(candidate))
            sources.append(candidate)
    return sources


def _budget_from_mapping(mapping: Mapping[str, Any]) -> int | None:
    for key in ('attempt_budget', 'deliveries_budget', 'deliveries_per_run', 'deliveries'):
        val = _valid_budget(mapping.get(key))
        if val is not None:
            return val
    deliv = mapping.get('delivery')
    if isinstance(deliv, Mapping):
        for key in ('attempt_budget', 'max_deliveries', 'min_deliveries'):
            val = _valid_budget(deliv.get(key))
            if val is not None:
                return val
    return None


def _budget_from_input(task_input: Any) -> int | None:
    if not isinstance(task_input, Mapping):
        return None
    from . import requirements as req

    raw_block, _ = req._raw_delivery_block(task_input)
    if isinstance(raw_block, Mapping):
        for key in ('attempt_budget', 'max_deliveries', 'min_deliveries'):
            if key in raw_block:
                val = _valid_budget(raw_block.get(key))
                if val is not None:
                    return val
        return None
    try:
        dinfo = req.delivery_info(task_input)
    except ValueError:
        return None
    if not dinfo.get('declared'):
        return None
    for key in ('attempt_budget', 'max_deliveries', 'min_deliveries'):
        val = _valid_budget(dinfo.get(key))
        if val is not None:
            return val
    return None


def delivery_budget_optional(
    task: Any,
    *,
    deliveries_budget: Any = None,
    task_input: Any = None,
) -> int | None:
    """Resolve explicit or declared delivery/attempt budget without falling back to a default."""
    explicit = _valid_budget(deliveries_budget)
    if explicit is not None:
        return explicit

    for src in _mapping_sources(task):
        val = _budget_from_mapping(src)
        if val is not None:
            return val

    for doc in (task_input, task.get('input') if isinstance(task, Mapping) else None):
        val = _budget_from_input(doc)
        if val is not None:
            return val
    return None


def delivery_budget(
    task: Any,
    *,
    deliveries_budget: Any = None,
    default: int = 16,
    task_input: Any = None,
) -> int:
    """Resolve delivery/attempt budget with strict integer validation (1..4096), else ``default``."""
    val = delivery_budget_optional(task, deliveries_budget=deliveries_budget, task_input=task_input)
    return val if val is not None else default


def task_target_profile(
    task: Any,
    *,
    explicit: Any = None,
    selection_options: Mapping[str, Any] | None = None,
    default: str | None = None,
) -> str | None:
    """Resolve hardware target profile without silently overriding ``task['target']``."""
    for candidate in (
        explicit,
        selection_options.get('target_profile') if isinstance(selection_options, Mapping) else None,
    ):
        resolved = _nonempty_str(candidate)
        if resolved is not None:
            return resolved

    if isinstance(task, Mapping):
        for src in _mapping_sources(task):
            resolved = _nonempty_str(src.get('target_profile'))
            if resolved is not None:
                return resolved
        raw_target = task.get('target')
        if isinstance(raw_target, Mapping):
            resolved = _nonempty_str(raw_target.get('profile'))
            if resolved is not None:
                return resolved
        else:
            resolved = _nonempty_str(raw_target)
            if resolved is not None:
                return resolved
    return default
