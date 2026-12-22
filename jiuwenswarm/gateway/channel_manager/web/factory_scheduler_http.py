"""HTTP routes for Stage 3 — ``m2-muk-2`` Scheduler (``/api/factory/scheduler``).

Ingests verified ``graph.json`` deliverables from Stage 2 Planner via
``jiuwenswarm.factory.scheduler_handoff``, initializes real ``Controller`` + SQLite ``Store``
homes registered seamlessly with ``FactoryHttpService`` (so ``/api/factory/runs/{run_id}/*``
works identically), and exposes live ``next_work``, ``finalize_brief``, preliminary->final
node contract admission (`diff`, lossless `edits`, `bound_ccs`, `cc_versions`, `refusals`),
background ``Controller.run`` execution, and operator controls.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sqlite3
import statistics
from pathlib import Path
import time
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response

from jiuwenswarm.factory import (
    ai_planner,
    node_contract,
    release as release_mod,
    run_pause,
    run_record as run_record_mod,
    scheduler,
    scheduler_actions,
    scheduler_handoff,
    taskgraph,
)
from jiuwenswarm.factory.controller import Controller
from jiuwenswarm.factory.redact import sanitize
from jiuwenswarm.gateway.channel_manager.web.factory_planner_http import read_json_body

DEV_PROXY_PORT = '5175'  # the local web port: the dev proxy forwards from it to a loopback backend


def _listed(name: str) -> set[str]:
    return {item.strip().rstrip('/').lower() for item in os.environ.get(name, '').split(',') if item.strip()}


def _loopback(address: str) -> bool:
    import ipaddress
    try:
        ip = ipaddress.ip_address((address or '').strip('[]'))
    except ValueError:
        return (address or '').lower() == 'localhost'
    return ip.is_loopback or bool(getattr(ip, 'ipv4_mapped', None) and ip.ipv4_mapped.is_loopback)


def check_origin(request: Request) -> None:
    """Guard for the run-changing scheduler routes (init, finalize, start, operator).

    A browser request must come from the page's own origin. Behind a reverse proxy the page's host reaches us as
    X-Forwarded-Host, honoured only from a trusted proxy (this machine, or an address in FACTORY_TRUSTED_PROXIES),
    since any client can set it; FACTORY_TRUSTED_ORIGINS lists further origins. A request without an Origin is not
    a browser's: it is accepted only from this machine or a trusted proxy."""
    from urllib.parse import urlsplit
    origin = request.headers.get('origin')
    client = request.client.host if request.client else ''
    trusted = _loopback(client) or client.lower() in _listed('FACTORY_TRUSTED_PROXIES')
    if not origin:
        if trusted:
            return
        raise HTTPException(403, 'Scheduler actions without an Origin are accepted only from this machine or a '
                                 'trusted proxy (FACTORY_TRUSTED_PROXIES)')
    parsed = urlsplit(origin)
    host = (request.headers.get('host') or '').lower()
    netloc = parsed.netloc.lower()
    hosts = {host}
    if trusted:
        hosts |= {h.strip().lower() for h in (request.headers.get('x-forwarded-host') or '').split(',') if h.strip()}
    if netloc and netloc in hosts or origin.rstrip('/').lower() in _listed('FACTORY_TRUSTED_ORIGINS'):
        return
    server = host.rsplit(':', 1)[0] if not host.endswith(']') else host
    if _loopback(parsed.hostname or '') and str(parsed.port or '') == DEV_PROXY_PORT and _loopback(server):
        return  # the local dev proxy (5175) forwarding to a loopback backend
    raise HTTPException(403, 'Scheduler actions need a same-origin request')

PREFIX = '/api/factory/scheduler'


def default_root() -> Path:
    if os.environ.get('FACTORY_SCHEDULER_ROOT'):
        return Path(os.environ['FACTORY_SCHEDULER_ROOT']).expanduser().resolve()
    from jiuwenswarm.common.utils import get_user_workspace_dir
    return Path(get_user_workspace_dir()).resolve() / 'factory-scheduler'


def _new_home_name() -> str:
    return time.strftime('sched-%Y%m%dT%H%M%SZ-', time.gmtime()) + uuid.uuid4().hex[:6]


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except ValueError:
        return None


_PHASE_RE = re.compile(r'(?:^|[^a-z0-9])(cold|warm)(?=$|[^a-z0-9])', re.IGNORECASE)
_SUPPORTED_STATISTICS = frozenset({'median', 'mean', 'min', 'max', 'single', 'ratio'})


def _clean_str(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text if text else None
    return None


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _number_error(value: Any) -> str:
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, (int, float)):
        return 'non_finite'
    return 'non_numeric'


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return 'NaN'
        return 'Infinity' if value > 0 else '-Infinity'
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _condition_phase(request: str, test_id: str) -> str | None:
    for raw in (request, test_id):
        if raw:
            match = _PHASE_RE.search(raw)
            if match:
                return match.group(1).lower()
    return None


def _condition_of(request: str, test_id: str) -> str:
    phase = _condition_phase(request, test_id)
    return phase if phase is not None else test_id


def _load_contract_metadata(
    store: Any,
    folder: Path,
    tid: str,
    package_id: str | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    handoff_contract = _read_json(folder / 'planner_handoff' / 'contract.json')
    if isinstance(handoff_contract, dict):
        candidates.append(handoff_contract)
    if package_id:
        try:
            pkg = json.loads(store.artifact_bytes(tid, f'lab-package:{package_id}').decode('utf-8'))
            doc = (pkg.get('contract') or {}).get('document') if isinstance(pkg, dict) else None
            if isinstance(doc, dict):
                candidates.append(doc)
        except Exception:  # noqa: BLE001
            pass

    ref_arm: dict[str, Any] = {'arm': None, 'source': 'none'}
    metric_specs: dict[str, dict[str, Any]] = {}
    for doc in candidates:
        if ref_arm['arm'] is None:
            comp = doc.get('comparison') if isinstance(doc.get('comparison'), dict) else {}
            comp_ref = _clean_str(comp.get('reference')) or _clean_str(comp.get('base')) or _clean_str(comp.get('baseline'))
            corr_ref = _clean_str(((doc.get('correctness') or {}).get('reference') or {}).get('arm')) if isinstance(doc.get('correctness'), dict) else None
            arms = doc.get('arms') if isinstance(doc.get('arms'), list) else []
            base_arm = next((_clean_str(a.get('id')) for a in arms if isinstance(a, dict) and a.get('role') == 'baseline' and _clean_str(a.get('id'))), None)
            if comp_ref:
                ref_arm = {'arm': comp_ref, 'source': 'contract comparison'}
            elif corr_ref:
                ref_arm = {'arm': corr_ref, 'source': 'contract correctness reference'}
            elif base_arm:
                ref_arm = {'arm': base_arm, 'source': 'contract arm with role baseline'}

        measurement = doc.get('measurement') if isinstance(doc.get('measurement'), dict) else {}
        primary = _clean_str(measurement.get('primary'))
        raw_metrics = measurement.get('metrics') if isinstance(measurement.get('metrics'), dict) else {}
        for mid, spec in raw_metrics.items():
            if not isinstance(mid, str) or not mid.strip() or not isinstance(spec, dict):
                continue
            if mid in metric_specs:
                continue
            better = spec.get('better') if spec.get('better') in ('lower', 'higher') else None
            metric_specs[mid] = {
                'unit': _clean_str(spec.get('unit')),
                'better': better,
                'primary': mid == primary,
            }
    return ref_arm, metric_specs


def _resolve_wave_links(
    store: Any,
    tid: str,
    meta: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    links: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def _add_entry(raw: Any, source: str) -> None:
        if not isinstance(raw, dict):
            return
        entry_sched = _clean_str(raw.get('scheduler_task_id'))
        if entry_sched is not None and entry_sched != tid:
            return
        wave_tid = _clean_str(raw.get('wave_task_id')) or _clean_str(raw.get('bluezone_wave_task'))
        if not wave_tid or wave_tid == tid:
            return
        rec = {
            'wave_task_id': wave_tid,
            'scheduler_task_id': tid,
            'scheduler_run_id': _clean_str(raw.get('scheduler_run_id')) or _clean_str(raw.get('run_id')),
            'batch_id': _clean_str(raw.get('batch_id')),
            'attempt_id': _clean_str(raw.get('attempt_id')),
            'plan_id': _clean_str(raw.get('plan_id')),
            'intent_id': _clean_str(raw.get('intent_id')),
            'contract_sha256': _clean_str(raw.get('contract_sha256')),
            'package_id': _clean_str(raw.get('package_id')),
            'request_id': _clean_str(raw.get('request_id')),
            'source': source,
        }
        key = (rec['wave_task_id'], rec['scheduler_task_id'], rec['attempt_id'], rec['batch_id'], rec['package_id'], rec['request_id'])
        if key not in seen:
            seen.add(key)
            links.append(rec)

    def _ingest_container(container: dict[str, Any], source: str, *, check_task_id: bool) -> None:
        owner_tid = _clean_str(container.get('scheduler_task_id'))
        if check_task_id and owner_tid is None:
            owner_tid = _clean_str(container.get('task_id'))
        if owner_tid is not None and owner_tid != tid:
            return
        declared_ids = container.get('scheduler_task_ids')
        if isinstance(declared_ids, list):
            clean_ids = {_clean_str(item) for item in declared_ids}
            clean_ids.discard(None)
            if clean_ids and tid not in clean_ids:
                return
        for field in ('wave_task_links', 'bluezone_wave_links', 'scheduler_task_links'):
            entries = container.get(field)
            if isinstance(entries, list):
                for entry in entries:
                    _add_entry(entry, source)
        single_wave = _clean_str(container.get('wave_task_id')) or _clean_str(container.get('bluezone_wave_task'))
        if single_wave:
            has_sched_scope = (
                check_task_id
                or owner_tid == tid
                or (isinstance(declared_ids, list) and tid in {_clean_str(item) for item in declared_ids})
            )
            if has_sched_scope:
                _add_entry({**container, 'wave_task_id': single_wave}, source)

    if isinstance(meta, dict):
        _ingest_container(meta, 'meta', check_task_id=True)

    task_row = store._db.execute('SELECT constraints FROM tasks WHERE task_id=?', (tid,)).fetchone()
    if task_row and task_row[0]:
        try:
            constraints = json.loads(task_row[0])
            if isinstance(constraints, dict):
                _ingest_container(constraints, 'task_constraints', check_task_id=True)
        except ValueError:
            pass

    link_obs = store._db.execute(
        "SELECT obs_id, \"values\" FROM observations WHERE task_id=? AND kind IN ('lab_dispatch', 'bluezone_wave_link', 'wave_link', 'lab_request') ORDER BY created DESC, rowid DESC",
        (tid,),
    ).fetchall()
    for obs_id, raw_val in link_obs:
        try:
            val = json.loads(raw_val)
        except (TypeError, ValueError):
            continue
        if isinstance(val, dict):
            # A Bluezone dispatch receipt carries task_id=<wave_task_id>, so bind via scheduler_task_id/links.
            _ingest_container(val, f'observation:{obs_id}', check_task_id=False)

    linked_ids = list(dict.fromkeys(rec['wave_task_id'] for rec in links))
    return linked_ids, links


def _check_report_binding(
    obs_task_id: str,
    tid: str,
    links: list[dict[str, Any]],
    lval: dict[str, Any],
    *,
    expected_release: str | None,
    expected_contract_sha: str | None,
    expected_attempt: str | None,
    expected_package: str | None,
    expected_request: str | None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    declared_sched = _clean_str(lval.get('scheduler_task_id'))
    if declared_sched is not None and declared_sched != tid:
        reasons.append(f'scheduler_task_id mismatch: report={declared_sched}, expected={tid}')
    declared_sched_ids = lval.get('scheduler_task_ids')
    if isinstance(declared_sched_ids, list):
        clean_ids = {_clean_str(item) for item in declared_sched_ids}
        clean_ids.discard(None)
        if clean_ids and tid not in clean_ids:
            reasons.append(f'scheduler_task_ids excludes {tid}')
    declared_links = lval.get('scheduler_task_links')
    if isinstance(declared_links, list) and declared_links:
        matched_link = any(
            isinstance(item, dict)
            and _clean_str(item.get('scheduler_task_id')) == tid
            and (obs_task_id == tid or _clean_str(item.get('wave_task_id')) == obs_task_id)
            for item in declared_links
        )
        if not matched_link:
            reasons.append(f'scheduler_task_links does not bind ({obs_task_id}, {tid})')

    matching_links = [item for item in links if item['wave_task_id'] == obs_task_id]
    if obs_task_id != tid:
        if not matching_links:
            reasons.append(f'unlinked foreign task_id={obs_task_id}')
        declared_wave = _clean_str(lval.get('wave_task_id'))
        if declared_wave is not None and declared_wave != obs_task_id:
            reasons.append(f'wave_task_id mismatch: report={declared_wave}, expected={obs_task_id}')

    report_release = _clean_str(lval.get('release_digest'))
    if expected_release is not None and report_release != expected_release:
        reasons.append(f'release_digest mismatch: report={report_release}, expected={expected_release}')

    report_contract_sha = _clean_str(lval.get('contract_sha256'))
    if expected_contract_sha is not None and report_contract_sha is not None and report_contract_sha != expected_contract_sha:
        reasons.append(f'contract_sha256 mismatch: report={report_contract_sha}, expected={expected_contract_sha}')

    report_attempt = _clean_str(lval.get('attempt_id'))
    if expected_attempt is not None and report_attempt != expected_attempt:
        reasons.append(f'attempt_id mismatch: report={report_attempt}, expected={expected_attempt}')
    elif obs_task_id != tid and matching_links:
        link_attempts = {item['attempt_id'] for item in matching_links if item.get('attempt_id')}
        if link_attempts and report_attempt not in link_attempts:
            reasons.append(f'linked wave attempt_id mismatch: report={report_attempt}, expected={sorted(link_attempts)}')

    report_pkg = _clean_str(lval.get('package_id'))
    if expected_package is not None and report_pkg != expected_package:
        reasons.append(f'package_id mismatch: report={report_pkg}, expected={expected_package}')
    report_req = _clean_str(lval.get('request_id'))
    if expected_request is not None and report_req != expected_request:
        reasons.append(f'request_id mismatch: report={report_req}, expected={expected_request}')

    return not reasons, reasons


def _report_summary(obs_task_id: str, obs_id: str, created: Any, lval: dict[str, Any], *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    problems = [str(p) for p in (lval.get('problems') or [])] if isinstance(lval.get('problems'), list) else []
    summary = {
        'evidence_id': obs_id,
        'task_id': obs_task_id,
        'created': _json_safe(created),
        'valid': lval.get('valid') is True,
        'verdict': _clean_str(lval.get('verdict')),
        'outcome': _clean_str(lval.get('outcome')),
        'request_id': _clean_str(lval.get('request_id')),
        'package_id': _clean_str(lval.get('package_id')),
        'release_digest': _clean_str(lval.get('release_digest')),
        'attempt_id': _clean_str(lval.get('attempt_id')),
        'problems': problems,
    }
    if extra:
        summary.update(extra)
    return summary


def _evaluate_result_row(ritem: dict[str, Any], index: int) -> dict[str, Any]:
    test_id = _clean_str(ritem.get('test_id')) or f'row-{index}'
    arm = _clean_str(ritem.get('arm')) or 'default'
    request = _clean_str(ritem.get('request')) or ''
    condition = _condition_of(request, test_id)
    metric = _clean_str(ritem.get('metric')) or ''
    unit = _clean_str(ritem.get('unit')) or ''
    declared_stat = _clean_str(ritem.get('statistic'))

    invalid_reasons: list[str] = []
    has_explicit_value = 'value' in ritem and ritem.get('value') is not None
    explicit_value: float | None = None
    if has_explicit_value:
        explicit_value = _finite_number(ritem.get('value'))
        if explicit_value is None:
            invalid_reasons.append(f"value is {_number_error(ritem.get('value'))}")

    raw_samples = ritem.get('samples')
    samples_list = raw_samples if isinstance(raw_samples, list) else None
    valid_samples: list[float] = []
    if samples_list is not None:
        for s_idx, item in enumerate(samples_list):
            num = _finite_number(item)
            if num is None:
                invalid_reasons.append(f'sample[{s_idx}] is {_number_error(item)}')
            else:
                valid_samples.append(num)
    elif raw_samples is not None:
        invalid_reasons.append('samples is not a list')

    interval_raw = ritem.get('interval')
    interval_out: Any = None
    if isinstance(interval_raw, dict):
        parsed_interval = {k: _finite_number(interval_raw.get(k)) for k in ('low', 'high', 'level')}
        if any(v is None for v in parsed_interval.values()):
            invalid_reasons.append('interval contains invalid numeric bound')
            interval_out = _json_safe(interval_raw)
        else:
            interval_out = parsed_interval
    elif interval_raw is not None:
        invalid_reasons.append('interval is not an object')
        interval_out = _json_safe(interval_raw)

    value: float | None = None
    value_source = 'missing'
    status = 'missing'
    effective_stat = declared_stat or ('median' if samples_list else 'single')
    statistic_source = 'declared' if declared_stat else ('default_median' if samples_list else 'reported')

    if invalid_reasons:
        status = 'invalid'
        value_source = 'invalid'
        value = None
    elif has_explicit_value and explicit_value is not None:
        status = 'valid'
        value_source = 'reported'
        value = explicit_value
        if declared_stat and declared_stat not in _SUPPORTED_STATISTICS:
            status = 'invalid'
            value_source = 'invalid'
            value = None
            invalid_reasons.append(f'unsupported statistic {declared_stat!r}')
    elif samples_list is not None and valid_samples:
        stat = declared_stat or 'median'
        effective_stat = stat
        statistic_source = 'declared' if declared_stat else 'default_median'
        if stat == 'median':
            value = float(statistics.median(valid_samples))
            status = 'valid'
            value_source = 'derived'
        elif stat == 'mean':
            value = float(statistics.fmean(valid_samples))
            status = 'valid'
            value_source = 'derived'
        elif stat == 'min':
            value = float(min(valid_samples))
            status = 'valid'
            value_source = 'derived'
        elif stat == 'max':
            value = float(max(valid_samples))
            status = 'valid'
            value_source = 'derived'
        elif stat in ('single', 'ratio'):
            if len(valid_samples) == 1:
                value = valid_samples[0]
                status = 'valid'
                value_source = 'derived'
            else:
                status = 'invalid'
                value_source = 'invalid'
                invalid_reasons.append(f'{stat} statistic requires exactly 1 sample')
        else:
            status = 'invalid'
            value_source = 'invalid'
            invalid_reasons.append(f'unsupported statistic {stat!r}')

    return {
        'key': [test_id, arm, request or condition, metric, unit, effective_stat],
        'test_id': test_id,
        'arm': arm,
        'request': request,
        'condition': condition,
        'metric': metric,
        'unit': unit,
        'statistic': effective_stat,
        'statistic_source': statistic_source,
        'value': value,
        'reported_value': _json_safe(ritem.get('value')) if has_explicit_value else None,
        'value_source': value_source,
        'status': status,
        'invalid_reasons': invalid_reasons,
        'samples': _json_safe(samples_list) if samples_list is not None else None,
        'samples_count': len(samples_list) if samples_list is not None else None,
        'valid_samples_count': len(valid_samples) if samples_list is not None else None,
        'interval': interval_out,
    }


def _baseline_match_key(row: dict[str, Any]) -> tuple[str, ...] | None:
    phase = _condition_phase(row['request'], row['test_id'])
    if row['request'] or phase:
        return ('req', row['request'], phase or '', row['metric'], row['unit'], row['statistic'])
    if row['test_id']:
        return ('test', row['test_id'], row['metric'], row['unit'], row['statistic'])
    return None


def _attach_comparisons(
    rows: list[dict[str, Any]],
    ref_arm: dict[str, Any],
    metric_specs: dict[str, dict[str, Any]],
) -> None:
    baseline_name = ref_arm.get('arm')
    base_by_key: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    if baseline_name:
        for row in rows:
            if row['arm'] == baseline_name and row['status'] == 'valid' and row['value'] is not None:
                mkey = _baseline_match_key(row)
                if mkey is not None:
                    base_by_key.setdefault(mkey, []).append(row)

    for row in rows:
        spec = metric_specs.get(row['metric']) or {}
        better = spec.get('better')
        is_ref = bool(baseline_name and row['arm'] == baseline_name)
        row['is_reference'] = is_ref
        row['baseline_arm'] = baseline_name
        row['better'] = better
        row['baseline_value'] = None
        row['delta'] = None
        row['change_pct'] = None
        row['speedup_x'] = None

        if is_ref:
            row['verdict'] = 'reference' if row['status'] == 'valid' else row['status']
            row['baseline_value'] = row['value']
            continue
        if row['status'] != 'valid' or row['value'] is None:
            row['verdict'] = row['status']
            continue

        mkey = _baseline_match_key(row)
        matches = base_by_key.get(mkey, []) if mkey is not None else []
        if len(matches) != 1:
            row['verdict'] = 'undetermined'
            continue
        base_val = matches[0]['value']
        val = row['value']
        row['baseline_value'] = base_val
        row['delta'] = val - base_val
        if base_val != 0:
            row['change_pct'] = (val - base_val) / base_val
        if base_val > 0 and val > 0:
            if better == 'lower':
                row['speedup_x'] = base_val / val
            elif better == 'higher':
                row['speedup_x'] = val / base_val
        if val == base_val:
            row['verdict'] = 'same'
        elif better in ('lower', 'higher'):
            row['verdict'] = 'better' if ((val < base_val) == (better == 'lower')) else 'worse'
        else:
            row['verdict'] = 'undetermined'


def _build_lab_readback(
    store: Any,
    folder: Path,
    tid: str,
    meta: dict[str, Any],
    release_view: dict[str, Any] | None,
) -> dict[str, Any] | None:
    linked_wave_ids, task_links = _resolve_wave_links(store, tid, meta)
    query_tids = [tid, *linked_wave_ids]
    placeholders = ','.join('?' for _ in query_tids)
    lab_rows = store._db.execute(
        f'SELECT task_id, obs_id, "values", created FROM observations '
        f'WHERE task_id IN ({placeholders}) AND kind=? ORDER BY created DESC, rowid DESC',
        (*query_tids, 'lab_report'),
    ).fetchall()
    if not lab_rows:
        return None

    expected_release = _clean_str((release_view or {}).get('release_digest'))
    expected_contract_sha = (
        _clean_str(((release_view or {}).get('contract') or {}).get('sha256'))
        or _clean_str(meta.get('contract_sha256'))
    )
    expected_attempt = _clean_str(meta.get('attempt_id'))
    expected_package = _clean_str(meta.get('package_id'))
    expected_request = _clean_str(meta.get('request_id'))

    applicable_valid: list[tuple[str, str, Any, dict[str, Any]]] = []
    applicable_rejected: list[tuple[str, str, Any, dict[str, Any]]] = []
    applicable_order: list[tuple[str, str, Any, dict[str, Any]]] = []
    unmatched_reports: list[dict[str, Any]] = []

    for obs_task_id, obs_id, raw_val, created in lab_rows:
        try:
            lval = json.loads(raw_val)
            if not isinstance(lval, dict):
                raise ValueError('lab_report values must be a JSON object')
        except (TypeError, ValueError) as exc:
            bad = {'valid': False, 'verdict': 'invalid', 'problems': [f'Malformed lab_report JSON: {exc}']}
            applicable_rejected.append((obs_task_id, obs_id, created, bad))
            applicable_order.append((obs_task_id, obs_id, created, bad))
            continue

        matched, mismatch_reasons = _check_report_binding(
            obs_task_id,
            tid,
            task_links,
            lval,
            expected_release=expected_release,
            expected_contract_sha=expected_contract_sha,
            expected_attempt=expected_attempt,
            expected_package=expected_package,
            expected_request=expected_request,
        )
        if not matched:
            unmatched_reports.append(_report_summary(obs_task_id, obs_id, created, lval, extra={'mismatch_reasons': mismatch_reasons}))
            continue

        applicable_order.append((obs_task_id, obs_id, created, lval))
        if lval.get('valid') is True:
            applicable_valid.append((obs_task_id, obs_id, created, lval))
        else:
            applicable_rejected.append((obs_task_id, obs_id, created, lval))

    selected = applicable_valid[0] if applicable_valid else (applicable_rejected[0] if applicable_rejected else None)
    latest_attempt = applicable_order[0] if applicable_order else None
    rejected_summaries = [_report_summary(t, o, c, v) for t, o, c, v in applicable_rejected]
    latest_rejected = rejected_summaries[0] if rejected_summaries else None
    latest_attempt_status = (
        _report_summary(
            latest_attempt[0],
            latest_attempt[1],
            latest_attempt[2],
            latest_attempt[3],
            extra={'differs_from_selected': selected is None or latest_attempt[1] != selected[1] or latest_attempt[0] != selected[0]},
        )
        if latest_attempt is not None
        else None
    )
    binding = {
        'scheduler_task_id': tid,
        'expected_release_digest': expected_release,
        'expected_contract_sha256': expected_contract_sha,
        'expected_attempt_id': expected_attempt,
        'expected_package_id': expected_package,
        'expected_request_id': expected_request,
        'matched': selected is not None,
    }

    if selected is None:
        return {
            'schema': 'factory.lab-report/1',
            'readback_schema': 'factory.lab-readback/2',
            'evidence_id': None,
            'evidence_task_id': None,
            'created': None,
            'request_id': None,
            'package_id': None,
            'lab_task_id': None,
            'wave_task_id': None,
            'scheduler_task_id': tid,
            'attempt_id': expected_attempt,
            'linked_wave_task_ids': linked_wave_ids,
            'task_links': task_links,
            'binding': binding,
            'valid': False,
            'verdict': 'none',
            'outcome': None,
            'summary': 'No lab report matched the current task, release, and attempt bindings.' if unmatched_reports else None,
            'lab': None,
            'release_digest': expected_release,
            'admission_id': None,
            'admitted_image': None,
            'admitted_executable_sha256': None,
            'admitted_launch_digest': None,
            'reference_arm': {'arm': None, 'source': 'none'},
            'arms': [],
            'metrics': [],
            'metric_specs': {},
            'rows': [],
            'ambiguous_conditions': False,
            'per_arm_metrics': {},
            'results': [],
            'checks': [],
            'not_run': [],
            'problems': [],
            'latest_attempt_status': latest_attempt_status,
            'latest_rejected': latest_rejected,
            'rejected_reports': rejected_summaries,
            'unmatched_reports': unmatched_reports,
        }

    obs_task_id, obs_id, created, lval = selected
    raw_results = lval.get('results') if isinstance(lval.get('results'), list) else []
    raw_checks = lval.get('checks') if isinstance(lval.get('checks'), list) else []
    is_valid = lval.get('valid') is True
    rows: list[dict[str, Any]] = []
    arm_order: list[str] = []
    metric_order: list[str] = []
    for idx, ritem in enumerate(raw_results):
        if not isinstance(ritem, dict) or not _clean_str(ritem.get('metric')):
            continue
        evaluated = _evaluate_result_row(ritem, idx)
        rows.append(evaluated)
        if evaluated['arm'] not in arm_order:
            arm_order.append(evaluated['arm'])
        if evaluated['metric'] not in metric_order:
            metric_order.append(evaluated['metric'])

    ref_arm, metric_specs = _load_contract_metadata(store, folder, tid, _clean_str(lval.get('package_id')))
    _attach_comparisons(rows, ref_arm, metric_specs)

    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        pair = (row['arm'], row['metric'])
        counts[pair] = counts.get(pair, 0) + 1
    ambiguous = any(count > 1 for count in counts.values())
    by_arm: dict[str, dict[str, Any]] = {}
    if not ambiguous:
        for row in rows:
            cell: dict[str, Any] = {
                'value': row['value'],
                'unit': row['unit'],
                'test_id': row['test_id'],
                'samples_count': row['samples_count'],
            }
            if row['status'] != 'valid':
                cell['status'] = row['status']
                if row['invalid_reasons']:
                    cell['invalid_reasons'] = row['invalid_reasons']
            by_arm.setdefault(row['arm'], {})[row['metric']] = cell

    return {
        'schema': 'factory.lab-report/1',
        'readback_schema': 'factory.lab-readback/2',
        'evidence_id': obs_id,
        'evidence_task_id': obs_task_id,
        'created': _json_safe(created),
        'request_id': _clean_str(lval.get('request_id')),
        'package_id': _clean_str(lval.get('package_id')),
        'lab_task_id': _clean_str(lval.get('lab_task_id')),
        'wave_task_id': obs_task_id if obs_task_id != tid else _clean_str(lval.get('wave_task_id')),
        'scheduler_task_id': tid,
        'attempt_id': _clean_str(lval.get('attempt_id')) or expected_attempt,
        'linked_wave_task_ids': linked_wave_ids,
        'task_links': task_links,
        'binding': binding,
        'valid': is_valid,
        'verdict': _clean_str(lval.get('verdict')) or ('invalid' if not is_valid else None),
        'outcome': _clean_str(lval.get('outcome')),
        'summary': lval.get('summary'),
        'lab': _json_safe(lval.get('lab')),
        'release_digest': _clean_str(lval.get('release_digest')),
        'admission_id': _clean_str(lval.get('admission_id')),
        'admitted_image': _json_safe(lval.get('admitted_image')),
        'admitted_executable_sha256': _clean_str(lval.get('admitted_executable_sha256')),
        'admitted_launch_digest': _clean_str(lval.get('admitted_launch_digest')),
        'reference_arm': ref_arm,
        'arms': arm_order,
        'metrics': metric_order,
        'metric_specs': metric_specs,
        'rows': rows,
        'ambiguous_conditions': ambiguous,
        'per_arm_metrics': by_arm,
        'results': _json_safe(raw_results),
        'checks': _json_safe(raw_checks),
        'not_run': _json_safe(lval.get('not_run') or []),
        'problems': [str(p) for p in (lval.get('problems') or [])] if isinstance(lval.get('problems'), list) else [],
        'latest_attempt_status': latest_attempt_status,
        'latest_rejected': latest_rejected,
        'rejected_reports': rejected_summaries,
        'unmatched_reports': unmatched_reports,
    }


class FactorySchedulerService:
    """Manage Stage 3 ``m2-muk-2`` Scheduler homes initialized from Planner ``graph.json``."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        planner_root: str | Path | None = None,
        factory_service=None,
    ):
        self.root = Path(root).expanduser().resolve() if root else default_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self.planner_root = Path(planner_root).expanduser().resolve() if planner_root else ai_planner.default_root()
        self.factory_service = None
        self.active_controllers: dict[str, asyncio.Task] = {}
        if factory_service is not None:
            self.bind_factory_service(factory_service)

    scheduler_runner = None  # one scheduler agent turn (finalize and the run); tests inject a stand-in
    controller_facade = None  # optional worker facade for deterministic test / local-lab E2E runs
    controller_jobs = None  # optional job runner for deterministic test / local-lab E2E runs

    def environment(self) -> dict[str, Any]:
        return sanitize(
            scheduler_handoff.scheduler_environment(
                self.root,
                has_custom_runner=self.scheduler_runner is not None,
            )
        )

    def bind_factory_service(self, factory_service) -> None:
        self.factory_service = factory_service
        if factory_service is not None and hasattr(factory_service, 'roots'):
            if self.root not in factory_service.roots:
                factory_service.roots = tuple(dict.fromkeys((*factory_service.roots, self.root)))

    def _homes(self) -> list[tuple[str, Path, str, dict[str, Any]]]:
        """Return ``[(run_id, home_path, task_id, handoff_meta)]``, newest first."""
        items: list[tuple[float, str, Path, str, dict[str, Any]]] = []
        if not self.root.is_dir():
            return []
        for folder in self.root.iterdir():
            if not folder.is_dir() or folder.is_symlink() or not (folder / 'factory.sqlite').is_file():
                continue
            meta = _read_json(folder / 'planner_handoff' / 'metadata.json') or {}
            tid = meta.get('task_id')
            if not tid:
                ctrl = Controller(folder)
                try:
                    rows = ctrl.store._db.execute('SELECT task_id FROM tasks ORDER BY created DESC LIMIT 1').fetchall()
                    tid = rows[0][0] if rows else None
                finally:
                    ctrl.store.close()
            if not tid:
                continue
            rid = scheduler_handoff.compute_run_id(folder, tid)
            created = float(meta.get('created_at') or folder.stat().st_mtime)
            items.append((created, rid, folder, tid, meta))
        items.sort(key=lambda t: -t[0])
        return [(rid, folder, tid, meta) for _, rid, folder, tid, meta in items]

    def _resolve(self, run_id: str) -> tuple[Path, str, dict[str, Any]]:
        for rid, folder, tid, meta in self._homes():
            if rid == run_id:
                return folder, tid, meta
        raise HTTPException(404, f'Unknown scheduled run: {run_id}')

    def init_from_payload(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(400, 'Expected JSON object')
        plan_id = payload.get('plan_id')
        graph_json = payload.get('graph_json')
        mode = str(payload.get('mode') or 'rehearse')
        req_task_id = payload.get('task_id')
        intent_id = payload.get('intent_run_id')
        prepare_checkout = payload.get('prepare_checkout')
        if prepare_checkout is not None and not isinstance(prepare_checkout, bool):
            raise HTTPException(400, '`prepare_checkout` must be a boolean')

        from . import production_studio
        policy = production_studio.settings()
        if 'plan_graph_path' in payload:
            if policy is None:
                raise HTTPException(409, 'Managed CLI handoffs require the production Studio')
            graph_path = payload['plan_graph_path']
            if 'plan_id' in payload or 'graph_json' in payload or not isinstance(graph_path, str):
                raise HTTPException(400, 'Supply a single production plan graph path')
            path = Path(graph_path)
            if path.name != 'graph.json' or path.parent.parent != self.planner_root:
                raise HTTPException(409, 'Select a graph.json stored in the production Studio planner root')
            plan_id = path.parent.name

        if not plan_id and not isinstance(graph_json, dict):
            raise HTTPException(400, 'Expected `plan_id` or `graph_json`')

        if plan_id:
            pid = str(plan_id).strip()
            if not ai_planner.PLAN_ID.fullmatch(pid):
                raise HTTPException(404, f'Unknown planning run: {pid}')
            plan_dir = (self.planner_root / pid).resolve()
            gpath = plan_dir / 'graph.json'
            if plan_dir.parent != self.planner_root or not gpath.is_file():
                raise HTTPException(404, f'Verified graph.json not found for planning run {pid}')
            source: Path | dict[str, Any] = gpath
        else:
            pid = None
            source = graph_json

        if policy is not None:
            if not pid:
                raise HTTPException(409, 'Submit a campaign through the production planner first')
            try:
                active = production_studio.active_version(policy)
            except (OSError, ValueError, sqlite3.Error) as exc:
                raise HTTPException(503, 'Production planner registry is unavailable') from exc
            try:
                record = json.loads((plan_dir / 'plan-record.json').read_text(encoding='utf-8'))
                graph = json.loads(gpath.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                raise HTTPException(409, 'A completed production plan is required') from exc
            if not all(isinstance(doc, dict) and doc.get('compiler_version') == active for doc in (record, graph)):
                raise HTTPException(409, 'Create a new plan with the active production planner')
        home_dir = self.root / _new_home_name()
        try:
            result = scheduler_handoff.ingest_graph_for_scheduler(
                source,
                home_dir,
                mode=mode,
                task_id=str(req_task_id) if req_task_id else None,
                source_plan_id=pid,
                source_intent_id=str(intent_id) if intent_id else None,
                prepare_checkout=prepare_checkout,
            )
        except ValueError as exc:
            import shutil
            shutil.rmtree(home_dir, ignore_errors=True)  # a refused hand-off leaves nothing behind
            raise HTTPException(422, str(exc)) from None

        if self.factory_service is not None:
            self.bind_factory_service(self.factory_service)
        return sanitize(result)

    def listing(self) -> dict[str, Any]:
        rows = []
        for rid, folder, tid, meta in self._homes():
            ctrl = Controller(folder)
            try:
                nw = scheduler.next_work(ctrl.store, tid)
                paused = run_pause.current(ctrl.store, tid)
                finals = scheduler.recorded_finals(ctrl.store, tid)
            finally:
                ctrl.store.close()
            rows.append({
                'run_id': rid,
                'task_id': tid,
                'home_name': folder.name,
                'mode': meta.get('mode', 'rehearse'),
                'created_at': meta.get('created_at'),
                'source_plan_id': meta.get('source_plan_id'),
                'source_intent_id': meta.get('source_intent_id'),
                'controller_running': rid in self.active_controllers,
                'paused': paused,
                'finalized_count': len({r['node_id'] for r in finals}),
                'counts': {
                    'runnable': len(nw.get('runnable') or []),
                    'to_finalize': len(nw.get('to_finalize') or []),
                    'waiting': len(nw.get('waiting') or {}),
                    'done': len(nw.get('done') or []),
                    'held': len(nw.get('held') or []),
                    'delivered': bool(nw.get('delivered')),
                },
            })
        return sanitize({'runs': rows, 'active_controllers': sorted(self.active_controllers)})

    def _extract_final_outputs(
        self,
        ctrl: Controller,
        folder: Path,
        tid: str,
        run_id: str,
        meta: dict[str, Any],
        nw: dict[str, Any],
        paused: Any,
    ) -> dict[str, Any]:
        store = ctrl.store
        # 1. Sealed Release (`factory.release/1`)
        release_view: dict[str, Any] | None = None
        rel_row = store._db.execute(
            "SELECT artifact_id, sha256, media_type, created FROM artifacts "
            "WHERE task_id=? AND (artifact_id LIKE 'release:%' OR media_type='application/vnd.factory.release+json') "
            "ORDER BY rowid DESC LIMIT 1",
            (tid,),
        ).fetchone()
        if rel_row is not None:
            try:
                rel_bytes = store.artifact_bytes(tid, rel_row[0])
                rel_doc = json.loads(rel_bytes.decode('utf-8'))
                if isinstance(rel_doc, dict) and rel_doc.get('schema') == release_mod.SCHEMA:
                    raw_id = str(rel_row[0])
                    rel_digest = (
                        raw_id.split(':', 1)[1]
                        if raw_id.startswith('release:') and len(raw_id.split(':', 1)[1]) == 64
                        else release_mod.digest_of(rel_doc)
                    )
                    src = rel_doc.get('source') or {}
                    src_bundle = src.get('bundle') or {}
                    eng = rel_doc.get('engine') or {}
                    pack = rel_doc.get('pack')
                    pack_ident = release_mod.pack_identity(pack) if isinstance(pack, dict) and pack.get('members') else None
                    launch = rel_doc.get('launch') or {}
                    release_view = {
                        'schema': rel_doc.get('schema'),
                        'artifact_id': raw_id,
                        'release_digest': rel_digest,
                        'created': rel_row[3],
                        'source_bundle': {
                            'name': src_bundle.get('name'),
                            'sha256': src_bundle.get('sha256'),
                            'bytes': src_bundle.get('size'),
                            'base_commit': src.get('base_commit'),
                            'head_tree': src.get('head_tree'),
                            'patch_sha256': (src.get('patch') or {}).get('sha256'),
                            'recipe': (src.get('recipe') or {}).get('name'),
                            'target_platform': src.get('target_platform'),
                            'repository': src.get('repository'),
                        } if src else None,
                        'image': {
                            'manifest_digest': (eng.get('manifest') or {}).get('digest'),
                            'config_digest': (eng.get('config') or {}).get('digest'),
                            'index_digest': eng.get('index_digest'),
                            'platform': eng.get('platform'),
                            'profile': (eng.get('requires') or {}).get('profile'),
                            'requires': eng.get('requires'),
                            'executable_path': (eng.get('executable') or {}).get('path'),
                            'executable_sha256': (eng.get('executable') or {}).get('sha256'),
                            'entrypoint': eng.get('entrypoint'),
                            'repository': eng.get('repository'),
                        } if eng else None,
                        'pack': pack_ident,
                        'launch': {
                            'digest': launch.get('digest'),
                            'arms': launch.get('arms') or {},
                        } if launch else None,
                        'contract': rel_doc.get('contract'),
                        'run_record_blob': rel_doc.get('run_record'),
                    }
            except Exception:  # noqa: BLE001
                release_view = None

        # 2. Lab Measurement (`factory.lab-report/1` with `factory.lab-readback/2` multidimensional rows)
        lab_view = _build_lab_readback(store, folder, tid, meta, release_view)

        # 3. Terminal Decision (`accepted` / `rejected` / `paused` / `partial` / `running` / `pending`)
        dec_rows = store._db.execute(
            "SELECT record, created FROM evidence WHERE task_id=? AND type='decision' ORDER BY cursor DESC LIMIT 20",
            (tid,),
        ).fetchall()
        terminal_dec: dict[str, Any] | None = None
        for raw_rec, dec_created in dec_rows:
            try:
                drec = json.loads(raw_rec)
            except ValueError:
                continue
            act = drec.get('action') if isinstance(drec.get('action'), dict) else {}
            atype = str(act.get('type') or '').lower()
            if atype in {'accept', 'reject', 'abandon', 'complete', 'report_inconclusive', 'stop_missing_prerequisite'}:
                terminal_dec = {
                    'action_type': atype,
                    'summary': drec.get('summary') or drec.get('hypothesis') or act.get('rationale') or act.get('reason'),
                    'decision_rev': drec.get('rev'),
                    'evidence_refs': drec.get('evidence_ids') or drec.get('evidence_refs') or [],
                    'decided_at': dec_created,
                }
                break

        ended = scheduler_actions.run_end(store, tid)
        state_doc = _read_json(folder / 'sessions' / f'{tid}.state.json') or {}
        err_log_path = folder / 'sessions' / f'{tid}.controller.error.log'
        ctrl_err = err_log_path.read_text(encoding='utf-8').strip() if err_log_path.is_file() else None
        ctrl_outcome = state_doc.get('outcome')
        stop_reason = state_doc.get('stop_reason') or ctrl_err
        is_running = run_id in self.active_controllers

        if ctrl_outcome == 'delivered':
            term_status = 'delivered'
        elif ctrl_outcome == 'accept' or (terminal_dec and terminal_dec['action_type'] == 'accept'):
            term_status = 'accepted'
        elif ctrl_outcome == 'reject' or (terminal_dec and terminal_dec['action_type'] in {'reject', 'abandon'}):
            term_status = 'rejected'
        elif ended:
            term_status = 'rejected' if ended.get('outcome') in {'rejected', 'failed'} else 'partial'
        elif ctrl_err and not is_running:
            term_status = 'paused'
        elif paused or ctrl_outcome == 'paused':
            term_status = 'paused'
        elif ctrl_outcome == 'partial':
            term_status = 'partial'
        elif terminal_dec and terminal_dec['action_type'] == 'complete':
            term_status = 'accepted' if (not lab_view or lab_view.get('verdict') == 'pass') else 'partial'
        elif is_running:
            term_status = 'running'
        elif nw.get('delivered') and lab_view and lab_view.get('verdict') == 'pass':
            term_status = 'accepted'
        else:
            term_status = 'pending'

        terminal_decision = {
            'status': term_status,
            'controller_outcome': ctrl_outcome,
            'stop_reason': stop_reason or (ended or {}).get('reason') or (paused or {}).get('reason'),
            'summary': (terminal_dec or {}).get('summary') or (lab_view or {}).get('summary'),
            'action_type': (terminal_dec or {}).get('action_type'),
            'decision_rev': (terminal_dec or {}).get('decision_rev'),
            'evidence_refs': (terminal_dec or {}).get('evidence_refs') or [],
            'decided_at': (terminal_dec or {}).get('decided_at'),
        }

        # 4. Audit Ledger & Causal Footage (`factory.run-record/2` + Stage 1-2 links)
        run_record_summary: dict[str, Any]
        if is_running and not nw.get('delivered') and release_view is None:
            run_record_summary = {
                'available': True,
                'schema': run_record_mod.SCHEMA,
                'contract_id': tid,
                'contract_sha256': meta.get('contract_sha256'),
                'release_digest': None,
                'nodes_count': len(nw.get('done') or []),
                'checks_count': 0,
                'planner_handoff': {
                    'source_plan_id': meta.get('source_plan_id'),
                    'source_intent_id': meta.get('source_intent_id'),
                },
            }
        else:
            try:
                rr = run_record_mod.run_record(store, tid)
                rr_task = rr.get('task') if isinstance(rr.get('task'), dict) else {}
                rr_contract = rr_task.get('contract') or rr.get('contract') or {}
                checks_total = sum(
                    len(n.get('node_verdicts') or []) + len(n.get('cc_signoffs') or [])
                    for n in (rr.get('nodes') or [])
                )
                run_record_summary = {
                    'available': True,
                    'schema': rr.get('schema'),
                    'contract_id': rr_contract.get('id'),
                    'contract_sha256': rr_contract.get('sha256'),
                    'release_digest': (release_view or {}).get('release_digest'),
                    'nodes_count': len(rr.get('nodes') or []),
                    'checks_count': checks_total,
                    'planner_handoff': rr_task.get('planner_handoff'),
                }
            except Exception as exc:  # noqa: BLE001
                run_record_summary = {
                    'available': False,
                    'error': str(exc)[:240],
                }

        source_plan_id = meta.get('source_plan_id')
        source_intent_id = meta.get('source_intent_id')
        audit_links = {
            'graph_json_url': f'/api/factory/planner/runs/{source_plan_id}/graph.json' if source_plan_id else None,
            'planner_bundle_url': f'/api/factory/planner/runs/{source_plan_id}/bundle.json' if source_plan_id else None,
            'planner_footage_url': (
                f'/api/factory/planner/runs/{source_plan_id}/footage?include_upstream=true&format=jsonl'
                if source_plan_id
                else None
            ),
            'intent_footage_url': (
                f'/api/factory/intent/runs/{source_intent_id}/footage?format=jsonl'
                if source_intent_id
                else None
            ),
            'run_record_url': f'{PREFIX}/runs/{run_id}/run-record',
        }

        return {
            'release': release_view,
            'lab_report': lab_view,
            'terminal_decision': terminal_decision,
            'run_record': run_record_summary,
            'audit_links': audit_links,
        }

    def run_record(self, run_id: str) -> dict[str, Any]:
        folder, tid, _ = self._resolve(run_id)
        ctrl = Controller(folder)
        try:
            doc = run_record_mod.run_record(ctrl.store, tid)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        finally:
            ctrl.store.close()
        return sanitize(doc)

    def detail(self, run_id: str) -> dict[str, Any]:
        folder, tid, meta = self._resolve(run_id)
        handoff_graph = _read_json(folder / 'planner_handoff' / 'graph.json') or {}
        handoff_contract = _read_json(folder / 'planner_handoff' / 'contract.json') or {}
        prelim_nodes = {
            n['node_id']: n
            for n in ((node_contract.from_contract(handoff_contract) or {}).get('nodes') or [])
        }

        ctrl = Controller(folder)
        try:
            task = ctrl.store.get_task(tid)
            nw = scheduler.next_work(ctrl.store, tid)
            live_graph = taskgraph.plan_get(ctrl.store, tid)
            paused = run_pause.current(ctrl.store, tid)
            finals = scheduler.recorded_finals(ctrl.store, tid)
            turns = scheduler.turn_outcomes(ctrl.store, tid)
            refusal_rows = ctrl.store._db.execute(
                'SELECT obs_id, "values", created FROM observations WHERE task_id=? AND kind=? ORDER BY created, rowid',
                (tid, scheduler.REFUSAL_KIND),
            ).fetchall()
            attempts_rows = ctrl.store._db.execute(
                'SELECT attempt_id, kind, state, started FROM attempts WHERE task_id=? ORDER BY rowid DESC LIMIT 25',
                (tid,),
            ).fetchall()
            final_outputs = self._extract_final_outputs(ctrl, folder, tid, run_id, meta, nw, paused)
        finally:
            ctrl.store.close()

        latest_final_by_node: dict[str, dict[str, Any]] = {}
        for rec in finals:
            latest_final_by_node[rec['node_id']] = rec

        refusals_by_node: dict[str, list[dict[str, Any]]] = {}
        for obs_id, raw_val, created in refusal_rows:
            val = json.loads(raw_val)
            nid = str(val.get('node_id') or '')
            refusals_by_node.setdefault(nid, []).append({
                'id': obs_id,
                'created': created,
                'outcome': val.get('outcome'),
                'problems': val.get('problems') or [],
                'rationale': val.get('rationale'),
                'by': val.get('by'),
            })

        node_contracts_view = []
        for gnode in live_graph.get('nodes') or []:
            nid = gnode['node_id']
            cname = gnode.get('node_contract') or nid
            prelim = prelim_nodes.get(cname)
            frec = latest_final_by_node.get(nid)
            node_contracts_view.append({
                'node_id': nid,
                'kind': gnode.get('kind'),
                'title': gnode.get('title'),
                'state': gnode.get('state'),
                'depends_on': gnode.get('depends_on') or [],
                'hold': gnode.get('hold'),
                'finalized': bool(gnode.get('final_contract') and frec),
                'final_digest': gnode.get('final_contract'),
                'preliminary': prelim,
                'final': frec['final'] if frec else None,
                'diff': frec['diff'] if frec else [],
                'edits': frec['edits'] if frec else None,
                'bound_ccs': (frec['final'].get('work') or {}).get('bound_ccs', []) if frec else [],
                'cc_versions': frec.get('cc_versions', {}) if frec else {},
                'rationale': frec.get('rationale') if frec else None,
                'refusals': refusals_by_node.get(nid, []),
            })

        return sanitize({
            'run_id': run_id,
            'task_id': tid,
            'factory_home': str(folder),
            'mode': meta.get('mode', 'rehearse'),
            'source_plan_id': meta.get('source_plan_id'),
            'source_intent_id': meta.get('source_intent_id'),
            'controller_running': run_id in self.active_controllers,
            'paused': paused,
            'task': task,
            'next_work': nw,
            'graph': live_graph,
            'nodes': node_contracts_view,
            'turns': turns,
            'attempts': [
                {'attempt_id': a[0], 'kind': a[1], 'state': a[2], 'created': a[3]}
                for a in attempts_rows
            ],
            'tlc_provenance': meta.get('tlc_provenance') or {
                'execution_model': handoff_graph.get('execution_model'),
                'verification': handoff_graph.get('verification'),
            },
            'checkout': meta.get('checkout'),
            'final_outputs': final_outputs,
        })

    def node_brief(self, run_id: str, node_id: str) -> dict[str, Any]:
        folder, tid, _ = self._resolve(run_id)
        ctrl = Controller(folder)
        try:
            brief = scheduler.finalize_brief(ctrl.store, tid, node_id)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from None
        finally:
            ctrl.store.close()
        return sanitize(brief)

    def finalize(self, run_id: str, payload: Any) -> dict[str, Any]:
        folder, tid, _ = self._resolve(run_id)
        body = payload if isinstance(payload, dict) else {}
        node_id = body.get('node_id')
        final = body.get('final')
        rationale = body.get('rationale')
        preview_only = bool(body.get('preview_only', False))
        try:
            res = scheduler_handoff.finalize_node(
                folder,
                tid,
                node_id=str(node_id) if node_id else None,
                final=final if isinstance(final, dict) else None,
                rationale=str(rationale) if rationale is not None else None,
                preview_only=preview_only,
                runner=self.scheduler_runner,  # None: the scheduler agent (scheduler_agent.run_subprocess)
            )
        except scheduler_handoff.SchedulerUnavailable as exc:
            raise HTTPException(503, {'message': 'The scheduler agent is not available on this machine; finalizing '
                                      'needs it (Preview and an operator-written final do not)',
                                      'problems': exc.problems}) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return sanitize(res)

    def start_controller(self, run_id: str) -> dict[str, Any]:
        folder, tid, _ = self._resolve(run_id)
        if run_id in self.active_controllers:
            raise HTTPException(409, 'Controller is already running for this scheduled task')
        ctrl_probe = Controller(folder)
        try:
            task = ctrl_probe.store.get_task(tid)
            if not ctrl_probe.has_session(tid):
                if self.scheduler_runner is None:
                    from jiuwenswarm.factory.scheduler_agent import unavailable
                    if missing := unavailable(folder, tid):
                        raise HTTPException(503, {'message': 'The scheduler agent is not available on this machine; the '
                                                  'run needs it to finalize its nodes', 'problems': missing})
                if self.controller_facade is None:
                    from jiuwenswarm.factory.node_worker import worker_start_problem
                    from jiuwenswarm.factory.scheduler import next_work
                    if problem := worker_start_problem(folder, next_work(ctrl_probe.store, tid)):
                        raise HTTPException(503, {'message': 'The Factory worker is not ready for this run',
                                                  'problems': [problem]})
            grants = list(task.get('allowed_effects') or ['workspace.read', 'workspace.write', 'process.exec'])
        finally:
            ctrl_probe.store.close()

        async def go():
            ctrl = Controller(
                folder,
                grants=grants,
                facade=self.controller_facade,
                jobs=self.controller_jobs,
            )
            ctrl.scheduler = self.scheduler_runner  # None: the scheduler agent, as for finalize
            try:
                await ctrl.run(tid)
            except Exception as exc:
                log_p = folder / 'sessions' / f'{tid}.controller.error.log'
                log_p.parent.mkdir(parents=True, exist_ok=True)
                log_p.write_text(sanitize(str(exc)) + '\n', encoding='utf-8')
            finally:
                ctrl.store.close()
                self.active_controllers.pop(run_id, None)

        self.active_controllers[run_id] = asyncio.get_running_loop().create_task(go())
        return {'run_id': run_id, 'task_id': tid, 'started': True}

    def operator_action(self, run_id: str, payload: Any) -> dict[str, Any]:
        folder, tid, _ = self._resolve(run_id)
        if not isinstance(payload, dict):
            raise HTTPException(400, 'Expected JSON object')
        action = str(payload.get('action') or '').strip()
        reason = str(payload.get('reason') or 'Operator control from Software Factory UI').strip()[:500]
        node_id = payload.get('node_id')
        ctrl = Controller(folder)
        try:
            if action == 'pause':
                out = ctrl.pause(tid, reason, cancel_jobs=bool(payload.get('cancel_jobs', False)))
            elif action == 'resume':
                out = ctrl.lift_pause(tid, reason) or {'resumed': True}
            elif action in {'hold', 'release', 'reopen'}:
                if not node_id:
                    raise HTTPException(400, f'`node_id` is required for operator action {action!r}')
                out = ctrl.operator(tid, action, str(node_id), reason)
            else:
                raise HTTPException(400, f'Unsupported operator action {action!r}')
            nw = scheduler.next_work(ctrl.store, tid)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        finally:
            ctrl.store.close()
        return sanitize({'action': action, 'result': out, 'next_work': nw})


def attach_scheduler_routes(
    app: FastAPI,
    service: FactorySchedulerService | None = None,
    *,
    factory_service=None,
) -> FactorySchedulerService:
    from . import production_studio
    production_studio.attach(app)
    resolved_factory = factory_service or getattr(app.state, 'factory_service', None)
    service = service or FactorySchedulerService(factory_service=resolved_factory)
    if resolved_factory is not None:
        service.bind_factory_service(resolved_factory)

    async def call(fn, *args):
        try:
            return await asyncio.to_thread(fn, *args)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(500, sanitize(str(exc) or type(exc).__name__)[:400]) from None

    @app.get(PREFIX + '/environment')
    async def environment():
        return await call(service.environment)

    @app.post(PREFIX + '/init', status_code=201)
    async def init_run(request: Request):
        check_origin(request)
        payload = await read_json_body(request, max_bytes=2 * 1024 * 1024)
        return await call(service.init_from_payload, payload)

    @app.get(PREFIX + '/runs')
    async def listing():
        return await call(service.listing)

    @app.get(PREFIX + '/runs/{run_id}')
    async def detail(run_id: str):
        return await call(service.detail, run_id)

    @app.get(PREFIX + '/runs/{run_id}/run-record')
    async def run_record_route(run_id: str, download: bool = False):
        doc = await call(service.run_record, run_id)
        if download:
            body = json.dumps(doc, indent=2, ensure_ascii=False) + '\n'
            return Response(
                content=body,
                media_type='application/vnd.factory.run-record+json; charset=utf-8',
                headers={'Content-Disposition': f'attachment; filename="{run_id}-run-record.json"'},
            )
        return doc

    @app.get(PREFIX + '/runs/{run_id}/nodes/{node_id}/brief')
    async def brief(run_id: str, node_id: str):
        return await call(service.node_brief, run_id, node_id)

    @app.post(PREFIX + '/runs/{run_id}/finalize')
    async def finalize(run_id: str, request: Request):
        check_origin(request)
        try:
            payload = await read_json_body(request)
        except HTTPException:
            payload = {}
        return await call(service.finalize, run_id, payload)

    @app.post(PREFIX + '/runs/{run_id}/start', status_code=202)
    async def start(run_id: str, request: Request):
        check_origin(request)
        return service.start_controller(run_id)

    @app.post(PREFIX + '/runs/{run_id}/operator')
    async def operator(run_id: str, request: Request):
        check_origin(request)
        payload = await read_json_body(request)
        return await call(service.operator_action, run_id, payload)

    app.state.factory_scheduler_service = service
    return service
