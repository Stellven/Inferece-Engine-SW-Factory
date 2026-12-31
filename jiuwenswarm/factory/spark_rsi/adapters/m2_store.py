"""M2 storage, tactics_ledger, cc_scorecard, plan_catalog, and replan bridge (adapters/m2_store.py)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import yaml

from jiuwenswarm.factory import cc_scorecard, store as m2_store, tactics_ledger
from ..contracts import (
    BASELINE_COMMIT,
    DEFAULT_CONTROL_TASK_ID,
    DEFAULT_DEMO_CAPSULES,
    HardwareTacticEntry,
    LINEAGE_OBS_KIND,
    PLAN_PATCH_OBS_KIND,
    TARGET_PROFILE_SPARK,
)

M2_STORE_HOST_RUN: dict[str, str] = {
    'by': 'spark_rsi.m2_store',
    'module': 'jiuwenswarm.factory.spark_rsi.adapters.m2_store',
}

_SPARK_CAPSULE_SPECS_CACHE: dict[str, dict[str, Any]] | None = None


def load_spark_capsule_specs() -> dict[str, dict[str, Any]]:
    """Load targeted builder capsule specs and their `.cpp` stop-loss fallback whitelists."""
    global _SPARK_CAPSULE_SPECS_CACHE
    if _SPARK_CAPSULE_SPECS_CACHE is not None:
        return dict(_SPARK_CAPSULE_SPECS_CACHE)
    ccs_dir = Path(__file__).resolve().parents[2] / 'ccs'
    specs: dict[str, dict[str, Any]] = {}
    for cc_yaml in sorted(ccs_dir.glob('*/cc.yaml')):
        try:
            cc_doc = yaml.safe_load(cc_yaml.read_text(encoding='utf-8')) or {}
        except (OSError, ValueError):
            continue
        cid = str(cc_doc.get('id') or '').strip()
        if cid not in DEFAULT_DEMO_CAPSULES:
            continue
        cc_path = cc_yaml.parent
        touches: list[str] = []
        fallback_touches: list[str] = []
        fallback_capsule: str | None = None
        is_builder = False
        for spec_file in sorted(cc_path.glob('components/*/component.yaml')):
            try:
                raw = yaml.safe_load(spec_file.read_text(encoding='utf-8')) or {}
            except (OSError, ValueError):
                continue
            if raw.get('kind') == 'builder_spec':
                is_builder = True
            change = raw.get('change') or {}
            if isinstance(change.get('touches'), list):
                touches = [str(x) for x in change['touches'] if str(x).strip()]
            elif isinstance(raw.get('touches'), list):
                touches = [str(x) for x in raw['touches'] if str(x).strip()]
            if isinstance(change.get('stop_loss_fallback_touches'), list):
                fallback_touches = [str(x) for x in change['stop_loss_fallback_touches'] if str(x).strip()]
            if change.get('stop_loss_fallback_capsule'):
                fallback_capsule = str(change['stop_loss_fallback_capsule']).strip()
        specs[cid] = {
            'capsule_id': cid,
            'path': str(cc_path),
            'release': str(cc_doc.get('version') or ''),
            'state': 'experimental',
            'builder': is_builder,
            'realizable': is_builder and (cc_path / 'run.py').is_file(),
            'touches': touches,
            'fallback_cpp_touches': fallback_touches,
            'fallback_capsule': fallback_capsule,
        }
    _SPARK_CAPSULE_SPECS_CACHE = specs
    return dict(specs)


def _ensure_store_task(st: m2_store.Store, task_id: str) -> None:
    try:
        st.get_task(task_id)
    except m2_store.NotFound:
        st.create_task(
            {
                'task_id': task_id,
                'objective': 'DGX Spark M3 RSI Control Plane',
                'target': {'profile': TARGET_PROFILE_SPARK},
            }
        )


def _read_baseline_tok_s_from_store(st: m2_store.Store) -> float | None:
    rows = st._db.execute(
        'SELECT "values" FROM observations WHERE kind=? ORDER BY created ASC, rowid ASC',
        (LINEAGE_OBS_KIND,),
    ).fetchall()
    base_tok: float | None = None
    for r in rows:
        try:
            vals = json.loads(r['values']) if r['values'] else {}
        except ValueError:
            continue
        if vals.get('verdict') == 'BASELINE' or vals.get('node_id') == 'baseline_9048bad8d':
            tok = (vals.get('scores') or {}).get('tok_s')
            if isinstance(tok, (int, float)) and not isinstance(tok, bool) and float(tok) > 0:
                base_tok = float(tok)
    return base_tok


def persist_tactic_entries(
    factory_home: str | Path,
    entries: Sequence[HardwareTacticEntry | dict[str, Any]],
    *,
    task_id: str = DEFAULT_CONTROL_TASK_ID,
    model_id: str | None = None,
    base_commit: str = BASELINE_COMMIT,
    baseline_tok_s: float | None = None,
) -> list[dict[str, Any]]:
    """Persist verified ``HardwareTacticEntry`` items into M2 ``tactics_ledger`` & ``TACTICS.md``."""
    resolved_model = (
        (model_id or os.environ.get('SPARK_RSI_EVAL_MODEL_ID') or 'granite-4.0-h-tiny-Q4_K_M').strip()
    )
    resolved_commit = (base_commit or BASELINE_COMMIT).strip()
    saved: list[dict[str, Any]] = []
    with m2_store.Store(Path(factory_home)) as st:
        _ensure_store_task(st, task_id)
        ref_tok_s = baseline_tok_s if baseline_tok_s is not None else _read_baseline_tok_s_from_store(st)
        for item in entries:
            raw_dict = item if isinstance(item, dict) else None
            t = item if isinstance(item, HardwareTacticEntry) else HardwareTacticEntry.from_dict(item)
            raw_lesson = t.lesson
            prefix = f'[{t.polarity}] '
            formatted_lesson = raw_lesson if raw_lesson.startswith(prefix) else f'{prefix}{raw_lesson}'
            tactic_payload: dict[str, Any] = {
                'tactic_id': t.tactic_id,
                'polarity': t.polarity,
                'capsule_id': t.capsule_id,
                'cc': t.capsule_id,
                'hypothesis': t.hypothesis,
                'lesson': formatted_lesson,
                'outcome': t.outcome,
                'evidence_ids': list(t.evidence_node_ids),
                'evidence_node_ids': list(t.evidence_node_ids),
                'target_profile': TARGET_PROFILE_SPARK,
                'model_id': resolved_model,
                'base_commit': resolved_commit,
            }
            if t.measured_tok_s is not None:
                tactic_payload['measured_decode_tok_s'] = t.measured_tok_s
                if ref_tok_s is not None and ref_tok_s > 0:
                    gain_pct = ((float(t.measured_tok_s) - float(ref_tok_s)) / float(ref_tok_s)) * 100.0
                    if math.isfinite(gain_pct):
                        tactic_payload['decode_gain_pct'] = round(gain_pct, 4)
            if raw_dict and isinstance(raw_dict.get('decode_gain_pct'), (int, float)) and not isinstance(
                raw_dict.get('decode_gain_pct'), bool
            ):
                tactic_payload['decode_gain_pct'] = float(raw_dict['decode_gain_pct'])
            saved.append(tactics_ledger.record_tactic(st, task_id, tactic_payload))
    return saved


def commit_capsule_wave(
    factory_home: str | Path,
    *,
    wave_id: str,
    wave_number: int,
    task_id: str = DEFAULT_CONTROL_TASK_ID,
    target_profile: str = TARGET_PROFILE_SPARK,
    performance_certified: bool | None = None,
) -> dict[str, Any] | None:
    """Append an idempotent ``cc_campaign_wave_commit`` marker certifying ``verified_receipts`` for ``wave_id``."""
    home = Path(factory_home).expanduser().resolve()
    if not (home / 'factory.sqlite').is_file():
        return None
    with m2_store.Store(home) as st:
        _ensure_store_task(st, task_id)
        evidence = cc_scorecard.verified_receipts(st, target_profile, wave_id)
        if not evidence:
            return None
        dispatch_sha = hashlib.sha256(cc_scorecard.encoded(evidence).encode('utf-8')).hexdigest()
        if performance_certified is None:
            resolved_cert = any(
                r.get('control_tok_s') is not None
                and r.get('candidate_tok_s') is not None
                and r.get('parity_passed') is True
                for r in evidence
            )
        else:
            resolved_cert = bool(performance_certified)
        marker_id = f'cc-wave-commit:{wave_id}:{dispatch_sha[:16]}'
        marker_vals = {
            'wave_id': wave_id,
            'wave_number': max(1, int(wave_number)),
            'target_profile': target_profile,
            'dispatch_sha256': dispatch_sha,
            'performance_certified': resolved_cert,
        }
        try:
            existing = st.read(task_id, marker_id)
            return existing['values']
        except m2_store.NotFound:
            rec = st.append_observation(
                task_id,
                {
                    'obs_id': marker_id,
                    'kind': 'cc_campaign_wave_commit',
                    'values': marker_vals,
                    'host_run': cc_scorecard.PROVENANCE,
                    'source_artifacts': [],
                    'error': {},
                    'confidence': 1.0,
                    'limitations': 'M3 Spark RSI certified CC wave commit marker.',
                },
            )
            return rec['values']


def record_capsule_wave_dispatch(
    factory_home: str | Path,
    *,
    dispatch_id: str,
    wave_id: str,
    wave_number: int,
    capsule_id: str,
    node_id: str,
    build_passed: bool,
    parity_passed: bool | None = None,
    control_tok_s: float | None = None,
    candidate_tok_s: float | None = None,
    gpu_minutes: float = 0.0,
    task_id: str = DEFAULT_CONTROL_TASK_ID,
    commit_wave: bool = True,
) -> dict[str, Any] | None:
    """Seal capsule release into ``<home>/ccstore`` and atomically record M2 ``cc_wave_finding`` + ``cc_wave_dispatch``."""
    from jiuwenswarm.ccv2.ccv2 import Host

    home = Path(factory_home).expanduser().resolve()
    specs = load_spark_capsule_specs()
    spec = specs.get(capsule_id)
    if not spec or not spec.get('path'):
        return None
    cc_host = Host(home / 'ccstore')
    sealed = cc_host.seal(Path(spec['path']))
    release_sha = str(sealed['release'] if isinstance(sealed, dict) else sealed)

    resolved_parity = bool(parity_passed) if (build_passed and parity_passed is not None) else None
    use_ctrl = float(control_tok_s) if (resolved_parity is True and control_tok_s and candidate_tok_s) else None
    use_cand = float(candidate_tok_s) if (resolved_parity is True and control_tok_s and candidate_tok_s) else None

    finding_id = 'cc-finding:' + hashlib.sha256(f'{dispatch_id}:{node_id}'.encode('utf-8')).hexdigest()[:24]
    row = {
        'dispatch_id': dispatch_id,
        'wave_id': wave_id,
        'wave_number': max(1, int(wave_number)),
        'target_profile': TARGET_PROFILE_SPARK,
        'cc_id': capsule_id,
        'release': release_sha,
        'build_passed': bool(build_passed),
        'parity_passed': resolved_parity,
        'control_tok_s': use_ctrl,
        'candidate_tok_s': use_cand,
        'gpu_minutes': max(0.0, float(gpu_minutes)),
        'finding_id': finding_id,
    }
    # Every key in ``row`` MUST appear identically in ``cc_wave_finding`` for ``cc_scorecard.verified_receipts``
    finding_vals = {**row, 'node_id': node_id}

    with m2_store.Store(home) as st:
        _ensure_store_task(st, task_id)
        try:
            st.read(task_id, finding_id)
        except m2_store.NotFound:
            st.append_observation(
                task_id,
                {
                    'obs_id': finding_id,
                    'kind': 'cc_wave_finding',
                    'values': finding_vals,
                    'host_run': cc_scorecard.PROVENANCE,
                    'source_artifacts': [],
                    'error': {},
                    'confidence': None,
                    'limitations': 'M3 Spark RSI capsule wave finding.',
                },
            )
        cc_scorecard.record_wave_receipts(st, task_id, [row])
        receipts = cc_scorecard.stored_receipts(st, TARGET_PROFILE_SPARK)
        scorecard_doc = cc_scorecard.write_scorecard(home, receipts, target_profile=TARGET_PROFILE_SPARK)

    if commit_wave:
        commit_capsule_wave(
            home,
            wave_id=wave_id,
            wave_number=max(1, int(wave_number)),
            task_id=task_id,
            target_profile=TARGET_PROFILE_SPARK,
        )
    return scorecard_doc


def refresh_cc_scorecard_file(
    factory_home: str | Path,
    *,
    target_profile: str = TARGET_PROFILE_SPARK,
) -> dict[str, Any] | None:
    """Project comparable M2 CC wave receipts onto ``<home>/cc-scorecard.json`` when present."""
    home = Path(factory_home)
    if not (home / 'factory.sqlite').is_file():
        return None
    with m2_store.Store(home) as st:
        receipts = cc_scorecard.stored_receipts(st, target_profile)
        if not receipts:
            return None
        return cc_scorecard.write_scorecard(home, receipts, target_profile=target_profile)


def read_historical_diffs(factory_home: str | Path) -> dict[str, str]:
    """Read historical candidate diffs from ``factory.sqlite`` for L0 novelty deduplication."""
    home = Path(factory_home)
    db_file = home / 'factory.sqlite'
    if not db_file.is_file():
        return {}
    diffs: dict[str, str] = {}
    st = m2_store.Store.open_readonly(home)
    try:
        rows = st._db.execute(
            'SELECT "values" FROM observations WHERE kind=? ORDER BY created ASC, rowid ASC',
            (LINEAGE_OBS_KIND,),
        ).fetchall()
        for row in rows:
            try:
                vals = json.loads(row['values']) if row['values'] else {}
            except ValueError:
                continue
            nid = str(vals.get('node_id') or '')
            diff_txt = str(vals.get('diff_excerpt') or '')
            if nid and diff_txt and diff_txt.strip() and not diff_txt.startswith('(clean stock'):
                diffs[nid] = diff_txt
    finally:
        st.close()
    return diffs


def apply_plan_patch_via_m2(
    factory_home: str | Path,
    *,
    task_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Bridge ``PLAN_PATCH`` payload into M2 taskgraph/scheduler policy state."""
    home = Path(factory_home)
    active_capsules = payload.get('active_capsules')
    plan_patch = payload.get('plan_patch')
    reason = str(payload.get('reason') or 'Operator/RSI PLAN_PATCH via Outbox')

    applied_detail: dict[str, Any] = {'task_id': task_id, 'reason': reason}
    with m2_store.Store(home) as st:
        _ensure_store_task(st, task_id)
        if isinstance(plan_patch, dict) and plan_patch:
            from jiuwenswarm.factory import taskgraph
            try:
                graph = taskgraph.plan_get(st, task_id)
                if graph.get('nodes'):
                    for op_row in plan_patch.get('ops', ()):
                        if isinstance(op_row, dict) and op_row.get('op') in {'hold', 'release', 'reopen'}:
                            taskgraph.operator_patch(
                                st,
                                task_id,
                                str(op_row['op']),
                                str(op_row['node_id']),
                                reason,
                            )
                applied_detail['plan_patch_applied'] = True
            except Exception as exc:
                applied_detail['plan_patch_note'] = str(exc)

        if isinstance(active_capsules, list) and active_capsules:
            clean_ccs = [str(c).strip() for c in active_capsules if str(c).strip()]
            applied_detail['active_capsules'] = clean_ccs

        st.append_observation(
            task_id,
            {
                'kind': PLAN_PATCH_OBS_KIND,
                'values': {**payload, **applied_detail},
                'host_run': M2_STORE_HOST_RUN,
                'source_artifacts': [],
                'error': {},
                'confidence': 1.0,
                'limitations': 'M3 Spark RSI PLAN_PATCH policy record.',
            },
        )
    return applied_detail
