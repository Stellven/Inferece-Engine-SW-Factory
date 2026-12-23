"""Stage 3 multidimensional readback and Bluezone/Scheduler task-ID linkage tests.

Uses real temporary SQLite Store homes, real FactorySchedulerService (and FastAPI
TestClient), and AST-isolated pure-function inspection of bluezone_wave_dispatch.py
so tests run cleanly on Windows without weakening POSIX fcntl imports.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from jiuwenswarm.factory import lab_mailbox, lab_manager, release as release_mod, scheduler_handoff
from jiuwenswarm.factory.controller import Controller
from jiuwenswarm.factory.store import Store
from jiuwenswarm.gateway.channel_manager.web.factory_scheduler_http import (
    FactorySchedulerService,
    attach_scheduler_routes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DISPATCH_PATH = REPO_ROOT / 'jiuwenswarm' / 'factory' / 'bluezone_wave_dispatch.py'


def _make_home(
    root: Path,
    task_id: str,
    *,
    contract: dict[str, Any] | None = None,
    meta_extra: dict[str, Any] | None = None,
    task_constraints: dict[str, Any] | None = None,
) -> tuple[FactorySchedulerService, Path, str]:
    svc = FactorySchedulerService(root=root)
    home = root / 'sched-t5-home'
    home.mkdir(parents=True, exist_ok=True)
    handoff_dir = home / 'planner_handoff'
    handoff_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        'task_id': task_id,
        'mode': 'live',
        'created_at': time.time(),
        'source_plan_id': 'plan-t5',
        'source_intent_id': 'intent-t5',
    }
    if meta_extra:
        meta.update(meta_extra)
    (handoff_dir / 'metadata.json').write_text(json.dumps(meta), encoding='utf-8')
    if contract is not None:
        (handoff_dir / 'contract.json').write_text(json.dumps(contract), encoding='utf-8')
    with Store(home) as store:
        store.create_task({
            'task_id': task_id,
            'objective': 'T5 readback test',
            'constraints': dict(task_constraints or {}),
        })
    run_id = scheduler_handoff.compute_run_id(home, task_id)
    return svc, home, run_id


def _put_artifact_raw(
    store: Store,
    task_id: str,
    artifact_id: str,
    raw: bytes,
    media_type: str = 'application/json',
) -> str:
    sha = hashlib.sha256(raw).hexdigest()
    rel_loc = Path('artifacts') / sha[:2] / sha
    blob_path = store.home / rel_loc
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(raw)
    store._db.execute(
        'INSERT INTO artifacts (artifact_id, task_id, sha256, size, media_type, producer_attempt, location, complete, created) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (artifact_id, task_id, sha, len(raw), media_type, None, rel_loc.as_posix(), 1, time.time()),
    )
    return sha


def _put_release(store: Store, task_id: str, digest_seed: str) -> tuple[str, str]:
    contract_sha = hashlib.sha256(digest_seed.encode()).hexdigest()
    doc = {
        'schema': release_mod.SCHEMA,
        'contract': {'id': task_id, 'sha256': contract_sha},
        'source': {
            'repository': 'https://example.invalid/repo.git',
            'base_commit': 'a' * 40,
            'head_tree': hashlib.sha1(digest_seed.encode()).hexdigest(),
            'bundle': {
                'name': f'{digest_seed}.bundle',
                'sha256': hashlib.sha256(f'bundle:{digest_seed}'.encode()).hexdigest(),
                'size': 128,
            },
        },
        'launch': {'digest': hashlib.sha256(f'launch:{digest_seed}'.encode()).hexdigest(), 'arms': {'stock': {}, 'cand': {}}},
    }
    rel_digest = release_mod.digest_of(doc)
    raw = (json.dumps(doc) + '\n').encode('utf-8')
    # Write directly into Store's blob path + SQLite table so Windows tests avoid POSIX os.O_DIRECTORY.
    _put_artifact_raw(store, task_id, f'release:{rel_digest}', raw, 'application/vnd.factory.release+json')
    return rel_digest, contract_sha


def _seed_two_store_wave(
    wave_lab_home: Path,
    *,
    wave_tid: str,
    sched_tid: str,
    request_id: str,
    package_id: str,
    attempt_id: str,
    wave_contract_sha: str,
    sched_contract_sha: str,
    results: list[dict[str, Any]],
    created: float = 50.0,
    valid: bool = True,
    verdict: str = 'pass',
    outcome: str = 'completed',
    links: list[dict[str, Any]] | None = None,
    report_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a real wave-lab Store containing envelope + attached lab-report.json + lab_report observation."""
    report_bytes = (json.dumps(report_payload or {'schema': 'factory.bluezone-lab-report/1', 'wave_task_id': wave_tid, 'results': results}, sort_keys=True) + '\n').encode('utf-8')
    report_sha = hashlib.sha256(report_bytes).hexdigest()
    file_aid = f'{request_id}:file:{report_sha[:16]}:lab-report.json'
    file_ref = {
        'name': 'lab-report.json',
        'sha256': report_sha,
        'size': len(report_bytes),
        'media_type': 'application/json',
        'artifact_id': file_aid,
    }
    body = {
        'request_id': request_id,
        'package_id': package_id,
        'outcome': outcome,
        'summary': 'two-store wave measurement',
        'lab': {'name': 'bluezone-wave', 'kind': 'command'},
        'setup': {},
        'results': results,
        'checks': [],
        'not_run': [],
    }
    manager_report_sha = hashlib.sha256(lab_mailbox.canonical(body).encode('utf-8')).hexdigest()
    envelope = {
        'id': 'msg-report-1',
        'request_id': request_id,
        'type': 'report',
        'sender': 'lab',
        'body': body,
        'files': [{k: v for k, v in file_ref.items() if k != 'artifact_id'}],
    }
    env_aid = f'{request_id}:report.json'
    env_bytes = (lab_mailbox.canonical(envelope) + '\n').encode('utf-8')
    obs_id = f'{request_id}:report'
    values: dict[str, Any] = {
        'request_id': request_id,
        'package_id': package_id,
        'valid': valid,
        'problems': [] if valid else ['rejected'],
        'lab_task_id': wave_tid,
        'contract': wave_tid,
        'contract_sha256': wave_contract_sha,
        'wave_contract_sha256': wave_contract_sha,
        'wave_task_id': wave_tid,
        'attempt_id': attempt_id,
        'scheduler_task_id': sched_tid,
        'scheduler_task_ids': [sched_tid],
        'scheduler_contract_sha256': sched_contract_sha,
        'scheduler_task_links': links or [],
        'release_digest': None,
        'verdict': verdict,
        'outcome': outcome,
        'lab': body['lab'],
        'summary': body['summary'],
        'setup': {},
        'results': results,
        'checks': [],
        'not_run': [],
        'files': [file_ref],
    }
    with Store(wave_lab_home) as wave_store:
        wave_store.create_task({'task_id': wave_tid, 'objective': 'separate wave-lab task'})
        _put_artifact_raw(wave_store, wave_tid, env_aid, env_bytes, 'application/json')
        _put_artifact_raw(wave_store, wave_tid, file_aid, report_bytes, 'application/json')
        wave_store.append_observation(wave_tid, {
            'obs_id': obs_id,
            'kind': 'lab_report',
            'created': created,
            'source_artifacts': [env_aid, file_aid],
            'values': values,
        })
    return {
        'evidence_id': obs_id,
        'manager_report_sha256': manager_report_sha,
        'report_sha256': report_sha,
    }


def _extract_lab_report(svc: FactorySchedulerService, home: Path, task_id: str, run_id: str) -> dict[str, Any]:
    meta = json.loads((home / 'planner_handoff' / 'metadata.json').read_text(encoding='utf-8'))
    ctrl = Controller(home)
    try:
        nw = {'runnable': [], 'to_finalize': [], 'waiting': {}, 'done': [], 'held': [], 'delivered': True}
        out = svc._extract_final_outputs(ctrl, home, task_id, run_id, meta, nw, None)
        return out['lab_report']
    finally:
        ctrl.store.close()


def _base_contract(primary: str = 'latency_ms', better: str = 'lower', unit: str = 'ms') -> dict[str, Any]:
    return {
        'schema': 'factory.contract/2',
        'contract_id': 't5-contract',
        'arms': [
            {'id': 'stock', 'role': 'baseline'},
            {'id': 'cand', 'role': 'candidate'},
        ],
        'correctness': {'reference': {'arm': 'stock'}},
        'measurement': {
            'primary': primary,
            'metrics': {
                primary: {'unit': unit, 'better': better},
            },
        },
    }


def _load_dispatch_pure_module() -> dict[str, Any]:
    """Load pure task-ID linkage functions from bluezone_wave_dispatch.py via AST without importing fcntl."""
    source = DISPATCH_PATH.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(DISPATCH_PATH))
    wanted = {'wave_task_id', 'scheduler_task_links'}
    nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    ns: dict[str, Any] = {'digest_of': release_mod.digest_of}
    mod = ast.Module(body=nodes, type_ignores=[])
    exec(compile(mod, str(DISPATCH_PATH), 'exec'), ns)
    return ns


def test_nc1_same_arm_metric_distinct_tests_keep_two_rows_and_exact_even_median(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-nc1',
        contract=_base_contract(primary='latency_ms', better='lower', unit='ms'),
    )
    with Store(home) as store:
        store.append_observation('sched-nc1', {
            'obs_id': 'req-1:report',
            'kind': 'lab_report',
            'created': 10.0,
            'values': {
                'request_id': 'req-1',
                'package_id': 'pkg-1',
                'lab_task_id': 'sched-nc1',
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'summary': 'two tests same arm and metric',
                'results': [
                    {'test_id': 'test-a', 'arm': 'cand', 'request': 'p512', 'metric': 'latency_ms', 'unit': 'ms', 'samples': [1, 9], 'interval': {'low': 1, 'high': 9, 'level': 0.95}},
                    {'test_id': 'test-b', 'arm': 'cand', 'request': 'p2048', 'metric': 'latency_ms', 'unit': 'ms', 'samples': [2, 10]},
                    {'test_id': 'test-a', 'arm': 'stock', 'request': 'p512', 'metric': 'latency_ms', 'unit': 'ms', 'samples': [10, 10]},
                    {'test_id': 'test-b', 'arm': 'stock', 'request': 'p2048', 'metric': 'latency_ms', 'unit': 'ms', 'samples': [3, 3]},
                ],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })

    lab = _extract_lab_report(svc, home, 'sched-nc1', run_id)
    assert lab['ambiguous_conditions'] is True
    assert lab['per_arm_metrics'] == {}
    cand_rows = [r for r in lab['rows'] if r['arm'] == 'cand' and r['metric'] == 'latency_ms']
    assert len(cand_rows) == 2
    by_test = {r['test_id']: r for r in cand_rows}
    assert by_test['test-a']['value'] == 5.0
    assert by_test['test-a']['samples'] == [1.0, 9.0]
    assert by_test['test-a']['interval'] == {'low': 1.0, 'high': 9.0, 'level': 0.95}
    assert by_test['test-a']['speedup_x'] == pytest.approx(2.0)
    assert by_test['test-a']['verdict'] == 'better'
    # Honest negative outcome: stock (3.0 ms) is faster than cand (6.0 ms) on test-b.
    assert by_test['test-b']['value'] == 6.0
    assert by_test['test-b']['baseline_value'] == 3.0
    assert by_test['test-b']['delta'] == pytest.approx(3.0)
    assert by_test['test-b']['change_pct'] == pytest.approx(1.0)
    assert by_test['test-b']['speedup_x'] == pytest.approx(0.5)
    assert by_test['test-b']['verdict'] == 'worse'


def test_nc2_declared_mean_statistic_and_missing_value_preserved(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-nc2',
        contract=_base_contract(primary='decode_tok_s', better='higher', unit='tok/s'),
    )
    with Store(home) as store:
        store.append_observation('sched-nc2', {
            'obs_id': 'req-mean:report',
            'kind': 'lab_report',
            'created': 11.0,
            'values': {
                'request_id': 'req-mean',
                'package_id': 'pkg-mean',
                'lab_task_id': 'sched-nc2',
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [
                    {'test_id': 't-mean', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'statistic': 'mean', 'samples': [1, 2, 9]},
                    {'test_id': 't-miss', 'arm': 'stock', 'request': 'tier2', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'statistic': 'mean'},
                ],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })

    lab = _extract_lab_report(svc, home, 'sched-nc2', run_id)
    by_test = {r['test_id']: r for r in lab['rows']}
    assert by_test['t-mean']['value'] == pytest.approx(4.0)
    assert by_test['t-mean']['statistic'] == 'mean'
    assert by_test['t-mean']['statistic_source'] == 'declared'
    assert by_test['t-mean']['status'] == 'valid'
    assert by_test['t-miss']['value'] is None
    assert by_test['t-miss']['status'] == 'missing'


def test_nc3_boolean_and_non_finite_samples_rejected_and_http_json_safe(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-nc3',
        contract=_base_contract(primary='decode_tok_s', better='higher', unit='tok/s'),
    )
    with Store(home) as store:
        # Insert raw SQLite JSON containing NaN/Inf to test defensive readback against malformed legacy rows.
        raw_values = json.dumps({
            'request_id': 'req-bad-num',
            'package_id': 'pkg-bad-num',
            'lab_task_id': 'sched-nc3',
            'valid': True,
            'verdict': 'pass',
            'outcome': 'completed',
            'results': [
                {'test_id': 't-bool', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'samples': [True, 3, 5]},
                {'test_id': 't-nan', 'arm': 'cand', 'request': 'tier2', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'samples': [float('nan'), 3, 5]},
                {'test_id': 't-inf-val', 'arm': 'stock', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': float('inf')},
            ],
            'checks': [],
            'not_run': [],
            'problems': [],
        }, allow_nan=True)
        store._db.execute(
            'INSERT INTO observations (obs_id, task_id, source_artifacts, kind, "values", error, host_run, confidence, limitations, created) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            ('req-bad-num:report', 'sched-nc3', '[]', 'lab_report', raw_values, '{}', '{}', None, '', 12.0),
        )

    app = FastAPI()
    attach_scheduler_routes(app, service=svc)
    client = TestClient(app)
    resp = client.get(f'/api/factory/scheduler/runs/{run_id}')
    assert resp.status_code == 200, resp.text
    lab = resp.json()['final_outputs']['lab_report']
    by_test = {r['test_id']: r for r in lab['rows']}
    assert by_test['t-bool']['status'] == 'invalid'
    assert by_test['t-bool']['value'] is None
    assert any('boolean' in reason for reason in by_test['t-bool']['invalid_reasons'])
    assert by_test['t-nan']['status'] == 'invalid'
    assert by_test['t-nan']['value'] is None
    assert any('non_finite' in reason for reason in by_test['t-nan']['invalid_reasons'])
    assert by_test['t-inf-val']['status'] == 'invalid'
    assert by_test['t-inf-val']['value'] is None
    assert any('non_finite' in reason for reason in by_test['t-inf-val']['invalid_reasons'])
    # Confirm strict RFC-8259 JSON encoding succeeded with zero bare NaN/Infinity tokens.
    json.loads(resp.text, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(f'non-JSON constant {c}')))


def test_nc4_valid_report_survives_later_rejected_report_with_diagnostics(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-nc4',
        contract=_base_contract(primary='decode_tok_s', better='higher', unit='tok/s'),
    )
    with Store(home) as store:
        rel_digest, rel_contract_sha = _put_release(store, 'sched-nc4', 'rel-nc4')
        store.append_observation('sched-nc4', {
            'obs_id': 'obs-valid-01:report',
            'kind': 'lab_report',
            'created': 20.0,
            'values': {
                'request_id': 'req-1',
                'package_id': 'pkg-1',
                'lab_task_id': 'sched-nc4',
                'release_digest': rel_digest,
                'contract_sha256': rel_contract_sha,
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'summary': 'valid run',
                'results': [
                    {'test_id': 't1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 42.5},
                ],
                'checks': [{'test_id': 't1', 'check': 'parity', 'arm': 'cand', 'verdict': 'pass'}],
                'not_run': [],
                'problems': [],
            },
        })
        store.append_observation('sched-nc4', {
            'obs_id': 'obs-rejected-02:report',
            'kind': 'lab_report',
            'created': 30.0,
            'values': {
                'request_id': 'req-2',
                'package_id': 'pkg-2',
                'lab_task_id': 'sched-nc4',
                'release_digest': rel_digest,
                'contract_sha256': rel_contract_sha,
                'valid': False,
                'verdict': 'invalid',
                'problems': ['parity receipt missing sha256'],
            },
        })

    lab = _extract_lab_report(svc, home, 'sched-nc4', run_id)
    assert lab['valid'] is True
    assert lab['evidence_id'] == 'obs-valid-01:report'
    assert lab['rows'][0]['value'] == pytest.approx(42.5)
    assert lab['latest_attempt_status']['evidence_id'] == 'obs-rejected-02:report'
    assert lab['latest_attempt_status']['valid'] is False
    assert lab['latest_attempt_status']['differs_from_selected'] is True
    assert lab['latest_rejected']['evidence_id'] == 'obs-rejected-02:report'
    assert 'parity receipt missing sha256' in lab['latest_rejected']['problems']
    assert len(lab['rejected_reports']) == 1


def test_nc5_new_release_or_attempt_never_inherits_old_measurements(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-nc5',
        contract=_base_contract(primary='decode_tok_s', better='higher', unit='tok/s'),
        meta_extra={'attempt_id': 'attempt-002'},
    )
    with Store(home) as store:
        old_rel, _ = _put_release(store, 'sched-nc5', 'rel-old')
        new_rel, _ = _put_release(store, 'sched-nc5', 'rel-new')
        assert old_rel != new_rel
        store.append_observation('sched-nc5', {
            'obs_id': 'obs-old-rel:report',
            'kind': 'lab_report',
            'created': 10.0,
            'values': {
                'request_id': 'req-old',
                'package_id': 'pkg-old',
                'lab_task_id': 'sched-nc5',
                'release_digest': old_rel,
                'attempt_id': 'attempt-001',
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [
                    {'test_id': 't1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 999.0},
                ],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })

    lab = _extract_lab_report(svc, home, 'sched-nc5', run_id)
    assert lab['valid'] is False
    assert lab['verdict'] == 'none'
    assert lab['evidence_id'] is None
    assert lab['rows'] == []
    assert lab['arms'] == []
    assert lab['metrics'] == []
    assert lab['per_arm_metrics'] == {}
    assert lab['binding']['matched'] is False
    assert len(lab['unmatched_reports']) == 1
    assert lab['unmatched_reports'][0]['evidence_id'] == 'obs-old-rel:report'
    assert any('release_digest' in r for r in lab['unmatched_reports'][0]['mismatch_reasons'])


def test_nc6_explicit_bluezone_wave_task_linkage_resolves_and_blocks_foreign_task(tmp_path: Path) -> None:
    """Real two-store B2 test: Scheduler DB holds receipt ONLY; wave-lab DB holds lab_report with distinct wave contract digest."""
    ns = _load_dispatch_pure_module()
    waves_root = tmp_path / 'waves'
    wave_dir = waves_root / 'wave-dir'
    foreign_dir = waves_root / 'foreign-dir'
    wave_tid = ns['wave_task_id'](wave_dir, 'att-77')
    foreign_tid = ns['wave_task_id'](foreign_dir, 'att-99')
    sched_contract_sha = 'c' * 64
    wave_contract_sha = 'w' * 64
    assert sched_contract_sha != wave_contract_sha
    handoff = {
        'attempt_id': 'att-77',
        'pipeline': [
            {
                'batch_id': 'wave-dir-batch1',
                'task_id': 'sched-nc6',
                'run_id': 'run-abc',
                'plan_id': 'plan-t5',
                'intent_id': 'intent-t5',
                'contract_sha256': sched_contract_sha,
            },
        ],
    }
    links = ns['scheduler_task_links'](handoff, wave_tid)
    assert len(links) == 1
    assert links[0]['wave_task_id'] == wave_tid
    assert links[0]['scheduler_task_id'] == 'sched-nc6'
    assert links[0]['attempt_id'] == 'att-77'
    assert links[0]['scheduler_contract_sha256'] == sched_contract_sha
    assert str(tmp_path) not in json.dumps(links)

    # Store B (separate wave-lab SQLite DB) owns wave_tid and the lab_report observation + artifacts.
    digests = _seed_two_store_wave(
        wave_dir / 'wave-lab',
        wave_tid=wave_tid,
        sched_tid='sched-nc6',
        request_id='req-wave',
        package_id='pkg-wave',
        attempt_id='att-77',
        wave_contract_sha=wave_contract_sha,
        sched_contract_sha=sched_contract_sha,
        results=[
            {'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 120.0},
            {'test_id': 'stock-tier1', 'arm': 'stock', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 100.0},
        ],
        links=links,
    )
    # Rogue observation in the SAME wave-lab DB self-claiming sched-nc6 MUST be ignored (not pinned by receipt).
    _seed_two_store_wave(
        wave_dir / 'wave-lab',
        wave_tid=foreign_tid,
        sched_tid='sched-nc6',
        request_id='req-foreign',
        package_id='pkg-foreign',
        attempt_id='att-77',
        wave_contract_sha='f' * 64,
        sched_contract_sha=sched_contract_sha,
        created=99.0,
        results=[
            {'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 9999.0},
        ],
    )

    # Store A (separate Scheduler SQLite DB) holds Scheduler task + immutable dispatch receipt ONLY.
    sched_root = tmp_path / 'scheduler-root'
    svc, home, run_id = _make_home(
        sched_root,
        'sched-nc6',
        contract=_base_contract(primary='decode_tok_s', better='higher', unit='tok/s'),
        meta_extra={'contract_sha256': sched_contract_sha, 'attempt_id': 'att-77'},
    )
    svc.wave_lab_roots = (waves_root.resolve(),)
    with Store(home) as store:
        store.append_observation('sched-nc6', {
            'obs_id': f'dispatch:{wave_tid}:req-wave',
            'kind': 'lab_dispatch',
            'created': 51.0,
            'values': {
                'job_id': 'job-nc6',
                'task_id': wave_tid,
                'wave_task_id': wave_tid,
                'wave_id': 'wave-dir',
                'scheduler_task_id': 'sched-nc6',
                'scheduler_task_ids': ['sched-nc6'],
                'scheduler_task_links': links,
                'attempt_id': 'att-77',
                'package_id': 'pkg-wave',
                'request_id': 'req-wave',
                'evidence_id': digests['evidence_id'],
                'wave_contract_sha256': wave_contract_sha,
                'scheduler_contract_sha256': sched_contract_sha,
                'manager_report_sha256': digests['manager_report_sha256'],
                'report_sha256': digests['report_sha256'],
            },
        })
        assert store._db.execute("SELECT COUNT(*) FROM observations WHERE kind='lab_report'").fetchone()[0] == 0

    lab = _extract_lab_report(svc, home, 'sched-nc6', run_id)
    assert lab is not None
    assert lab['evidence_id'] == 'req-wave:report'
    assert lab['evidence_task_id'] == wave_tid
    assert lab['wave_task_id'] == wave_tid
    assert lab['scheduler_task_id'] == 'sched-nc6'
    assert lab['source_store'] == 'wave-lab'
    assert wave_tid in lab['linked_wave_task_ids']
    assert foreign_tid not in lab['linked_wave_task_ids']
    by_arm = {r['arm']: r for r in lab['rows']}
    assert by_arm['cand']['value'] == pytest.approx(120.0)
    assert by_arm['cand']['speedup_x'] == pytest.approx(1.2)
    assert by_arm['cand']['verdict'] == 'better'


@pytest.mark.parametrize('tamper', ['obs_values', 'report_artifact', 'wrong_attempt', 'wrong_wave_digest', 'wrong_sched_digest', 'wrong_package', 'wrong_request'])
def test_b2_two_store_refuses_tampered_or_mismatched_reports(tmp_path: Path, tamper: str) -> None:
    ns = _load_dispatch_pure_module()
    waves_root = tmp_path / 'waves'
    wave_dir = waves_root / 'wave-bad'
    wave_tid = ns['wave_task_id'](wave_dir, 'att-1')
    sched_contract_sha = '1' * 64
    wave_contract_sha = '2' * 64
    handoff = {
        'attempt_id': 'att-1',
        'pipeline': [{'batch_id': 'b1', 'task_id': 'sched-b2', 'run_id': 'run-1', 'contract_sha256': sched_contract_sha}],
    }
    links = ns['scheduler_task_links'](handoff, wave_tid)
    digests = _seed_two_store_wave(
        wave_dir / 'wave-lab',
        wave_tid=wave_tid,
        sched_tid='sched-b2',
        request_id='req-b2',
        package_id='pkg-b2',
        attempt_id='att-other' if tamper == 'wrong_attempt' else 'att-1',
        wave_contract_sha='9' * 64 if tamper == 'wrong_wave_digest' else wave_contract_sha,
        sched_contract_sha=sched_contract_sha,
        results=[{'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 77.0}],
        links=links,
    )
    if tamper == 'obs_values':
        # Direct SQLite tamper bypassing the immutable trigger by dropping it (simulates compromised/corrupted wave-lab DB).
        with Store(wave_dir / 'wave-lab') as wstore:
            wstore._db.execute('DROP TRIGGER IF EXISTS observations_update')
            raw = wstore._db.execute('SELECT "values" FROM observations WHERE task_id=? AND obs_id=?', (wave_tid, digests['evidence_id'])).fetchone()[0]
            val = json.loads(raw)
            val['results'][0]['value'] = 999.0
            wstore._db.execute('UPDATE observations SET "values"=? WHERE task_id=? AND obs_id=?', (json.dumps(val), wave_tid, digests['evidence_id']))
    elif tamper == 'report_artifact':
        with Store(wave_dir / 'wave-lab') as wstore:
            row = wstore._db.execute('SELECT location FROM artifacts WHERE task_id=? AND artifact_id LIKE ?', (wave_tid, '%:lab-report.json')).fetchone()
            (wstore.home / row[0]).write_bytes(b'corrupted bytes')

    sched_root = tmp_path / 'sched-root'
    svc, home, run_id = _make_home(
        sched_root,
        'sched-b2',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
        meta_extra={
            'contract_sha256': '8' * 64 if tamper == 'wrong_sched_digest' else sched_contract_sha,
            'attempt_id': 'att-1',
        },
    )
    svc.wave_lab_roots = (waves_root.resolve(),)
    with Store(home) as store:
        store.append_observation('sched-b2', {
            'obs_id': 'dispatch:b2',
            'kind': 'lab_dispatch',
            'created': 55.0,
            'values': {
                'task_id': wave_tid,
                'wave_task_id': wave_tid,
                'wave_id': 'wave-bad',
                'scheduler_task_id': 'sched-b2',
                'scheduler_task_links': links,
                'attempt_id': 'att-1',
                'package_id': 'pkg-other' if tamper == 'wrong_package' else 'pkg-b2',
                'request_id': 'req-other' if tamper == 'wrong_request' else 'req-b2',
                'evidence_id': digests['evidence_id'],
                'wave_contract_sha256': wave_contract_sha,
                'scheduler_contract_sha256': sched_contract_sha,
                'manager_report_sha256': digests['manager_report_sha256'],
                'report_sha256': digests['report_sha256'],
            },
        })

    lab = _extract_lab_report(svc, home, 'sched-b2', run_id)
    assert lab is not None
    assert lab['valid'] is False
    assert lab['evidence_id'] is None
    assert lab['rows'] == []
    assert len(lab['unmatched_reports']) >= 1


def test_b2_lab_manager_emits_wave_attempt_and_distinct_contract_digests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real LabManager.report() records wave_task_id, attempt_id, scheduler_task_links, and wave_contract_sha256."""
    if not hasattr(Store, '_fsync_dir'):
        pytest.skip('Store._fsync_dir missing')
    monkeypatch.setattr(Store, '_fsync_dir', staticmethod(lambda _path: None))

    wave_home = tmp_path / 'wave-lab'
    sched_contract_sha = 'a' * 64
    with Store(wave_home) as store:
        mailbox = lab_mailbox.Mailbox(wave_home / 'mailbox')
        manager = lab_manager.LabManager(store, mailbox, route='mailbox')
        wave_tid = 'wave-' + '1' * 32
        links = [{
            'wave_task_id': wave_tid,
            'scheduler_task_id': 'sched-real',
            'scheduler_run_id': 'run-real',
            'batch_id': 'b-real',
            'attempt_id': 'att-real',
            'contract_sha256': sched_contract_sha,
            'scheduler_contract_sha256': sched_contract_sha,
        }]
        contract_doc = {
            'schema': 'factory.contract/2',
            'contract_id': wave_tid,
            'version': 1,
            'title': 'wave test',
            'purpose': 'B2 real lab_manager emission check',
            'scope': {'covers': ['decode'], 'excludes': []},
            'target': {'profile': 'bluezone-sm89'},
            'execution': {'by': 'lab_agent'},
            'subject': {'engine': {'name': 'llama-server', 'revision': 'e' * 64}, 'model': {'name': 'm.gguf', 'files': [{'name': 'm.gguf', 'size': 4, 'sha256': 'd' * 64}]}},
            'arms': [{'id': 'stock', 'role': 'baseline', 'summary': 'stock'}],
            'workload': {'tool': 'llama-server', 'argv': [], 'requests': [{'id': 'tier1', 'params': {}}]},
            'correctness': {'equivalence': 'bit_exact_tokens', 'reference': {'arm': 'stock'}, 'checks': [{'id': 'parity', 'does': 'match', 'applies_to': ['stock']}]},
            'measurement': {'primary': 'decode_tok_s', 'protocol': {'repeats': 1, 'order': 'sequential'}, 'metrics': {'decode_tok_s': {'unit': 'tok/s', 'better': 'higher', 'how': 'rate'}}},
            'extensions': {
                'factory.bluezone-wave': {
                    'wave_task_id': wave_tid,
                    'attempt_id': 'att-real',
                    'scheduler_task_ids': ['sched-real'],
                    'scheduler_task_links': links,
                },
            },
        }
        contract_path = wave_home / 'contract.json'
        contract_path.write_text(json.dumps(contract_doc), encoding='utf-8')
        wave_contract_sha = hashlib.sha256(contract_path.read_bytes()).hexdigest()
        assert wave_contract_sha != sched_contract_sha
        store.create_task({'task_id': wave_tid, 'objective': 'wave', 'contract_id': str(contract_path), 'constraints': {'contract_sha256': wave_contract_sha}})
        lab_task = {
            'schema': 'factory.lab-task/1',
            'lab_task_id': wave_tid,
            'purpose': 'B2 real lab_manager emission check',
            'contract': {'id': wave_tid},
            'constraints': {'lab_profile': 'bluezone-sm89'},
            'subjects': {'stock': {'kind': 'stock', 'identity': {'executable_sha256': 'e' * 64}}},
            'arms': {'stock': {'subject': 'stock'}},
            'tests': [{'id': 'stock-tier1', 'arms': ['stock'], 'check': 'parity', 'measure': ['decode_tok_s'], 'requests': ['tier1']}],
            'deliverables': {'files': [{'name': 'lab-report.json', 'media_type': 'application/json'}]},
        }
        pkg = manager.compose(wave_tid, lab_task)
        sent = manager.send(wave_tid, pkg['package_id'], 'job-real')
        rid = sent['request_id']
        report_file = tmp_path / 'lab-report.json'
        report_file.write_text(json.dumps({'ok': True}), encoding='utf-8')
        ref = mailbox.attach(rid, report_file, 'lab-report.json', 'application/json')
        body = {
            'schema': 'factory.lab-report/1',
            'request_id': rid,
            'package_id': pkg['package_id'],
            'lab_task_id': wave_tid,
            'contract': {'id': wave_tid, 'sha256': pkg['contract_sha256']},
            'outcome': 'completed',
            'lab': {'name': 'bluezone-wave', 'kind': 'command'},
            'summary': 'done',
            'results': [{'test_id': 'stock-tier1', 'arm': 'stock', 'request': 'tier1', 'metric': 'decode_tok_s', 'value': 55.0, 'unit': 'tok/s'}],
            'checks': [{'test_id': 'stock-tier1', 'arm': 'stock', 'check': 'parity', 'verdict': 'pass'}],
            'not_run': [],
            'limits': [],
            'files': [ref],
        }
        mailbox.post(rid, 'lab', 'accepted', {'lab': {'name': 'bluezone-wave', 'kind': 'command'}})
        mailbox.post(rid, 'lab', 'report', body, [ref])
        observed = manager.report(wave_tid, rid)
        stored_vals = store.read(wave_tid, observed['evidence_id'])['values']
        assert observed['valid'] is True, observed['problems']
        assert stored_vals['wave_task_id'] == wave_tid
        assert stored_vals['attempt_id'] == 'att-real'
        assert stored_vals['scheduler_task_id'] == 'sched-real'
        assert stored_vals['scheduler_task_ids'] == ['sched-real']
        assert stored_vals['scheduler_task_links'] == links
        assert stored_vals['wave_contract_sha256'] == pkg['contract_sha256']
        assert stored_vals['scheduler_contract_sha256'] == sched_contract_sha
        assert stored_vals['wave_contract_sha256'] != stored_vals['scheduler_contract_sha256']

    # Full end-to-end two-store readback: Scheduler DB reads the REAL LabManager.report() observation from wave-lab DB.
    sched_root = tmp_path / 'sched-e2e'
    svc, sched_home, run_id = _make_home(
        sched_root,
        'sched-real',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
        meta_extra={'contract_sha256': sched_contract_sha, 'attempt_id': 'att-real'},
    )
    svc.wave_lab_roots = (wave_home.resolve(),)
    with Store(sched_home) as sstore:
        sstore.append_observation('sched-real', {
            'obs_id': f'dispatch:{wave_tid}:{rid}',
            'kind': 'lab_dispatch',
            'created': 60.0,
            'values': {
                'task_id': wave_tid,
                'wave_task_id': wave_tid,
                'scheduler_task_id': 'sched-real',
                'scheduler_task_ids': ['sched-real'],
                'scheduler_task_links': links,
                'attempt_id': 'att-real',
                'package_id': pkg['package_id'],
                'request_id': rid,
                'evidence_id': observed['evidence_id'],
                'wave_contract_sha256': pkg['contract_sha256'],
                'scheduler_contract_sha256': sched_contract_sha,
                'manager_report_sha256': observed['report_sha256'],
                'report_sha256': ref['sha256'],
            },
        })
    lab = _extract_lab_report(svc, sched_home, 'sched-real', run_id)
    assert lab is not None
    assert lab['valid'] is True
    assert lab['source_store'] == 'wave-lab'
    assert lab['evidence_id'] == observed['evidence_id']
    assert lab['wave_task_id'] == wave_tid
    assert lab['scheduler_task_id'] == 'sched-real'
    assert lab['rows'][0]['value'] == pytest.approx(55.0)


def test_bluezone_dispatch_receipt_observation_resolves_when_task_id_is_wave_task(tmp_path: Path) -> None:
    """Real bluezone_wave_dispatch receipts carry task_id=wave_task_id plus scheduler_task_links."""
    ns = _load_dispatch_pure_module()
    wave_tid = ns['wave_task_id'](tmp_path / 'wave-r', 'att-r1')
    links = ns['scheduler_task_links']({'attempt_id': 'att-r1', 'pipeline': [{'task_id': 'sched-r', 'run_id': 'run-r'}]}, wave_tid)
    svc, home, run_id = _make_home(tmp_path, 'sched-r', contract=_base_contract('decode_tok_s', 'higher', 'tok/s'))
    with Store(home) as store:
        store.create_task({'task_id': wave_tid, 'objective': 'linked wave'})
        store.append_observation('sched-r', {
            'obs_id': 'dispatch:receipt',
            'kind': 'lab_dispatch',
            'created': 40.0,
            'values': {
                'job_id': 'job-1',
                'task_id': wave_tid,
                'wave_task_id': wave_tid,
                'attempt_id': 'att-r1',
                'scheduler_task_ids': ['sched-r'],
                'scheduler_task_links': links,
                'package_id': 'pkg-r',
                'request_id': 'req-r',
            },
        })
        store.append_observation(wave_tid, {
            'obs_id': 'req-r:report',
            'kind': 'lab_report',
            'created': 41.0,
            'values': {
                'request_id': 'req-r',
                'package_id': 'pkg-r',
                'lab_task_id': wave_tid,
                'wave_task_id': wave_tid,
                'attempt_id': 'att-r1',
                'scheduler_task_links': links,
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [{'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 88.0}],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })

    lab = _extract_lab_report(svc, home, 'sched-r', run_id)
    assert lab['evidence_id'] == 'req-r:report'
    assert lab['wave_task_id'] == wave_tid
    assert lab['scheduler_task_id'] == 'sched-r'
    assert lab['rows'][0]['value'] == pytest.approx(88.0)


def test_bluezone_dispatch_emits_explicit_task_linkage_in_compose_report_and_receipt() -> None:
    """AST check confirming _compose, _native_report, and _reconcile carry explicit scheduler_task_links."""
    source = DISPATCH_PATH.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(DISPATCH_PATH))
    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in {'_compose', '_native_report', '_reconcile'}
    }
    assert set(funcs) == {'_compose', '_native_report', '_reconcile'}
    for name, node in funcs.items():
        seg = ast.get_source_segment(source, node) or ''
        assert 'scheduler_task_links' in seg, f'{name} missing explicit scheduler_task_links'
        assert 'wave_task_id' in seg, f'{name} missing explicit wave_task_id'
    reconcile_seg = ast.get_source_segment(source, funcs['_reconcile']) or ''
    assert 'wave_contract_sha256' in reconcile_seg
    assert 'wave_id' in reconcile_seg


def test_h9_missing_contract_identity_fails_closed(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-h9-contract',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
        meta_extra={'contract_sha256': 'a' * 64},
    )
    with Store(home) as store:
        store.append_observation('sched-h9-contract', {
            'obs_id': 'missing-sha:report',
            'kind': 'lab_report',
            'created': 10.0,
            'values': {
                'request_id': 'req-1',
                'package_id': 'pkg-1',
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [{'test_id': 't1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 50.0}],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })
    lab = _extract_lab_report(svc, home, 'sched-h9-contract', run_id)
    assert lab['valid'] is False
    assert lab['evidence_id'] is None
    assert len(lab['unmatched_reports']) == 1
    assert any('contract_sha256' in r for r in lab['unmatched_reports'][0]['mismatch_reasons'])


def test_h9_malformed_observation_is_quarantined_before_rejection_history(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-h9-malformed',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
    )
    with Store(home) as store:
        store._db.execute(
            'INSERT INTO observations (obs_id, task_id, source_artifacts, kind, "values", error, host_run, confidence, limitations, created) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            ('corrupt:report', 'sched-h9-malformed', '[]', 'lab_report', '{not json', '{}', '{}', None, '', 99.0),
        )
    lab = _extract_lab_report(svc, home, 'sched-h9-malformed', run_id)
    assert lab['rejected_reports'] == []
    assert lab['latest_rejected'] is None
    assert lab['latest_attempt_status'] is None
    assert len(lab['quarantined_reports']) == 1
    assert lab['quarantined_reports'][0]['evidence_id'] == 'corrupt:report'


def test_h9_unreadable_release_fails_closed(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-h9-rel',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
    )
    with Store(home) as store:
        _put_artifact_raw(store, 'sched-h9-rel', 'release:' + 'r' * 64, b'{corrupt release', 'application/vnd.factory.release+json')
        store.append_observation('sched-h9-rel', {
            'obs_id': 'unscoped:report',
            'kind': 'lab_report',
            'created': 15.0,
            'values': {
                'request_id': 'req-1',
                'package_id': 'pkg-1',
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [{'test_id': 't1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 75.0}],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })
    lab = _extract_lab_report(svc, home, 'sched-h9-rel', run_id)
    assert lab['valid'] is False
    assert lab['evidence_id'] is None
    assert lab['rows'] == []
    assert lab['binding']['matched'] is False
    assert lab['binding'].get('release_error')


def test_h9_earlier_rejection_then_newer_valid_report_chronology(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-h9-chron',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
        meta_extra={'contract_sha256': 'c' * 64},
    )
    with Store(home) as store:
        store.append_observation('sched-h9-chron', {
            'obs_id': 'old-rej:report',
            'kind': 'lab_report',
            'created': 10.0,
            'values': {
                'request_id': 'req-old',
                'package_id': 'pkg-old',
                'contract_sha256': 'c' * 64,
                'valid': False,
                'verdict': 'invalid',
                'problems': ['first attempt failed'],
            },
        })
        store.append_observation('sched-h9-chron', {
            'obs_id': 'new-ok:report',
            'kind': 'lab_report',
            'created': 20.0,
            'values': {
                'request_id': 'req-new',
                'package_id': 'pkg-new',
                'contract_sha256': 'c' * 64,
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [{'test_id': 't1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 64.0}],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })
    lab = _extract_lab_report(svc, home, 'sched-h9-chron', run_id)
    assert lab['valid'] is True
    assert lab['evidence_id'] == 'new-ok:report'
    assert lab['latest_attempt_status']['evidence_id'] == 'new-ok:report'
    assert lab['latest_attempt_status']['valid'] is True
    assert lab['latest_attempt_status']['differs_from_selected'] is False
    assert lab['latest_rejected']['evidence_id'] == 'old-rej:report'
    assert lab['latest_rejected_after_selected'] is False

    tsx = (REPO_ROOT / 'jiuwenswarm' / 'channels' / 'web' / 'frontend' / 'src' / 'features' / 'factoryRuns' / 'SoftwareFactoryPage.tsx').read_text(encoding='utf-8')
    assert "earlier report rejected" in tsx
    assert "labReport.valid ? 'later report rejected' : 'report rejected'" not in tsx


def test_h10_distinct_same_phase_tests_unit_stat_compat_and_reported_vs_derived(tmp_path: Path) -> None:
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-h10',
        contract=_base_contract('latency_ms', 'lower', 'ms'),
    )
    with Store(home) as store:
        store.append_observation('sched-h10', {
            'obs_id': 'h10:report',
            'kind': 'lab_report',
            'created': 10.0,
            'values': {
                'request_id': 'req-h10',
                'package_id': 'pkg-h10',
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [
                    {'test_id': 'ttft-cold', 'arm': 'stock', 'request': 'p512', 'metric': 'latency_ms', 'unit': 'ms', 'statistic': 'median', 'value': 100.0},
                    {'test_id': 'decode-cold', 'arm': 'cand', 'request': 'p512', 'metric': 'latency_ms', 'unit': 'ms', 'statistic': 'median', 'value': 50.0},
                    {'test_id': 'unit-test', 'arm': 'stock', 'request': 'p1024', 'metric': 'latency_ms', 'unit': 'ms', 'statistic': 'median', 'value': 1000.0},
                    {'test_id': 'unit-test', 'arm': 'cand', 'request': 'p1024', 'metric': 'latency_ms', 'unit': 's', 'statistic': 'median', 'value': 1.0},
                    {'test_id': 'stat-test', 'arm': 'stock', 'request': 'p2048', 'metric': 'latency_ms', 'unit': 'ms', 'statistic': 'median', 'value': 10.0},
                    {'test_id': 'stat-test', 'arm': 'cand', 'request': 'p2048', 'metric': 'latency_ms', 'unit': 'ms', 'statistic': 'mean', 'value': 8.0},
                    {'test_id': 'conflict-stat', 'arm': 'cand', 'request': 'p4096', 'metric': 'latency_ms', 'unit': 'ms', 'statistic': 'mean', 'samples': [1, 2, 9], 'value': 99.0},
                    {'test_id': 'stock-tier1', 'arm': 'stock', 'request': 'tier1', 'metric': 'latency_ms', 'unit': 'ms', 'statistic': 'single', 'value': 20.0},
                    {'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'latency_ms', 'unit': 'ms', 'statistic': 'single', 'value': 10.0},
                ],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })
    lab = _extract_lab_report(svc, home, 'sched-h10', run_id)
    by_test = {(r['test_id'], r['arm']): r for r in lab['rows']}
    # Same request/phase with different test_id MUST NOT cross-match.
    assert by_test[('decode-cold', 'cand')]['verdict'] == 'undetermined'
    assert by_test[('decode-cold', 'cand')]['speedup_x'] is None
    # Unit mismatch MUST NOT compare s vs ms.
    assert by_test[('unit-test', 'cand')]['verdict'] == 'undetermined'
    assert by_test[('unit-test', 'cand')]['speedup_x'] is None
    assert 'unit' in (by_test[('unit-test', 'cand')].get('comparison_issue') or '')
    # Statistic mismatch MUST NOT compare mean vs median.
    assert by_test[('stat-test', 'cand')]['verdict'] == 'undetermined'
    assert by_test[('stat-test', 'cand')]['speedup_x'] is None
    assert 'statistic' in (by_test[('stat-test', 'cand')].get('comparison_issue') or '')
    # Explicit value disagreeing with derived sample statistic MUST be flagged invalid.
    conflict = by_test[('conflict-stat', 'cand')]
    assert conflict['status'] == 'invalid'
    assert conflict['value'] is None
    assert conflict['statistic_mismatch'] is True
    assert conflict['reported_value'] == pytest.approx(99.0)
    assert conflict['derived_value'] == pytest.approx(4.0)
    assert any('disagrees' in reason for reason in conflict['invalid_reasons'])
    # Real Bluezone arm-prefixed pair (<arm>-<request>) still compares cleanly.
    assert by_test[('cand-tier1', 'cand')]['verdict'] == 'better'
    assert by_test[('cand-tier1', 'cand')]['speedup_x'] == pytest.approx(2.0)


@pytest.mark.parametrize('defect', ['package_id', 'request_id'])
def test_h9_link_package_and_request_constraints_enforced_without_meta_pin(tmp_path: Path, defect: str) -> None:
    ns = _load_dispatch_pure_module()
    wave_tid = ns['wave_task_id'](tmp_path / 'wave-link', 'att-link')
    sched_contract_sha = '5' * 64
    svc, home, run_id = _make_home(
        tmp_path,
        'sched-h9-link',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
        meta_extra={
            'contract_sha256': sched_contract_sha,
            'wave_task_links': [{
                'wave_task_id': wave_tid,
                'scheduler_task_id': 'sched-h9-link',
                'attempt_id': 'att-link',
                'package_id': 'pkg-expected',
                'request_id': 'req-expected',
                'scheduler_contract_sha256': sched_contract_sha,
            }],
        },
    )
    with Store(home) as store:
        store.create_task({'task_id': wave_tid, 'objective': 'linked'})
        store.append_observation(wave_tid, {
            'obs_id': 'obs-link:report',
            'kind': 'lab_report',
            'created': 15.0,
            'values': {
                'request_id': 'req-wrong' if defect == 'request_id' else 'req-expected',
                'package_id': 'pkg-wrong' if defect == 'package_id' else 'pkg-expected',
                'wave_task_id': wave_tid,
                'scheduler_task_id': 'sched-h9-link',
                'attempt_id': 'att-link',
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [{'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 50.0}],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })
    lab = _extract_lab_report(svc, home, 'sched-h9-link', run_id)
    assert lab['valid'] is False
    assert lab['evidence_id'] is None
    assert len(lab['unmatched_reports']) == 1
    assert any(defect in r for r in lab['unmatched_reports'][0]['mismatch_reasons'])


@pytest.mark.parametrize('bad_wave_id', ['../escape', 'nested/wave', 'wave\\escape', ''])
def test_b2_two_store_refuses_path_traversal_wave_id(tmp_path: Path, bad_wave_id: str) -> None:
    ns = _load_dispatch_pure_module()
    waves_root = tmp_path / 'waves'
    waves_root.mkdir()
    wave_tid = ns['wave_task_id'](tmp_path / 'wave-x', 'att-x')
    sched_root = tmp_path / 'sched-root'
    svc, home, run_id = _make_home(
        sched_root,
        'sched-trav',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
        meta_extra={'contract_sha256': 'a' * 64, 'attempt_id': 'att-x'},
    )
    svc.wave_lab_roots = (waves_root.resolve(),)
    with Store(home) as store:
        store.append_observation('sched-trav', {
            'obs_id': 'dispatch:trav',
            'kind': 'lab_dispatch',
            'created': 1.0,
            'values': {
                'task_id': wave_tid,
                'wave_task_id': wave_tid,
                'wave_id': bad_wave_id,
                'scheduler_task_id': 'sched-trav',
                'attempt_id': 'att-x',
                'evidence_id': 'req-x:report',
                'request_id': 'req-x',
                'package_id': 'pkg-x',
                'wave_contract_sha256': 'b' * 64,
                'scheduler_contract_sha256': 'a' * 64,
                'manager_report_sha256': 'c' * 64,
                'report_sha256': 'd' * 64,
            },
        })
    lab = _extract_lab_report(svc, home, 'sched-trav', run_id)
    assert lab is not None
    assert lab['valid'] is False
    assert lab['evidence_id'] is None
    assert lab['rows'] == []


def test_b2_two_store_refuses_wave_contract_used_as_scheduler_contract(tmp_path: Path) -> None:
    ns = _load_dispatch_pure_module()
    waves_root = tmp_path / 'waves'
    wave_dir = waves_root / 'wave-conflate'
    wave_tid = ns['wave_task_id'](wave_dir, 'att-c')
    sched_contract_sha = '1' * 64
    wave_contract_sha = '2' * 64
    links = ns['scheduler_task_links']({
        'attempt_id': 'att-c',
        'pipeline': [{'batch_id': 'b-c', 'task_id': 'sched-c', 'run_id': 'run-c', 'contract_sha256': wave_contract_sha}],
    }, wave_tid)
    digests = _seed_two_store_wave(
        wave_dir / 'wave-lab',
        wave_tid=wave_tid,
        sched_tid='sched-c',
        request_id='req-c',
        package_id='pkg-c',
        attempt_id='att-c',
        wave_contract_sha=wave_contract_sha,
        sched_contract_sha=wave_contract_sha,
        results=[{'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 77.0}],
        links=links,
    )
    svc, home, run_id = _make_home(
        tmp_path / 'sched-root',
        'sched-c',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
        meta_extra={'contract_sha256': sched_contract_sha, 'attempt_id': 'att-c'},
    )
    svc.wave_lab_roots = (waves_root.resolve(),)
    with Store(home) as store:
        store.append_observation('sched-c', {
            'obs_id': 'dispatch:c',
            'kind': 'lab_dispatch',
            'created': 1.0,
            'values': {
                'task_id': wave_tid,
                'wave_task_id': wave_tid,
                'wave_id': 'wave-conflate',
                'scheduler_task_id': 'sched-c',
                'scheduler_task_links': links,
                'attempt_id': 'att-c',
                'package_id': 'pkg-c',
                'request_id': 'req-c',
                'evidence_id': digests['evidence_id'],
                'wave_contract_sha256': wave_contract_sha,
                'manager_report_sha256': digests['manager_report_sha256'],
                'report_sha256': digests['report_sha256'],
            },
        })
    lab = _extract_lab_report(svc, home, 'sched-c', run_id)
    assert lab is not None
    assert lab['valid'] is False
    assert lab['evidence_id'] is None
    assert lab['rows'] == []


def test_p1_managed_wave_stamps_planner_contract_sha_distinct_from_intent_digest(tmp_path: Path) -> None:
    """P1 #1: gui_wave_executor must stamp scheduler_contract_sha256 from Planner/task.constraints, not source_contract_digest."""
    from jiuwenswarm.factory import gui_wave_executor

    ns = _load_dispatch_pure_module()
    waves_root = tmp_path / 'waves'
    wave_dir = waves_root / 'wave-p1'
    wave_dir.mkdir(parents=True, exist_ok=True)
    wave_tid = ns['wave_task_id'](wave_dir, 'att-p1')
    raw_contract = b'schema: intent.contract/1\nintent: p1-test\n'
    intent_sha = hashlib.sha256(raw_contract).hexdigest()  # e.g. 5158a3cc...
    planner_sha = 'a' * 64  # distinct Planner release-contract SHA stored in task.constraints.contract_sha256
    wave_lab_contract_sha = 'b' * 64  # distinct wave-lab contract.json SHA
    assert len({intent_sha, planner_sha, wave_lab_contract_sha}) == 3

    sched_root = tmp_path / 'sched-root'
    svc, sched_home, run_id = _make_home(
        sched_root,
        'sched-p1',
        contract=_base_contract('decode_tok_s', 'higher', 'tok/s'),
        meta_extra={'contract_sha256': planner_sha, 'attempt_id': 'att-p1'},
        task_constraints={'contract_sha256': planner_sha},
    )
    svc.wave_lab_roots = (waves_root.resolve(),)
    task = {'task_id': 'sched-p1', 'constraints': {'contract_sha256': planner_sha}}
    handoff = {'task_id': 'sched-p1', 'run_id': run_id, 'source_contract_digest': intent_sha}
    batch: dict[str, Any] = {'batch_id': 'wave-p1-batch1', 'intent_id': 'intent-p1', 'plan_id': 'plan-p1'}

    # Exercise the real gui_wave_executor batch-digest binding helper (must NOT stamp intent_sha as scheduler_contract_sha256).
    gui_wave_executor._bind_batch_contract_digests(batch, handoff, task, raw_contract, release=False, measured=False)
    assert batch['wave_contract_sha256'] == intent_sha
    assert batch['source_contract_digest'] == intent_sha
    assert batch['scheduler_contract_sha256'] == planner_sha
    assert batch['contract_sha256'] == planner_sha

    # Ensure measured=True preserves batch['contract_sha256'] == raw Intent SHA and still rejects mismatch.
    measured_batch: dict[str, Any] = {'batch_id': 'm1', 'contract_sha256': intent_sha}
    gui_wave_executor._bind_batch_contract_digests(measured_batch, handoff, task, raw_contract, release=False, measured=True)
    assert measured_batch['contract_sha256'] == intent_sha
    assert measured_batch['scheduler_contract_sha256'] == planner_sha
    with pytest.raises(ValueError, match='different Intent contract'):
        gui_wave_executor._bind_batch_contract_digests(
            {'batch_id': 'm2', 'contract_sha256': '0' * 64},
            handoff,
            task,
            raw_contract,
            release=False,
            measured=True,
        )

    # Seed wave-lab using bluezone_wave_dispatch.scheduler_task_links(batch) -> real two-store readback.
    links = ns['scheduler_task_links']({'campaign_id': 'wave-p1', 'attempt_id': 'att-p1', 'pipeline': [batch]}, wave_tid)
    assert links[0]['scheduler_contract_sha256'] == planner_sha
    assert links[0]['contract_sha256'] == planner_sha
    digests = _seed_two_store_wave(
        wave_dir / 'wave-lab',
        wave_tid=wave_tid,
        sched_tid='sched-p1',
        request_id='req-p1',
        package_id='pkg-p1',
        attempt_id='att-p1',
        wave_contract_sha=wave_lab_contract_sha,
        sched_contract_sha=planner_sha,
        results=[
            {'test_id': 'stock-tier1', 'arm': 'stock', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 297.29},
            {'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 300.0},
        ],
        links=links,
    )
    dispatch = {
        'wave_task_id': wave_tid,
        'wave_id': 'wave-p1',
        'package_id': 'pkg-p1',
        'request_id': 'req-p1',
        'evidence_id': digests['evidence_id'],
        'attempt_id': 'att-p1',
        'wave_contract_sha256': wave_lab_contract_sha,
        'scheduler_contract_sha256': planner_sha,
        'manager_report_sha256': digests['manager_report_sha256'],
        'report_sha256': digests['report_sha256'],
        'outcome': 'completed',
        'job_id': 'job-p1',
        'scheduler_task_links': [dict(links[0], wave_contract_sha256=wave_lab_contract_sha)],
    }
    gui_wave_executor._persist_scheduler_dispatch_receipts(
        [(sched_home, 'sched-p1', dict(batch))],
        wave_dir,
        dispatch,
        attempt_id='att-p1',
    )
    with Store(sched_home) as sstore:
        receipt_vals = sstore.read('sched-p1', f'lab-dispatch-{wave_tid}-req-p1')['values']
    assert receipt_vals['wave_contract_sha256'] == wave_lab_contract_sha
    assert receipt_vals['scheduler_contract_sha256'] == planner_sha

    lab = _extract_lab_report(svc, sched_home, 'sched-p1', run_id)
    assert lab is not None
    assert lab['valid'] is True
    assert lab['binding']['matched'] is True
    assert lab['source_store'] == 'wave-lab'
    assert lab['evidence_id'] == 'req-p1:report'
    by_arm = {r['arm']: r for r in lab['rows']}
    assert by_arm['cand']['value'] == pytest.approx(300.0)


def _seed_decision_store(tmp_path: Path, values_override: dict[str, Any]) -> tuple[Store, dict[str, Any], dict[str, Any]]:
    from jiuwenswarm.factory import node_check

    home = tmp_path / 'run-rec-home'
    store = Store(home)
    store.create_task({'task_id': 't-rr', 'objective': 'P2 run_record check'})
    binding_digest = 'b' * 64
    release_sha = 'c' * 64
    bindings = {binding_digest: {'node_id': 'integrate', 'releases': {'factory.source_workbench': {'release': release_sha}}}}
    values = {
        'format': node_check.FORMAT,
        'node_id': 'integrate',
        'output': 'cc:factory.source_workbench',
        'state': 'finished',
        'passed': True,
        'outcome': 'pass',
        'binding': binding_digest,
        'candidates': {'change': 'd' * 64},
        'measurements': [],
        'findings': [],
        'release': release_sha,
        'decided_by': 'host',
        'deterministic': True,
        'reviewer': 'host:deterministic',
        'session_id': 'det-sess-1',
        'agent_reply': None,
        'tool_rows': [],
    }
    values.update(values_override)
    obs = {
        'obs_id': 'node-check:integrate:cc:factory.source_workbench:6:ae09267a',
        'kind': node_check.KIND,
        'created': 10.0,
        'values': values,
        'source_artifacts': [],
        'host_run': {},
    }
    store.append_observation('t-rr', {
        'obs_id': obs['obs_id'],
        'kind': obs['kind'],
        'created': obs['created'],
        'values': obs['values'],
        'source_artifacts': [],
    })
    return store, obs, bindings


def test_p2_run_record_allows_host_deterministic_capsule_check_without_kit(tmp_path: Path) -> None:
    from jiuwenswarm.factory import run_record

    store, obs, bindings = _seed_decision_store(tmp_path, {})
    try:
        rec = run_record._decision(store, 't-rr', obs, bindings)
        assert rec['passed'] is True
        assert rec['verdict'] == 'pass'
        assert rec['session'] == 'det-sess-1'
        assert rec['checker_kit_digest'] is None
        assert rec['cc'] == 'factory.source_workbench'
    finally:
        store.close()


@pytest.mark.parametrize(
    'override',
    [
        {'decided_by': 'reviewer', 'deterministic': False, 'reviewer': 'model-x', 'session_id': 's1'},
        {'decided_by': 'reviewer', 'deterministic': False, 'reviewer': 'model-x', 'kit_version': {'k': 'v'}, 'session_id': None},
        {'decided_by': 'host', 'deterministic': True, 'reviewer': 'model-x', 'session_id': 's2'},
        {'decided_by': 'host', 'deterministic': True, 'reviewer': 'host:deterministic', 'session_id': None},
    ],
)
def test_p2_run_record_rejects_agent_or_sessionless_capsule_check(tmp_path: Path, override: dict[str, Any]) -> None:
    from jiuwenswarm.factory import run_record

    store, obs, bindings = _seed_decision_store(tmp_path, override)
    try:
        with pytest.raises(ValueError, match='no checker kit or session'):
            run_record._decision(store, 't-rr', obs, bindings)
    finally:
        store.close()


def test_p2_run_record_verified_direct_combine_cdr_helper(tmp_path: Path) -> None:
    from jiuwenswarm.factory import run_record, scheduler

    with Store(tmp_path / 'cdr-rr') as store:
        store.create_task({'task_id': 't-cdr', 'objective': 'direct cdr check'})
        good = scheduler.host_record(
            store,
            't-cdr',
            'direct_combine_cdr',
            {
                'mode': 'direct_combine_cdr',
                'node_id': 'combine_cdr',
                'selected_count': 2,
                'checks': [
                    {'name': 'budget_bound', 'status': 'pass'},
                    {'name': 'non_empty', 'status': 'pass'},
                    {'name': 'unique_choices', 'status': 'pass'},
                ],
                'report_path': '/secret/host/path/report.json',
            },
            by='controller',
            module='jiuwenswarm.factory.scheduler_direct',
            limitations='Host-direct CDR selection.',
        )
        assert run_record._is_verified_direct_combine_cdr(store, 't-cdr', 'combine_cdr', good['obs_id']) is True
        assert run_record._is_verified_direct_combine_cdr(store, 't-cdr', 'wrong_node', good['obs_id']) is False
        assert run_record._is_verified_direct_combine_cdr(store, 't-cdr', 'combine_cdr', 'nonexistent') is False
        bad_mod = scheduler.host_record(
            store, 't-cdr', 'direct_combine_cdr',
            {'node_id': 'combine_cdr', 'checks': [{'name': 'non_empty', 'status': 'pass'}]},
            by='controller', module='jiuwenswarm.factory.other', limitations='wrong mod',
        )
        assert run_record._is_verified_direct_combine_cdr(store, 't-cdr', 'combine_cdr', bad_mod['obs_id']) is False
        bad_chk = scheduler.host_record(
            store, 't-cdr', 'direct_combine_cdr',
            {'node_id': 'combine_cdr', 'checks': [{'name': 'non_empty', 'status': 'fail'}]},
            by='controller', module='jiuwenswarm.factory.scheduler_direct', limitations='failed check',
        )
        assert run_record._is_verified_direct_combine_cdr(store, 't-cdr', 'combine_cdr', bad_chk['obs_id']) is False
        empty_chk = scheduler.host_record(
            store, 't-cdr', 'direct_combine_cdr',
            {'node_id': 'combine_cdr', 'checks': []},
            by='controller', module='jiuwenswarm.factory.scheduler_direct', limitations='empty checks',
        )
        assert run_record._is_verified_direct_combine_cdr(store, 't-cdr', 'combine_cdr', empty_chk['obs_id']) is False
        other_kind = scheduler.host_record(
            store, 't-cdr', 'other_kind',
            {'node_id': 'combine_cdr', 'checks': [{'name': 'non_empty', 'status': 'pass'}]},
            by='controller', module='jiuwenswarm.factory.scheduler_direct', limitations='wrong kind',
        )
        assert run_record._is_verified_direct_combine_cdr(store, 't-cdr', 'combine_cdr', other_kind['obs_id']) is False
