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

from jiuwenswarm.factory import release as release_mod, scheduler_handoff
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


def _put_release(store: Store, task_id: str, digest_seed: str) -> str:
    doc = {
        'schema': release_mod.SCHEMA,
        'contract': {'id': task_id, 'sha256': hashlib.sha256(digest_seed.encode()).hexdigest()},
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
    sha = hashlib.sha256(raw).hexdigest()
    # Write directly into Store's blob path + SQLite table so Windows tests avoid POSIX os.O_DIRECTORY.
    rel_loc = Path('artifacts') / sha[:2] / sha
    blob_path = store.home / rel_loc
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(raw)
    store._db.execute(
        'INSERT INTO artifacts (artifact_id, task_id, sha256, size, media_type, producer_attempt, location, complete, created) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (f'release:{rel_digest}', task_id, sha, len(raw), 'application/vnd.factory.release+json', None, rel_loc.as_posix(), 1, time.time()),
    )
    return rel_digest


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
        rel_digest = _put_release(store, 'sched-nc4', 'rel-nc4')
        store.append_observation('sched-nc4', {
            'obs_id': 'obs-valid-01:report',
            'kind': 'lab_report',
            'created': 20.0,
            'values': {
                'request_id': 'req-1',
                'package_id': 'pkg-1',
                'lab_task_id': 'sched-nc4',
                'release_digest': rel_digest,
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
        old_rel = _put_release(store, 'sched-nc5', 'rel-old')
        new_rel = _put_release(store, 'sched-nc5', 'rel-new')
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
    ns = _load_dispatch_pure_module()
    wave_tid = ns['wave_task_id'](tmp_path / 'wave-dir', 'att-77')
    foreign_tid = ns['wave_task_id'](tmp_path / 'foreign-dir', 'att-99')
    handoff = {
        'attempt_id': 'att-77',
        'pipeline': [
            {
                'batch_id': 'wave-dir-batch1',
                'task_id': 'sched-nc6',
                'run_id': 'run-abc',
                'plan_id': 'plan-t5',
                'intent_id': 'intent-t5',
                'contract_sha256': 'c' * 64,
            },
        ],
    }
    links = ns['scheduler_task_links'](handoff, wave_tid)
    assert len(links) == 1
    assert links[0]['wave_task_id'] == wave_tid
    assert links[0]['scheduler_task_id'] == 'sched-nc6'
    assert links[0]['attempt_id'] == 'att-77'
    assert str(tmp_path) not in json.dumps(links)

    svc, home, run_id = _make_home(
        tmp_path,
        'sched-nc6',
        contract=_base_contract(primary='decode_tok_s', better='higher', unit='tok/s'),
        meta_extra={'wave_task_links': links, 'attempt_id': 'att-77'},
    )
    with Store(home) as store:
        store.create_task({'task_id': wave_tid, 'objective': 'linked wave task'})
        store.create_task({'task_id': foreign_tid, 'objective': 'unlinked foreign task'})
        store.append_observation(wave_tid, {
            'obs_id': 'wave-obs:report',
            'kind': 'lab_report',
            'created': 50.0,
            'values': {
                'request_id': 'req-wave',
                'package_id': 'pkg-wave',
                'lab_task_id': wave_tid,
                'wave_task_id': wave_tid,
                'scheduler_task_id': 'sched-nc6',
                'scheduler_task_links': links,
                'attempt_id': 'att-77',
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [
                    {'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 120.0},
                ],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })
        # Newer foreign observation self-claiming scheduler_task_id='sched-nc6' without linkage from sched-nc6 MUST be ignored.
        store.append_observation(foreign_tid, {
            'obs_id': 'foreign-obs:report',
            'kind': 'lab_report',
            'created': 99.0,
            'values': {
                'request_id': 'req-foreign',
                'package_id': 'pkg-foreign',
                'lab_task_id': foreign_tid,
                'wave_task_id': foreign_tid,
                'scheduler_task_id': 'sched-nc6',
                'attempt_id': 'att-77',
                'valid': True,
                'verdict': 'pass',
                'outcome': 'completed',
                'results': [
                    {'test_id': 'cand-tier1', 'arm': 'cand', 'request': 'tier1', 'metric': 'decode_tok_s', 'unit': 'tok/s', 'value': 9999.0},
                ],
                'checks': [],
                'not_run': [],
                'problems': [],
            },
        })

    lab = _extract_lab_report(svc, home, 'sched-nc6', run_id)
    assert lab['evidence_id'] == 'wave-obs:report'
    assert lab['evidence_task_id'] == wave_tid
    assert lab['wave_task_id'] == wave_tid
    assert lab['scheduler_task_id'] == 'sched-nc6'
    assert wave_tid in lab['linked_wave_task_ids']
    assert foreign_tid not in lab['linked_wave_task_ids']
    assert lab['rows'][0]['value'] == pytest.approx(120.0)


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
