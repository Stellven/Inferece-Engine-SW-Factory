"""V-Model L1/L2 tests for Track 2 Scheduler & Actor Reliability Fixes (#365, #363, #354)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from jiuwenswarm.factory import actor_source_tools, node_check, run_pause
from jiuwenswarm.factory.controller import Controller
from test_node_kit_fixtures import source_rule_replies
from test_source_checker_evidence import PATH as SOURCE_PATH, native_source_review  # noqa: F401 - pytest fixture


# ---------------------------------------------------------------------------
# #363 — Distinguish requested pause from settled checkpoint
# ---------------------------------------------------------------------------


def test_run_pause_requested_settled_resumed_lifecycle(store):
    store.create_task(dict(task_id='p363', objective='test pause lifecycle', constraints={}))

    assert run_pause.current(store, 'p363') is None
    assert run_pause.status(store, 'p363') == {'state': 'none', 'pause': None, 'settled': None}

    req = run_pause.pause(store, 'p363', 'operator inspecting checkpoint', by='operator')
    assert req['action'] == 'pause'
    assert req['state'] == 'requested'

    st_req = run_pause.status(store, 'p363')
    assert st_req['state'] == 'requested'
    assert st_req['pause']['obs_id'] == req['obs_id']
    assert st_req['pause']['settled'] is False
    assert st_req['settled'] is None

    cur_req = run_pause.current(store, 'p363')
    assert cur_req is not None and cur_req['obs_id'] == req['obs_id'] and cur_req['settled'] is False

    checkpoint = {'outcome': 'paused', 'turns': 3, 'pending_attempts': ['att-1']}
    settled = run_pause.settle(store, 'p363', pause_id=req['obs_id'], checkpoint=checkpoint)
    assert settled['action'] == 'pause_settled'
    assert settled['state'] == 'settled'
    assert settled['pause'] == req['obs_id']
    assert settled['checkpoint'] == checkpoint

    # Idempotent settle returns already=True without creating a duplicate observation.
    settled_again = run_pause.settle(store, 'p363', pause_id=req['obs_id'], checkpoint=checkpoint)
    assert settled_again['already'] is True
    assert settled_again['obs_id'] == settled['obs_id']

    # records() preserves backwards compatibility (excludes pause_settled unless include_settled=True).
    assert len(run_pause.records(store, 'p363')) == 1
    assert len(run_pause.records(store, 'p363', include_settled=True)) == 2

    st_set = run_pause.status(store, 'p363')
    assert st_set['state'] == 'settled'
    assert st_set['pause']['obs_id'] == req['obs_id']
    assert st_set['pause']['settled'] is True
    assert st_set['pause']['checkpoint'] == checkpoint
    assert st_set['settled']['obs_id'] == settled['obs_id']

    cur_set = run_pause.current(store, 'p363')
    assert cur_set is not None
    assert cur_set['obs_id'] == req['obs_id']
    assert cur_set['settled'] is True
    assert cur_set['settled_at'] == settled['at']
    assert cur_set['checkpoint'] == checkpoint

    # current_in() on a store dump matches current().
    snap = run_pause.current_in(store.dump('p363'))
    assert snap is not None
    assert snap['obs_id'] == req['obs_id']
    assert snap['settled'] is True
    assert snap['state'] == 'settled'
    assert snap['checkpoint'] == checkpoint

    # resume() clears the settled pause cleanly.
    resumed = run_pause.resume(store, 'p363', 'ready to continue')
    assert resumed['action'] == 'resume'
    assert resumed['pause'] == req['obs_id']
    assert run_pause.current(store, 'p363') is None
    assert run_pause.current_in(store.dump('p363')) is None
    assert run_pause.status(store, 'p363') == {'state': 'none', 'pause': None, 'settled': None}


def test_controller_settles_pause_when_parking(tmp_path, store):
    store.create_task(dict(task_id='ctrl363', objective='controller settles pause', constraints={}))
    ctrl = Controller(store=store, facade=object())
    paused = ctrl.pause('ctrl363', 'pause before actor turn')
    assert run_pause.status(store, 'ctrl363')['state'] == 'requested'

    result = asyncio.run(ctrl.run('ctrl363'))
    assert result['outcome'] == 'paused'
    assert result['paused']['obs_id'] == paused['obs_id']
    assert result['paused']['settled'] is True
    assert result['paused']['state'] == 'settled'
    assert result['paused']['checkpoint']['outcome'] == 'paused'

    st = run_pause.status(store, 'ctrl363')
    assert st['state'] == 'settled'
    assert st['settled']['pause'] == paused['obs_id']


def test_run_record_and_readonly_status_valid_after_settled_pause(tmp_path, store, contract_capsules):
    from jsonschema import Draft202012Validator
    from jiuwenswarm.factory import cli
    from jiuwenswarm.factory.contract_v2 import schema
    from jiuwenswarm.factory.run_record import run_record
    from jiuwenswarm.factory.taskgraph import seed_plan
    from test_node_contracts import tiny_nodes, write_contract

    contract_path = Path(write_contract(tmp_path, tiny_nodes()))
    raw = contract_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    task = store.create_task(dict(
        task_id='rr363',
        objective='validate run_record after settled pause',
        contract_id=str(contract_path),
        constraints={'contract_sha256': sha},
    ))
    seed_plan(store, task)
    store.put_artifact('rr363', 'operator-contract', raw, 'application/json', None)

    ctrl = Controller(store=store, facade=object())
    ctrl.pause('rr363', 'operator pause before turn')
    result = asyncio.run(ctrl.run('rr363'))
    assert result['outcome'] == 'paused'
    assert run_pause.status(store, 'rr363')['state'] == 'settled'

    record = run_record(store, 'rr363')
    Draft202012Validator(schema('run-record-2.schema.json')).validate(record)
    assert len(record['pause_history']) == 1
    assert record['pause_history'][0]['action'] == 'pause'

    dump = store.dump('rr363')
    dump['_meta'] = {'controller_state': ctrl._load('rr363')}
    ro = cli.readonly_status(dump)
    assert ro['pause_records'] == result['pause_records'] == 1


# ---------------------------------------------------------------------------
# #354 — Carry scoped source discovery across bounded Actor turns
# ---------------------------------------------------------------------------


def test_discovery_ledger_persists_outside_git_and_respects_head_and_bounds(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init'], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=repo, check=True)
    subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=repo, check=True)
    (repo / 'engine.cpp').write_text('int kv_cache_init() { return 0; }\n', encoding='utf-8')
    subprocess.run(['git', 'add', 'engine.cpp'], cwd=repo, check=True)
    subprocess.run(['git', 'commit', '-m', 'init'], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()

    ledger = tmp_path / 'receipts' / 'source-discovery' / 'scope.json'
    sha = hashlib.sha256(b'engine.cpp').hexdigest()

    actor_source_tools.record_discovery(
        ledger, head_commit=head, path='engine.cpp', literal='kv_cache_init', lines=[1], sha256=sha
    )
    # Deduplicates same (path, literal) with updated line list.
    actor_source_tools.record_discovery(
        ledger, head_commit=head, path='engine.cpp', literal='kv_cache_init', lines=[1, 14], sha256=sha
    )

    # Git working tree must remain completely clean.
    git_status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True)
    assert git_status.strip() == ''

    # Matching commit returns concise carryover.
    carryover = actor_source_tools.format_discovery_carryover(ledger, head_commit=head, max_chars=1500)
    assert carryover.startswith(f'[PriorSourceDiscovery head={head[:12]}]')
    assert 'engine.cpp' in carryover
    assert 'kv_cache_init' in carryover
    assert 'lines=1,14' in carryover
    assert len(carryover) <= 1500

    # Stale commit returns empty string.
    assert actor_source_tools.format_discovery_carryover(ledger, head_commit='0' * 40) == ''
    # Missing ledger returns empty string.
    assert actor_source_tools.format_discovery_carryover(tmp_path / 'missing.json', head_commit=head) == ''

    # Bound entries to MAX_DISCOVERY_ENTRIES and enforce max_chars.
    for i in range(60):
        actor_source_tools.record_discovery(
            ledger, head_commit=head, path=f'src/mod_{i}.cpp', literal=f'sym_{i}', lines=[i + 1], sha256=sha
        )
    stored = json.loads(ledger.read_text(encoding='utf-8'))
    assert len(stored['entries']) == actor_source_tools.MAX_DISCOVERY_ENTRIES

    tight = actor_source_tools.format_discovery_carryover(ledger, head_commit=head, max_chars=260)
    assert tight.startswith(f'[PriorSourceDiscovery head={head[:12]}]')
    assert len(tight) <= 260


def test_discovery_ledger_resets_on_head_change_and_handles_corrupt_json(tmp_path):
    ledger = tmp_path / 'source-discovery' / 'scope.json'
    head1 = '1' * 40
    head2 = '2' * 40
    sha = 'a' * 64

    actor_source_tools.record_discovery(ledger, head_commit=head1, path='a.cpp', literal='old_sym', lines=[10], sha256=sha)
    assert 'old_sym' in actor_source_tools.format_discovery_carryover(ledger, head_commit=head1)

    # New head_commit resets stale entries.
    actor_source_tools.record_discovery(ledger, head_commit=head2, path='b.cpp', literal='new_sym', lines=[20], sha256=sha)
    assert actor_source_tools.format_discovery_carryover(ledger, head_commit=head1) == ''
    carry2 = actor_source_tools.format_discovery_carryover(ledger, head_commit=head2)
    assert 'new_sym' in carry2 and 'old_sym' not in carry2

    # Corrupt JSON shapes never raise TypeError/ValueError.
    for payload in (
        json.dumps({'head_commit': head2, 'entries': None}),
        json.dumps({'head_commit': head2, 'entries': 'not-a-list'}),
        json.dumps({'head_commit': head2, 'entries': [{'path': 'b.cpp', 'literal': 'x', 'lines': 123}]}),
        json.dumps({'head_commit': head2, 'entries': [{'path': 42, 'literal': 'x', 'lines': [1]}]}),
        '{corrupt json',
    ):
        ledger.write_text(payload, encoding='utf-8')
        assert actor_source_tools.format_discovery_carryover(ledger, head_commit=head2) == ''


def test_cc_source_find_records_matches_to_discovery_ledger(tmp_path, monkeypatch):
    src_text = 'line1\nvoid target_kernel() {}\nvoid helper_fn() {}\n'
    src_sha = hashlib.sha256(src_text.encode('utf-8')).hexdigest()
    head = 'a' * 40
    ledger = tmp_path / 'tool-receipts' / 'source-discovery' / 'actor.json'

    class FakeServer:
        def __init__(self):
            self.tools = {}

        def tool(self):
            def decorator(fn):
                self.tools[fn.__name__] = fn
                return fn
            return decorator

    class FakeHost:
        def describe(self, release):
            return {'capabilities': {'read': {}, 'inspect': {}}}

        def call(self, release, capability, inputs):
            if capability == 'read':
                offset = inputs['offset']
                limit = inputs['limit']
                raw = src_text.encode('utf-8')
                chunk = raw[offset:offset + limit]
                nxt = offset + len(chunk) if offset + len(chunk) < len(raw) else None
                return {
                    'state': 'succeeded',
                    'completeness': 'complete',
                    'call': 'call-1',
                    'outputs': {
                        'result': {
                            'path': inputs['path'],
                            'sha256': src_sha,
                            'bytes': len(raw),
                            'text': chunk.decode('utf-8'),
                            'next_offset': nxt,
                        }
                    },
                }
            if capability == 'inspect':
                return {
                    'state': 'succeeded',
                    'completeness': 'complete',
                    'call': 'call-inspect',
                    'outputs': {'result': {'head': head, 'root': str(tmp_path), 'tree': 'b' * 40, 'status': []}},
                }
            raise AssertionError(f'unexpected capability {capability}')

    class FakeCatalog:
        dispatch_digest = 'd' * 64
        host = FakeHost()

        def release_for(self, cc):
            if cc == 'factory.source_workbench':
                return 'rel-sw'
            raise actor_source_tools.CCError('NOT_FOUND', 'missing')

    server = FakeServer()
    actor_source_tools.register(server, FakeCatalog())
    monkeypatch.setenv(actor_source_tools.DISCOVERY_LEDGER_ENV, str(ledger))
    monkeypatch.setenv(actor_source_tools.DISCOVERY_HEAD_ENV, head)

    res = server.tools['cc_source_find'](path='kernels/attn.cpp', literal='target_kernel', also_find=['helper_fn'])
    assert res['matches'][0]['line'] == 2
    assert res['also_found']['helper_fn']['matches'][0]['line'] == 3

    carryover = actor_source_tools.format_discovery_carryover(ledger, head_commit=head)
    assert 'kernels/attn.cpp' in carryover
    assert 'target_kernel' in carryover
    assert 'helper_fn' in carryover


# ---------------------------------------------------------------------------
# #365 — Preserve actionable Source Workbench findings on inconclusive/failed source_review
# ---------------------------------------------------------------------------


def _run_source_review_case(native_source_review, store, monkeypatch, reply_payload, *, label='Verify source claims'):
    from jiuwenswarm.factory.api import dispatch

    call, candidate, submit, _, _ = native_source_review

    class CustomReviewer:
        identity = 'fixture:source-365'
        calls = 0

        def __call__(self, prompt, *, role, workspace):
            self.calls += 1
            packet = json.loads(prompt.splitlines()[-1])
            rows = source_rule_replies(packet)
            if reply_payload.get('first_rule_override'):
                rows[0].update(reply_payload['first_rule_override'])
            return json.dumps({
                'verdict': reply_payload['verdict'],
                'rules': rows,
                'findings': reply_payload.get('findings', []),
            })

    monkeypatch.setattr(node_check, 'default_reviewer', lambda: CustomReviewer())
    ref, read = call('read', path=SOURCE_PATH)
    res = submit(candidate(ref, read), label=label)
    obs = dispatch(store.scoped('task'), 'task', 'evidence.read', {'inputs': {'id': res['obs_id']}})
    return res, obs['values']


def test_source_review_preserves_actionable_findings_on_inconclusive(native_source_review, store, monkeypatch):
    res, vals = _run_source_review_case(
        native_source_review,
        store,
        monkeypatch,
        {
            'verdict': 'cant_tell',
            'first_rule_override': {
                'status': 'cant_tell',
                'evidence': 'RAW_SECRET_EVIDENCE_DO_NOT_LEAK',
            },
            'findings': [
                {
                    'severity': 'blocker',
                    'what': 'RAW_REVIEWER_FREE_TEXT_DO_NOT_LEAK',
                    'evidence': 'RAW_SECRET_EVIDENCE_DO_NOT_LEAK',
                }
            ],
        },
        label='Inconclusive review claim',
    )
    assert res['outcome'] == 'error'
    assert res['error_kind'] == 'missing_input'
    assert res['reviewer_diagnostic'] == 'source_reviewer_inconclusive'
    audit_id = vals['source_checker_audit']['artifact_id']

    # Declared rule name + status preserved in agent_reply and structured findings; raw reviewer text NEVER leaked.
    rule0 = vals['agent_reply']['rules'][0]
    assert rule0['status'] == 'cant_tell'
    assert rule0['rule']

    rule_findings = [f for f in vals['findings'] if f.get('rule') == rule0['rule']]
    assert len(rule_findings) == 1
    assert rule_findings[0] == {
        'severity': 'warning',
        'what': f"Source review rule cant_tell: {rule0['rule']}",
        'rule': rule0['rule'],
        'status': 'cant_tell',
        'evidence': audit_id,
    }
    # Fallback blocker is still present since cant_tell emits a warning, not a blocker.
    assert any(
        f['severity'] == 'blocker'
        and 'Supply additional source evidence' in f['what']
        and f['evidence'] == audit_id
        for f in vals['findings']
    )
    serialized = json.dumps(vals)
    assert 'RAW_SECRET_EVIDENCE_DO_NOT_LEAK' not in serialized
    assert 'RAW_REVIEWER_FREE_TEXT_DO_NOT_LEAK' not in serialized


def test_source_review_preserves_findings_on_fail_and_keeps_fallback_when_empty(native_source_review, store, monkeypatch):
    # Case A: fail on a declared rule -> emits structured blocker finding for that rule without leaking raw text.
    res_rule_fail, vals_rule_fail = _run_source_review_case(
        native_source_review,
        store,
        monkeypatch,
        {
            'verdict': 'fail',
            'first_rule_override': {
                'status': 'fail',
                'evidence': 'RAW_FAIL_EVIDENCE_DO_NOT_LEAK',
            },
            'findings': [
                {
                    'severity': 'blocker',
                    'what': 'RAW_FAIL_WHAT_DO_NOT_LEAK',
                    'evidence': 'RAW_FAIL_EVIDENCE_DO_NOT_LEAK',
                }
            ],
        },
        label='Failed review on declared rule',
    )
    assert res_rule_fail['outcome'] == 'fail'
    audit_id = vals_rule_fail['source_checker_audit']['artifact_id']
    rule0 = vals_rule_fail['agent_reply']['rules'][0]
    assert rule0['status'] == 'fail' and rule0['rule']
    assert vals_rule_fail['findings'] == [
        {
            'severity': 'blocker',
            'what': f"Source review rule fail: {rule0['rule']}",
            'rule': rule0['rule'],
            'status': 'fail',
            'evidence': audit_id,
        }
    ]
    serialized = json.dumps(vals_rule_fail)
    assert 'RAW_FAIL_EVIDENCE_DO_NOT_LEAK' not in serialized
    assert 'RAW_FAIL_WHAT_DO_NOT_LEAK' not in serialized

    # Case B: verdict='fail' with all rules passing and only raw reviewer findings ->
    # fallback blocker finding is appended without leaking raw text.
    res_fallback, vals_fallback = _run_source_review_case(
        native_source_review,
        store,
        monkeypatch,
        {
            'verdict': 'fail',
            'findings': [
                {
                    'severity': 'blocker',
                    'what': 'RAW_FALLBACK_WHAT_DO_NOT_LEAK',
                    'evidence': 'RAW_FALLBACK_EVIDENCE_DO_NOT_LEAK',
                }
            ],
        },
        label='Failed review without failed rule',
    )
    assert res_fallback['outcome'] == 'fail'
    assert any(
        f['severity'] == 'blocker'
        and 'Recheck the submitted source claims' in f['what']
        and f['evidence'] == vals_fallback['source_checker_audit']['artifact_id']
        for f in vals_fallback['findings']
    )
    fallback_serialized = json.dumps(vals_fallback)
    assert 'RAW_FALLBACK_WHAT_DO_NOT_LEAK' not in fallback_serialized
    assert 'RAW_FALLBACK_EVIDENCE_DO_NOT_LEAK' not in fallback_serialized
