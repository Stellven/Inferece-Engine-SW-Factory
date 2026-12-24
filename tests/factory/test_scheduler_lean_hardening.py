"""Regression tests for Scheduler host optimizations."""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from jiuwenswarm.factory import (
    fresh_bluezone, node_check, node_contract, node_finalize, scheduler, scheduler_actions,
    scheduler_brief, scheduler_direct, tactics_ledger,
)
from jiuwenswarm.factory.store import Store
from jiuwenswarm.factory.taskgraph import seed_plan
from test_capsules import setup
from test_node_contracts import write_contract
from test_scheduler_runtime_v2 import graph_node, write_task


def test_fresh_bluezone_allows_safe_env_and_switches_but_blocks_forbidden():
    argv, env = fresh_bluezone.runtime_launch({
        'switches': {
            'LLAMA_BLUEZONE_CUDA_DECODE': True,
            'LLAMA_BLUEZONE_CUDA_DECODE_RECURRENT': True,
            'LLAMA_BLUEZONE_CUDA_DECODE_MAMBA': False,
        },
        'env': {
            'LLAMA_BLUEZONE_CUDA_DECODE_ROUTER': '1',
            'GGML_CUDA_GRAPH_OPT': '1',
        },
    })
    assert argv == []
    assert env == {
        'LLAMA_BLUEZONE_CUDA_DECODE': '1',
        'LLAMA_BLUEZONE_CUDA_DECODE_RECURRENT': '1',
        'LLAMA_BLUEZONE_CUDA_DECODE_MAMBA': '0',
        'LLAMA_BLUEZONE_CUDA_DECODE_ROUTER': '1',
        'GGML_CUDA_GRAPH_OPT': '1',
    }
    for bad in (
        {'switches': {'LD_PRELOAD': True}},
        {'env': {'PATH': '/tmp'}},
        {'env': {'CUDA_VISIBLE_DEVICES': '0'}},
        {'env': {'LLAMA_ARG_MODEL': 'override'}},
        {'env': {'GGML_OPT': '../dir'}},
        {'env': {'GGML_OPT': 'a' * 129}},
        {'env': {'GGML_OPT': float('inf')}},
        {'env': {'LLAMA_BLUEZONE_CUDA_DECODE': '2'}},
        {'switches': {'LLAMA_BLUEZONE_CUDA_DECODE': True}, 'env': {'LLAMA_BLUEZONE_CUDA_DECODE': '0'}},
        {'speculation': {'mode': 'ngram-mod', 'batch': 3}, 'env': {'LLAMA_M6_MAMBA_SPEC_BATCH': 2}},
        {'unexpected': {}},
    ):
        with pytest.raises(ValueError):
            fresh_bluezone.runtime_launch(bad)


def test_fresh_bluezone_normalizes_values_and_keeps_matching_speculation():
    args, env = fresh_bluezone.runtime_launch({
        'switches': {'LLAMA_BLUEZONE_CUDA_DECODE': True},
        'env': {'LLAMA_BLUEZONE_CUDA_DECODE': 1, 'GGML_OPT': False, 'LLAMA_M6_MAMBA_SPEC_BATCH': 3},
        'speculation': {'mode': 'ngram-mod', 'batch': 3},
    })
    assert 'ngram-mod' in args
    assert env['LLAMA_BLUEZONE_CUDA_DECODE'] == '1'
    assert env['GGML_OPT'] == '0'
    assert env['LLAMA_M6_MAMBA_SPEC_BATCH'] == '3'


def test_past_run_deltas_only_include_readable_matching_measurements(tmp_path):
    with Store(tmp_path / 'history') as host:
        for tid in ('prior', 'unrelated'):
            host.create_task(dict(task_id=tid, objective='Measure'))
        task = host.create_task(dict(task_id='current', objective='Compare', target='bluezone-sm89',
                                     constraints={'read_tasks': ['prior']}))
        host.put_artifact('current', 'gui:wave-context.json', b'{"model_id":"granite"}', 'application/json', None)

        def history(store):
            return scheduler_brief._past_run_deltas(store, 'current', task, {})

        assert history(host) == []
        tactic = dict(target_profile='bluezone-sm89', model_id='granite', env_gate='GGML_OPT=1',
                      measured_decode_tok_s=302.47, decode_gain_pct=4.27, outcome='improved')
        valid = tactics_ledger.record_tactic(host, 'prior', dict(tactic, tactic_id='decode'))
        tactics_ledger.record_tactic(host, 'unrelated', dict(tactic, tactic_id='unreadable'))
        for values in (dict(tactic, target_profile='spark-gb10'), dict(outcome='unknown')):
            host.append_observation('prior', dict(kind=tactics_ledger.TACTIC_KIND, values=values))
        for _ in range(65):
            host.append_observation('prior', dict(kind=tactics_ledger.TACTIC_KIND, values=dict(tactic, model_id='other')))
        assert history(host.scoped('current')) == []
        assert history(host.scoped('current', readable=['prior', 'unrelated'])) == [
            dict(tactic_id='decode', obs_id=valid['obs_id'], task_id='prior', outcome='improved',
                 env_gate='GGML_OPT=1', measured_decode_tok_s=302.47, decode_gain_pct=4.27),
        ]
        for i in range(10):
            host.append_observation('current', dict(kind=tactics_ledger.TACTIC_KIND, values=dict(tactic, tactic_id=str(i))))
        assert [row['tactic_id'] for row in history(host)] == list('98765432')


@pytest.mark.parametrize('lanes, cap, expected', [(2, '0', 0), (2, '1', 1), (2, '8', 2), (2, 'bad', 2), (1, '1', 2)])
def test_repair_cap_only_lowers_parallel_fix_budget(tmp_path, monkeypatch, lanes, cap, expected):
    monkeypatch.setenv('FACTORY_LANE_MAX_REPAIR_TURNS', cap)
    with Store(tmp_path / 'repairs') as host:
        write_task(host, tmp_path, 'repair', parallel=lanes)
        node = graph_node(host, 'repair', 'hand_written')
        final = {'node_limits': {'fix_turns': 2}}
        progress = scheduler_actions.fix_progress(host, 'repair', node, final)
        assert progress['limit'] == expected
        assert progress['used'] == 0


@pytest.mark.parametrize('review', [True, False])
def test_fast_inspect_checks_pinned_source_and_supplies_an_accepted_engine_map(setup, tmp_path, monkeypatch, review):
    home, _ = setup
    tid, nid = 'fast', 'inspect_engine'
    monkeypatch.setenv('FACTORY_TASK_ID', tid)
    checkout = home / 'agent-workspace' / 'engine'
    checkout.mkdir(parents=True)
    subprocess.run(['git', 'init', '-q', str(checkout)], check=True)
    subprocess.run(['git', '-C', str(checkout), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                    'commit', '--allow-empty', '-qm', 'Pin source'], check=True)
    pin = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    tool = dict(tool='factory.engine_inspector.verify_source', outputs=['engine_map'],
                inputs={'expected_commit': pin}, stage='native CC execution')
    inspect = dict(node_id=nid, kind='inspect', stage='preliminary', objective='Check the clean checkout pin.',
                   outputs=[dict(name='engine_map', kind='evidence', criteria=['Clean checkout at the pinned commit'])],
                   ccs=[dict(cc='factory.engine_inspector', outputs=['engine_map'], checker=dict(tools=[tool]))],
                   verifier=dict(review=review), hands_to='deliver')
    deliver = dict(node_id='deliver', kind='deliver', stage='preliminary', objective='Deliver the evidence',
                   predecessors=[nid], inputs=[{'name': 'map', 'from': 'inspect_engine.engine_map'}],
                   outputs=[dict(name='request', kind='lab_request')], hands_to='lab_manager',
                   ccs=[dict(cc='factory.lab_manager', outputs=['request'], checker=dict(tools=[]))],
                   verifier=dict(review=False))
    contract = write_contract(tmp_path, dict(format=node_contract.FORMAT, nodes=[inspect, deliver]))
    data = Path(contract).read_bytes()
    with Store(home) as store:
        task = store.create_task(dict(
            task_id=tid, objective='Inspect source', source=dict(subpath='engine', pre_integration_commit=pin),
            allowed_effects=['workspace.read', 'process.exec'], contract_id=contract,
            constraints=dict(contract_sha256=hashlib.sha256(data).hexdigest()),
        ))
        store.put_artifact(tid, 'contract', data, 'application/json', None)
        seed_plan(store, task)
        store.advance_decision(tid, 0, {'hypothesis': 'Check source'})
        result = scheduler.finalize(store, tid, nid, node_finalize.draft_final(inspect), 'Verify the source pin')
        assert result['admitted'], result
        node = graph_node(store, tid, nid)
        monkeypatch.delenv('FACTORY_FAST_INSPECT_ENGINE', raising=False)
        assert scheduler_direct.execute_direct_node(store, tid, node) is None
        monkeypatch.setenv('FACTORY_FAST_INSPECT_ENGINE', '1')
        if review:
            assert scheduler_direct.execute_direct_node(store, tid, node) is None
            assert graph_node(store, tid, nid)['state'] != 'done'
            assert not store._db.execute("SELECT 1 FROM observations WHERE kind='direct_fast_inspect'").fetchone()
            return
        assert scheduler_direct.execute_direct_node(store, tid, dict(node, node_id='inspect_other')) is None
        assert not store._db.execute("SELECT 1 FROM observations WHERE kind='direct_fast_inspect'").fetchone()
        dirty = checkout / 'untracked'
        dirty.write_text('Not the pinned tree')
        assert scheduler_direct.execute_direct_node(store, tid, node) is None
        dirty.unlink()
        direct = scheduler_direct.execute_direct_node(store, tid, node)
        assert direct and direct['mode'] == 'direct_fast_inspect'
        receipt = store.read(tid, direct['evidence_id'])
        assert receipt['host_run']['by'] == 'controller'
        assert receipt['values']['source']['commit'] == pin
        monkeypatch.delenv('FACTORY_FAST_INSPECT_ENGINE')
        done = graph_node(store, tid, nid)
        assert done['state'] == 'done'
        accepted = node_check.accepted_output(store, tid, done, 'engine_map')
        assert accepted['found']['evidence_ids'] == [direct['evidence_id']]
        assert accepted['node_verdict'] == direct['verdict_id']
        result = scheduler.finalize(store, tid, 'deliver', node_finalize.draft_final(deliver), 'Consume the inspection')
        assert result['admitted'], result
        binding = scheduler.bind_dispatch(store, tid, graph_node(store, tid, 'deliver'))
        assert binding['inputs']['map']['node_id'] == nid
