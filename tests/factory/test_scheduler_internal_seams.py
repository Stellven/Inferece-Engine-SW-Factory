"""Seeded negative-control tests for Scheduler internal runtime seams (#595, #335, #349, #601)."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import types
from types import SimpleNamespace

import pytest

from jiuwenswarm.factory import (
    agent_runtime,
    contract as factory_contract,
    node_check,
    node_finalize,
    node_worker,
    parallel,
    run_pause,
    run_record,
    scheduler,
    scheduler_actions,
    scheduler_agent,
    taskgraph,
    telemetry,
    tla_check,
)
from jiuwenswarm.factory.controller import Controller
from jiuwenswarm.factory.store import Store

REPO = Path(__file__).resolve().parents[2]
STAR_CONTRACT = REPO / 'jiuwenswarm' / 'factory' / 'contracts' / 'star-deepseek-v2.json'


@pytest.fixture(autouse=True)
def _windows_posix_compat(tmp_path, monkeypatch):
    """Keep tests running on Windows against unowned POSIX-only helpers without touching unowned files."""
    if os.name == 'nt':
        fake_fcntl = types.ModuleType('fcntl')
        fake_fcntl.LOCK_EX = 2
        fake_fcntl.LOCK_SH = 1
        fake_fcntl.LOCK_NB = 4
        fake_fcntl.LOCK_UN = 8
        fake_fcntl.flock = lambda *_a: None
        if 'fcntl' not in sys.modules:
            monkeypatch.setitem(sys.modules, 'fcntl', fake_fcntl)
        if getattr(telemetry, 'fcntl', None) is None:
            monkeypatch.setattr(telemetry, 'fcntl', fake_fcntl)
        monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path / 'xdg'))


def _prelim_node(
    node_id,
    *,
    kind='inspect',
    objective='Inspect pinned engine source',
    predecessors=(),
    output_name='engine_map',
    output_kind='evidence',
    criteria=('Record source hooks',),
    hands_to='lab_manager',
    ccs=None,
    review=True,
    effects=('process.exec', 'workspace.read'),
):
    slot = dict(id='bind', at='ccs', kind='ccs')
    slot['from'] = 'catalog'
    if ccs is None:
        ccs = [dict(cc='factory.engine_inspector', outputs=[output_name], checker=dict(tools=[]))]
    return dict(
        node_id=node_id,
        kind=kind,
        stage='preliminary',
        objective=objective,
        predecessors=list(predecessors),
        inputs=[],
        outputs=[dict(name=output_name, kind=output_kind, required=True, criteria=list(criteria))],
        ccs=ccs,
        verifier=dict(review=review),
        hands_to=hands_to,
        slots=[slot],
        authority_ceiling=dict(workspace='read', effects=list(effects)),
    )


def _write_format2_contract(path: Path, *, contract_id='seam-contract', version=1, nodes=None):
    if nodes is None:
        nodes = [_prelim_node('inspect', hands_to='deliver')]
    else:
        nodes = list(nodes)
    if not any(n['kind'] == 'deliver' for n in nodes):
        referenced = {dep for n in nodes for dep in n.get('predecessors', ())}
        leaves = [n['node_id'] for n in nodes if n['node_id'] not in referenced]
        for n in nodes:
            if n['node_id'] in leaves and n.get('hands_to') == 'lab_manager':
                n['hands_to'] = 'deliver'
        nodes.append(_prelim_node(
            'deliver',
            kind='deliver',
            objective='Deliver verified outputs',
            predecessors=leaves,
            output_name='lab_request',
            output_kind='lab_request',
            criteria=('Publish to lab manager',),
            ccs=[dict(cc='factory.lab_manager', outputs=['lab_request'], checker=dict(tools=[]))],
            review=False,
            hands_to='lab_manager',
            effects=('process.exec',),
        ))
    doc = json.loads(STAR_CONTRACT.read_text(encoding='utf-8'))
    doc['contract_id'] = contract_id
    doc['version'] = version
    doc['extensions']['factory.node-contracts'] = dict(format='factory.node-contracts/2', nodes=nodes)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(doc, indent=2).encode('utf-8')
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest(), doc


def _node(store, task_id, node_id):
    return next(n for n in taskgraph.plan_get(store, task_id)['nodes'] if n['node_id'] == node_id)


# ---------------------------------------------------------------------------
# 1. ThreadPoolExecutor SQLite/state race & _save unique .tmp race
# ---------------------------------------------------------------------------

def test_save_concurrent_threads_no_tmp_race_or_json_corruption(tmp_path):
    with Store(tmp_path / 'home') as store:
        store.create_task(dict(task_id='race-save', objective='concurrent state save'))
        ctrl = Controller(store=store)
        barrier = threading.Barrier(8)
        errors = []

        def worker(idx):
            try:
                barrier.wait(timeout=5)
                for step in range(25):
                    ctrl._save('race-save', dict(turns=idx * 100 + step, started=1.0, active_s=0.0, tick=None))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(8)))

        assert errors == [], f'Concurrent _save raised errors: {errors!r}'
        state_path = ctrl._state_path('race-save')
        parsed = json.loads(state_path.read_text(encoding='utf-8'))
        assert isinstance(parsed['turns'], int)
        leftover_tmps = list(state_path.parent.glob('*.tmp'))
        assert leftover_tmps == []


def test_finalize_pending_parallel_threads_no_sqlite_race_or_state_clobber(tmp_path, monkeypatch):
    node_ids = ['lane_1', 'lane_2', 'lane_3', 'lane_4']
    nodes = [
        _prelim_node(
            nid,
            kind='inspect',
            objective=f'Inspect {nid}',
            output_name='result',
            criteria=(f'Complete {nid}',),
            effects=('process.exec',),
        )
        for nid in node_ids
    ]
    contract_path = tmp_path / 'contract.json'
    sha, _ = _write_format2_contract(contract_path, contract_id='parallel-finalize', nodes=nodes)

    with Store(tmp_path / 'home') as store:
        task = store.create_task(dict(
            task_id='parfin',
            objective='Parallel finalize stress test',
            contract_id=str(contract_path),
            allowed_effects=['process.exec'],
            constraints=dict(
                contract_sha256=sha,
                auto_finalize=False,
                parallel=dict(max_nodes=4),
            ),
            budget=dict(max_turns=10, wall_clock_s=600),
        ))
        taskgraph.seed_plan(store, task)
        ctrl = Controller(store=store, grants=['process.exec'], scheduler=None)
        assert ctrl.scheduler is None

        barrier = threading.Barrier(4)
        worker_threads = []

        def fake_subprocess(home, task_id, node_id, attempt=1, mode='finalize', check_id=None, turn=None, timeout=None):
            worker_threads.append((node_id, threading.get_ident()))
            barrier.wait(timeout=10)
            with Store(home) as worker_store:
                node = _node(worker_store, task_id, node_id)
                wt = worker_store.get_task(task_id)
                prelim = scheduler.preliminary_for(wt, node, scheduler._contracts(worker_store, wt))
                final = node_finalize.draft_final(prelim)
                res = scheduler.finalize(worker_store, task_id, node_id, final, f'admit {node_id}', turn=turn)
                assert res['admitted'], res
            return 0

        monkeypatch.setattr(scheduler_agent, 'run_subprocess', fake_subprocess)

        state = ctrl._load('parfin')
        stuck = ctrl._finalize_pending('parfin', state)
        assert stuck == []
        assert len({tid for _, tid in worker_threads}) == 4, 'Expected 4 concurrent worker threads'
        assert set(state.get('scheduler_outcomes', {}).keys()) == set(node_ids)
        assert all(state['scheduler_outcomes'][nid] == 'admitted' for nid in node_ids)
        for nid in node_ids:
            assert _node(store, 'parfin', nid).get('final_contract')
        saved = json.loads(ctrl._state_path('parfin').read_text(encoding='utf-8'))
        assert set(saved.get('scheduler_outcomes', {}).keys()) == set(node_ids)


# ---------------------------------------------------------------------------
# 2. Token Usage Normalization (controller.py + agent_runtime.py)
# ---------------------------------------------------------------------------

def test_turn_normalizes_openai_chat_completions_usage_and_prevents_false_unworked(tmp_path):
    with Store(tmp_path / 'home') as store:
        store.create_task(dict(
            task_id='tok',
            objective='Token accounting check',
            budget=dict(max_turns=2, wall_clock_s=600),
        ))

        async def openai_error_stream(_request):
            yield dict(
                event_type='chat.error',
                code='malformed_tool_call',
                detail='bad args json',
                usage=dict(
                    prompt_tokens=5000,
                    completion_tokens=120,
                    total_tokens=5120,
                    prompt_tokens_details=dict(cached_tokens=2000),
                    completion_tokens_details=dict(reasoning_tokens=30),
                ),
            )

        ctrl = Controller(store=store, facade=openai_error_stream)
        err = asyncio.run(ctrl._turn('tok', '{}', 1, session_id='tok-1', node_id='inspect'))
        assert err == 'ACTOR_UNAVAILABLE'
        # Worked turn (completion_tokens=120) must NOT be classified as unworked!
        assert run_pause.unworked_turns(store, 'tok', 'inspect') == set()

        # Verify telemetry and run_record helpers observe accurate non-zero totals
        events = telemetry.read_events(store.home, 'tok')
        turn_event = next(e for e in reversed(events) if e['event'] == 'agent.turn')
        tokens = turn_event['tokens']
        assert tokens['input_tokens'] == 5000
        assert tokens['output_tokens'] == 120
        assert tokens['cached_input_tokens'] == 2000
        assert tokens['total_tokens'] == 5120
        assert tokens['input_tokens_details'] == {'cached_tokens': 2000}
        assert tokens['output_tokens_details'] == {'reasoning_tokens': 30}
        assert telemetry._token_count(tokens) == 5120
        assert run_record._tokens_of(tokens) == 5120

        # P0 #3a: cache_read_tokens fallback (AGY/Anthropic style) normalizes to cached_input_tokens,
        # and configure_agent forwards FACTORY_FAST_VERIFICATION alongside FACTORY_FAST_INSPECT_ENGINE.
        from jiuwenswarm.factory import controller as ctrl_mod

        norm_cache = ctrl_mod._normalize_token_usage({
            'input_tokens': 800,
            'output_tokens': 120,
            'cache_read_tokens': 450,
        })
        assert norm_cache == {
            'input_tokens': 800,
            'output_tokens': 120,
            'cached_input_tokens': 450,
            'total_tokens': 920,
        }
        prev_fv = os.environ.get('FACTORY_FAST_VERIFICATION')
        try:
            os.environ['FACTORY_FAST_VERIFICATION'] = '1'
            mcp_toml = ctrl_mod.configure_agent(store.get_task('tok'), home=store.home).read_text(encoding='utf-8')
            assert 'FACTORY_FAST_VERIFICATION = "1"' in mcp_toml
        finally:
            if prev_fv is None:
                os.environ.pop('FACTORY_FAST_VERIFICATION', None)
            else:
                os.environ['FACTORY_FAST_VERIFICATION'] = prev_fv


def test_agent_runtime_forwards_usage_and_preserves_scheduler_exhaustion(tmp_path, monkeypatch):
    (tmp_path / '.git').mkdir()
    mcp_path = tmp_path / 'mcp.toml'
    mcp_path.write_text(
        '[mcp_servers.cc]\ncommand="unused"\nargs=[]\n[mcp_servers.cc.env]\n'
        + 'FACTORY_WORKSPACE=' + json.dumps(str(tmp_path)) + '\nFACTORY_NODE_ID="patch"\n',
        encoding='utf-8',
    )

    @asynccontextmanager
    async def transport(_):
        yield None, None

    @asynccontextmanager
    async def session(*_, **__):
        async def initialize():
            return None

        async def list_tools():
            return SimpleNamespace(tools=[SimpleNamespace(name='cc_call')])

        yield SimpleNamespace(initialize=initialize, list_tools=list_tools)

    mcp_mod = types.ModuleType('mcp')
    mcp_mod.ClientSession = session
    mcp_mod.StdioServerParameters = lambda **kw: SimpleNamespace(**kw)
    mcp_client_mod = types.ModuleType('mcp.client')
    mcp_stdio_mod = types.ModuleType('mcp.client.stdio')
    mcp_stdio_mod.stdio_client = transport
    monkeypatch.setitem(sys.modules, 'mcp', mcp_mod)
    monkeypatch.setitem(sys.modules, 'mcp.client', mcp_client_mod)
    monkeypatch.setitem(sys.modules, 'mcp.client.stdio', mcp_stdio_mod)
    if 'jiuwenswarm.factory.deep_agent_runtime' not in sys.modules:
        dar_stub = types.ModuleType('jiuwenswarm.factory.deep_agent_runtime')
        dar_stub.SCHEDULER_HARD_BUDGET = 24
        dar_stub.DEFAULT_MAX_TOOL_OUTPUT_BYTES = 8192
        monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.deep_agent_runtime', dar_stub)

    # Case A: Normal actor turn forwards usage/tokens on chat.final
    async def invoke_answer(*_args, **_kwargs):
        return {
            'result_type': 'answer',
            'output': 'done',
            'usage': {'prompt_tokens': 1500, 'completion_tokens': 80, 'total_tokens': 1580},
        }

    monkeypatch.setattr(agent_runtime, '_invoke_agent', invoke_answer)
    events = asyncio.Queue()
    req = SimpleNamespace(params={'query': '{}'}, request_id='req-usage')
    asyncio.run(agent_runtime._run(req, mcp_path, 'actor', events, ('key', 'https://example.invalid', 'actor')))
    final_ev = events.get_nowait()
    assert final_ev['event_type'] == 'chat.final'
    assert final_ev['usage'] == {'prompt_tokens': 1500, 'completion_tokens': 80, 'total_tokens': 1580}
    assert final_ev['tokens'] == {'prompt_tokens': 1500, 'completion_tokens': 80, 'total_tokens': 1580}

    # Case B: Scheduler exhaustion with attached 'usage' still raises SchedulerIterationExhausted
    async def invoke_sched_exhausted(*_args, **_kwargs):
        return {
            'result_type': 'error',
            'output': agent_runtime.ITERATIONS_EXHAUSTED,
            'usage': {'input_tokens': 2200, 'output_tokens': 95, 'total_tokens': 2295},
        }

    monkeypatch.setattr(agent_runtime, '_invoke_agent', invoke_sched_exhausted)
    sched_events = asyncio.Queue()
    with pytest.raises(agent_runtime.SchedulerIterationExhausted):
        asyncio.run(agent_runtime._run(req, mcp_path, 'scheduler', sched_events, ('key', 'https://example.invalid', 'sched')))


# ---------------------------------------------------------------------------
# 3. inspect_engine closure loop & multi-receipt custody (scheduler_actions.py)
# ---------------------------------------------------------------------------

def _seed_verified_inspect_node(tmp_path, monkeypatch, *, fresh_verdict=False):
    contract_path = tmp_path / 'inspect-contract.json'
    sha, _ = _write_format2_contract(contract_path, contract_id='inspect-seam')
    store = Store(tmp_path / 'home')
    task = store.create_task(dict(
        task_id='insp',
        objective='Inspect engine',
        contract_id=str(contract_path),
        allowed_effects=['process.exec', 'workspace.read'],
        constraints=dict(contract_sha256=sha),
        budget=dict(max_turns=5, wall_clock_s=600),
    ))
    taskgraph.seed_plan(store, task)
    node = _node(store, 'insp', 'inspect')
    prelim = scheduler.preliminary_for(task, node, scheduler._contracts(store, task))
    final = node_finalize.draft_final(prelim)
    final['ccs'] = [dict(cc='factory.engine_inspector', outputs=['engine_map'], checker=dict(tools=[]))]
    assert scheduler.finalize(store, 'insp', 'inspect', final, 'bind inspector')['admitted']
    scheduler.bind_dispatch(store, 'insp', _node(store, 'insp', 'inspect'))

    obs = store.append_observation('insp', dict(kind='engine_map', values=dict(node_id='inspect', hooks=['decode'])))

    class PassingReviewer:
        identity = 'passing-reviewer'

    with monkeypatch.context() as mp:
        mp.setenv('FACTORY_FAST_INSPECT_ENGINE', '1')
        checks = node_check.NodeChecks(store, reviewer=PassingReviewer())
        cc_res = checks.start(
            'insp', 'inspect', 'cc:factory.engine_inspector',
            candidates={'engine_map': {'refs': {'evidence_ids': [obs['obs_id']]}}},
            step_claim='Published engine_map observation',
            background=False,
        )
        assert cc_res['passed'] is True, cc_res
        verdict_res = checks.start(
            'insp', 'inspect', 'node',
            candidates={'engine_map': {'refs': {'evidence_ids': [obs['obs_id']]}}},
            step_claim='Verify inspect_engine outputs',
            background=False,
        )
        assert verdict_res['passed'] is True, verdict_res

    if fresh_verdict:
        # Mark the recorded measurement fresh_verdict=True (matching state-dependent verifiers)
        row = store._db.execute(
            'SELECT "values" FROM observations WHERE task_id=? AND obs_id=?',
            ('insp', verdict_res['obs_id']),
        ).fetchone()
        vals = json.loads(row['values'])
        assert vals['measurements']
        vals['measurements'][0]['fresh_verdict'] = True
        store._db.execute('DROP TRIGGER IF EXISTS observations_update')
        store._db.execute(
            'UPDATE observations SET "values"=? WHERE task_id=? AND obs_id=?',
            (json.dumps(vals), 'insp', verdict_res['obs_id']),
        )
    return store, cc_res['obs_id'], verdict_res['obs_id']


def test_complete_verified_node_closes_fresh_verdict_in_one_tick(tmp_path, monkeypatch):
    store, _cc_id, verdict_id = _seed_verified_inspect_node(tmp_path, monkeypatch, fresh_verdict=True)
    with store:
        rechecked = []
        monkeypatch.setattr(
            node_check.NodeChecks,
            '_recheck',
            lambda self, tid, chk: rechecked.append(chk['obs_id']) or None,
        )
        closed = scheduler_actions.complete_verified_node(store, 'insp')
        assert closed == 'inspect'
        assert _node(store, 'insp', 'inspect')['state'] == 'done'
        assert len(rechecked) >= 1 and verdict_id


def test_complete_verified_node_records_closure_blocked_and_escalates_after_two_passes(tmp_path, monkeypatch):
    store, _cc_id, _verdict_id = _seed_verified_inspect_node(tmp_path, monkeypatch, fresh_verdict=False)
    with store:
        monkeypatch.setattr(
            node_check,
            '_candidate_problem',
            lambda _host, _tid, _node, _chk: 'missing required engine_map output',
        )
        rev_before = taskgraph.plan_get(store, 'insp')['rev']

        # Pass 1: records closure_blocked (streak=1, not yet escalated)
        assert scheduler_actions.complete_verified_node(store, 'insp') is None
        blocked_rows = [v for _, v, _ in scheduler._host_records(store, 'insp', 'closure_blocked')]
        assert len(blocked_rows) == 1
        assert blocked_rows[0]['streak'] == 1 and blocked_rows[0]['escalated'] is False
        assert 'missing required engine_map output' in blocked_rows[0]['reason']
        assert scheduler_actions.latest_failure(store, 'insp', _node(store, 'insp', 'inspect')) is None

        # Pass 2: 2nd consecutive identical non-closing pass -> escalates & surfaces failure
        assert scheduler_actions.complete_verified_node(store, 'insp') is None
        blocked_rows = [v for _, v, _ in scheduler._host_records(store, 'insp', 'closure_blocked')]
        assert len(blocked_rows) == 2
        assert blocked_rows[1]['streak'] == 2 and blocked_rows[1]['escalated'] is True
        assert taskgraph.plan_get(store, 'insp')['rev'] == rev_before
        failed = scheduler_actions.latest_failure(store, 'insp', _node(store, 'insp', 'inspect'))
        assert failed is not None
        assert 'missing required engine_map output' in failed['reason']

        # Pass 3: already escalated for this generation/verdict -> does not spam duplicate rows
        assert scheduler_actions.complete_verified_node(store, 'insp') is None
        blocked_rows = [v for _, v, _ in scheduler._host_records(store, 'insp', 'closure_blocked')]
        assert len(blocked_rows) == 2


def test_complete_verified_node_attaches_all_multi_receipt_custody_ids(tmp_path, monkeypatch):
    from jiuwenswarm.factory import lab_manager

    nodes = [
        _prelim_node(
            'deliver',
            kind='deliver',
            objective='Deliver matrix rows to Lab',
            output_name='delivery',
            output_kind='lab_request',
            criteria=('Publish all rows',),
            ccs=[dict(cc='factory.lab_manager', outputs=['delivery'], checker=dict(tools=[]))],
            review=False,
            effects=('process.exec',),
        ),
    ]
    contract_path = tmp_path / 'custody-contract.json'
    sha, _ = _write_format2_contract(contract_path, contract_id='custody-multi', nodes=nodes)
    with Store(tmp_path / 'home') as store:
        task = store.create_task(dict(
            task_id='cust',
            objective='Multi-receipt custody',
            contract_id=str(contract_path),
            allowed_effects=['process.exec'],
            constraints=dict(contract_sha256=sha, lab_delivery='custody'),
            budget=dict(max_turns=5, wall_clock_s=600),
        ))
        taskgraph.seed_plan(store, task)
        node = _node(store, 'cust', 'deliver')
        final = node_finalize.draft_final(scheduler.preliminary_for(task, node, scheduler._contracts(store, task)))
        assert scheduler.finalize(store, 'cust', 'deliver', final, 'admit deliver')['admitted']
        binding = scheduler.bind_dispatch(store, 'cust', _node(store, 'cust', 'deliver'))
        receipt_ids = []
        for idx in range(1, 4):
            rid = f'req-{idx}'
            obs = store.append_observation('cust', dict(
                obs_id=f'{rid}:request',
                kind='lab_request',
                host_run=dict(by='lab_manager'),
                values=dict(
                    request_id=rid,
                    delivery=dict(
                        node_id='deliver',
                        dispatch=binding['digest'],
                        final_digest=binding['final_digest'],
                        custody=True,
                    ),
                ),
            ))
            receipt_ids.append(obs['obs_id'])

        # Partial completeness (custody_complete returns []): must NOT close prematurely
        monkeypatch.setattr(lab_manager, 'custody_complete', lambda *_a, **_kw: [], raising=False)
        assert scheduler_actions.complete_verified_node(store, 'cust') is None
        assert _node(store, 'cust', 'deliver')['state'] != 'done'

        # Full completeness (custody_complete returns all 3 receipts): closes with ALL 3 attached
        monkeypatch.setattr(
            lab_manager,
            'custody_complete',
            lambda _s, _t, _n, evidence_ids=None: list(receipt_ids)
            if (evidence_ids is None or set(receipt_ids) <= set(evidence_ids)) else [],
            raising=False,
        )
        assert scheduler_actions.complete_verified_node(store, 'cust') == 'deliver'
        done_node = _node(store, 'cust', 'deliver')
        assert done_node['state'] == 'done'
        assert done_node['evidence_ids'] == receipt_ids


# ---------------------------------------------------------------------------
# 4. Actor Turn Clobber (node_worker.py) & review=False Handoff (agent_runtime.py)
# ---------------------------------------------------------------------------

def test_node_worker_preserves_custody_instructions_and_skips_turn2_clobber(tmp_path, monkeypatch):
    monkeypatch.setenv('FACTORY_AGENT_OPENAI_BASE_URL', 'https://model.invalid/v1')
    monkeypatch.setenv('FACTORY_ACTOR_MODEL', 'actor-fixture')
    checkout = tmp_path / 'worktree'
    checkout.mkdir()
    seen_queries = []

    async def capture_stream(request, _config, *, role):
        assert role == 'actor'
        seen_queries.append(json.loads(request.params['query']))
        yield dict(event_type='chat.final', content='ok')

    monkeypatch.setattr(agent_runtime, 'runtime_stream', capture_stream)

    with Store(tmp_path / 'home') as store:
        store.create_task(dict(
            task_id='clobber',
            objective='Deliver candidate',
            allowed_effects=['process.exec'],
            operator_labels={'wave': 'w1'},
            resources={'gpu': 1},
        ))

        # Turn 1 from parallel_run.node_message with custody-specific instructions
        custody_text = 'Package the predecessor source diff and send via Lab Manager custody.'
        t1_query = json.dumps(dict(
            task_id='clobber',
            node_id='deliver',
            scope='Work for this node only.',
            closure=custody_text,
            objective='Deliver candidate',
            operator_labels={'wave': 'w1'},
            resources={'gpu': 1},
            instructions=custody_text,
        ))
        err1 = asyncio.run(node_worker._run(dict(
            home=tmp_path / 'home', task_id='clobber', node_id='deliver', cwd=checkout,
            query=t1_query, turn=1, session_id='clobber-deliver-g1', grants=['process.exec'],
        )))
        assert err1 is None
        assert seen_queries[0]['instructions'] == custody_text
        assert seen_queries[0]['workspace'] == str(checkout.resolve())

        # Turn 2 from parallel_run.node_message (first=False omits objective/operator_labels/resources/instructions)
        t2_query = json.dumps(dict(
            task_id='clobber',
            node_id='deliver',
            scope='Work for this node only.',
            closure='Submit candidates.',
        ))
        err2 = asyncio.run(node_worker._run(dict(
            home=tmp_path / 'home', task_id='clobber', node_id='deliver', cwd=checkout,
            query=t2_query, turn=2, session_id='clobber-deliver-g1', grants=['process.exec'],
        )))
        assert err2 is None
        assert seen_queries[1]['workspace'] == str(checkout.resolve())
        for static_key in ('objective', 'operator_labels', 'resources', 'instructions'):
            assert static_key not in seen_queries[1], f'Unexpected re-injection of {static_key} on turn 2'


def test_handoff_packet_and_allows_node_selector_when_review_false(tmp_path):
    (tmp_path / '.git').mkdir()
    env = {'FACTORY_NODE_ID': 'integrate_a', 'FACTORY_WORKSPACE': str(tmp_path)}
    query_with_cc = json.dumps(dict(
        node_id='integrate_a',
        checkout=str(tmp_path),
        node=dict(
            objective='Implement deterministic patch lane',
            final_contract='final-pin',
            outputs=[{'name': 'patch', 'kind': 'diff'}],
            capsule_checks=[{'cc': 'factory.source_workbench', 'outputs': ['patch']}],
            verifier={'review': False},
        ),
    ))
    packet = agent_runtime._handoff_packet(query_with_cc, env)
    assert packet is not None
    assert packet['checks']['node'] == ['patch']
    node_start = dict(
        cc='factory.node_check',
        capability='start',
        inputs=dict(
            node_id='integrate_a',
            output='node',
            candidates={'patch': {'checkout': str(tmp_path.resolve())}},
            step_claim='Submit retained deterministic diff to node verifier',
        ),
    )
    assert agent_runtime._handoff_allows(packet, node_start) is True

    # Deterministic diff node with no capsule_checks also allows 'node' handoff
    query_no_cc = json.dumps(dict(
        node_id='integrate_a',
        checkout=str(tmp_path),
        node=dict(
            objective='Pure deterministic diff lane',
            final_contract='final-pin',
            outputs=[{'name': 'patch', 'kind': 'diff'}],
            capsule_checks=[],
            verifier={'review': False},
        ),
    ))
    packet2 = agent_runtime._handoff_packet(query_no_cc, env)
    assert packet2 is not None and packet2['checks'] == {'node': ['patch']}
    assert agent_runtime._handoff_allows(packet2, node_start) is True


# ---------------------------------------------------------------------------
# 5. Lab Reopen Brief Schema & Replan hashlib / #335 Pause / #349 Turn Guard
# ---------------------------------------------------------------------------

def test_lab_build_failure_reopen_reaches_worker_brief_for(tmp_path):
    with Store(tmp_path / 'home') as store:
        store.create_task(dict(task_id='labrep', objective='Two-branch Lab repair'))
        ev = store.append_observation('labrep', dict(kind='observation', values={'done': True}))
        with store._transaction():
            taskgraph._apply_patch(
                store, 'labrep',
                {'add': [
                    dict(node_id='branch_a', kind='integrate', title='Healthy branch A', state='done', evidence_ids=[ev['obs_id']]),
                    dict(node_id='deliver_a', kind='deliver', title='Deliver A', depends_on=['branch_a'], state='done', evidence_ids=[ev['obs_id']]),
                    dict(node_id='branch_b', kind='integrate', title='Broken branch B', state='done', evidence_ids=[ev['obs_id']]),
                    dict(node_id='deliver_b', kind='deliver', title='Deliver B', depends_on=['branch_b'], state='done', evidence_ids=[ev['obs_id']]),
                ]},
                0, 0, seed=True, planner='test',
            )
        req_id = 'labreq-link-fail'
        store.append_observation('labrep', dict(
            obs_id=f'{req_id}:report',
            kind='lab_report',
            values=dict(
                request_id=req_id,
                node_id='deliver_b',
                outcome='failed',
                valid=True,
                summary="native link rejected: undefined reference to 'llama_moe_cache::copy(bool)' in src/llama-context.cpp:3162",
            ),
        ))
        res = scheduler_actions.reopen_branch_for_lab_build_failure(store, 'labrep', 'deliver_b', req_id)
        assert res['reopened'] is True and res['target_node_id'] == 'branch_b'

        brief_b = scheduler_actions.worker_brief_for(store, 'labrep', _node(store, 'labrep', 'branch_b'))
        assert brief_b is not None
        assert 'llama_moe_cache::copy' in brief_b['what_failed']
        assert 'src/llama-context.cpp' in brief_b['what_to_change']
        assert brief_b['join'] == 'deliver_b'
        assert brief_b['merge_conflict']
        assert brief_b['diagnostics']['stage'] == 'link'

        # Healthy sibling stays untouched with no reopen brief
        assert _node(store, 'labrep', 'branch_a')['state'] == 'done'
        assert scheduler_actions.worker_brief_for(store, 'labrep', _node(store, 'labrep', 'branch_a')) is None


def _setup_replan_task(tmp_path, task_id='repl'):
    home = tmp_path / 'home'
    handoff = home / 'planner_handoff' / task_id
    rev_dir = handoff / 'revisions'
    rev_dir.mkdir(parents=True, exist_ok=True)

    v1_path = handoff / 'contract.json'
    v1_sha, _ = _write_format2_contract(v1_path, contract_id='repl-contract', version=1)

    v2_nodes = [
        _prelim_node('inspect', hands_to='audit'),
        _prelim_node(
            'audit',
            objective='Audit alignment before integrate',
            predecessors=('inspect',),
            output_name='audit_report',
            criteria=('Audit passes',),
            hands_to='deliver',
        ),
    ]
    v2_path = rev_dir / 'rev2.json'
    v2_sha, _ = _write_format2_contract(v2_path, contract_id='repl-contract', version=2, nodes=v2_nodes)

    rel_contract = f'planner_handoff/{task_id}/contract.json'
    factory_contract.register_task_base(task_id, home, rel_contract)
    store = Store(home)
    task = store.create_task(dict(
        task_id=task_id,
        objective='Replan seam verification',
        contract_id=rel_contract,
        allowed_effects=['process.exec', 'workspace.read'],
        constraints=dict(contract_sha256=v1_sha),
        budget=dict(max_turns=5, wall_clock_s=600),
    ))
    taskgraph.seed_plan(store, task)
    return store, v1_sha, v2_sha


def test_run_replans_persists_contract_artifact_and_releases_scheduler_pause_335(tmp_path, monkeypatch):
    store, _v1_sha, v2_sha = _setup_replan_task(tmp_path, 'repl335')
    with store:
        ev = store.append_observation('repl335', dict(kind='observation', values={'why': 'need audit step'}))
        turn = scheduler.issue_turn(store, 'repl335', 'inspect', 1, deadline_s=120)
        req = scheduler_actions.request_replan(
            store, 'repl335', 'inspect', 'Add alignment audit step', [ev['obs_id']], turn=turn['token'],
        )
        assert req['admitted']
        scheduler.close_turn(store, 'repl335', turn['turn_id'], 0)
        assert run_pause.current(store, 'repl335') is not None

        planner_calls = []
        monkeypatch.setattr(
            scheduler_actions, '_replanner',
            lambda: lambda *_a, **_kw: planner_calls.append(1) or {'contract_revision': 'rev2'},
        )
        results = scheduler_actions.run_replans(store, 'repl335')
        assert len(results) == 1 and results[0]['outcome'] == 'revised'
        assert len(planner_calls) == 1

        # Durable release-contract artifact persisted (no NameError from missing hashlib!)
        artifact = store.read('repl335', 'release-contract:' + v2_sha)
        assert artifact['sha256'] == v2_sha
        # Exact Scheduler-owned replan pause released cleanly (#335)
        assert run_pause.current(store, 'repl335') is None
        assert 'audit' in {n['node_id'] for n in taskgraph.plan_get(store, 'repl335')['nodes']}

        # Simulate crash between REPLAN_DONE_KIND and pause release: restart releases pause with 0 Planner calls
        run_pause.pause(store, 'repl335', f'Replan {req["request_id"]}: Add alignment audit step', by='scheduler-agent')
        assert run_pause.current(store, 'repl335') is not None
        assert scheduler_actions.run_replans(store, 'repl335') == []
        assert run_pause.current(store, 'repl335') is None
        assert len(planner_calls) == 1  # No duplicate Planner dispatch!


def test_run_replans_preserves_operator_pause_during_verified_revision_335(tmp_path, monkeypatch):
    store, _v1_sha, v2_sha = _setup_replan_task(tmp_path, 'replop')
    with store:
        # Operator pauses BEFORE the replan request
        run_pause.pause(store, 'replop', 'Operator holding run for manual inspection', by='operator')
        ev = store.append_observation('replop', dict(kind='observation', values={'why': 'need audit step'}))
        req = scheduler_actions.request_replan(store, 'replop', 'inspect', 'Add audit step', [ev['obs_id']])
        assert req['admitted']

        monkeypatch.setattr(
            scheduler_actions, '_replanner',
            lambda: lambda *_a, **_kw: {'contract_revision': 'rev2'},
        )
        results = scheduler_actions.run_replans(store, 'replop')
        assert len(results) == 1 and results[0]['outcome'] == 'revised'
        assert store.read('replop', 'release-contract:' + v2_sha)['sha256'] == v2_sha
        # Operator pause MUST remain in force!
        paused = run_pause.current(store, 'replop')
        assert paused is not None and paused['by'] == 'operator'


@pytest.mark.parametrize('close_mode', ['unknown_outcome', 'nonzero_error'])
def test_run_replans_holds_abnormal_and_model_delivery_unknown_turns_349(tmp_path, monkeypatch, close_mode):
    store, _v1_sha, _v2_sha = _setup_replan_task(tmp_path, f'repl349_{close_mode}')
    task_id = f'repl349_{close_mode}'
    with store:
        ev = store.append_observation(task_id, dict(kind='observation', values={'why': 'replan before transport drop'}))
        turn = scheduler.issue_turn(store, task_id, 'inspect', 1, deadline_s=120)
        req = scheduler_actions.request_replan(
            store, task_id, 'inspect', 'Split inspect node', [ev['obs_id']], turn=turn['token'],
        )
        assert req['admitted']

        if close_mode == 'unknown_outcome':
            scheduler.host_record(
                store, task_id, scheduler.TURN_END_KIND,
                dict(turn_id=turn['turn_id'], node_id='inspect', attempt=1,
                     outcome='model_delivery_unknown', returncode=None, at=1.0),
                by='controller', module=scheduler.__name__,
                limitations='Originating turn closed with unknown model delivery.',
            )
        else:
            scheduler.close_turn(store, task_id, turn['turn_id'], 75, error='model_delivery_unknown: bridge dropped')

        planner_calls = []
        monkeypatch.setattr(
            scheduler_actions, '_replanner',
            lambda: lambda *_a, **_kw: planner_calls.append(1) or {'contract_revision': 'rev2'},
        )

        # First call: 0 Planner calls, stays at rev 1, records held result & durable typed pause
        first = scheduler_actions.run_replans(store, task_id)
        assert planner_calls == []
        assert taskgraph.plan_get(store, task_id)['rev'] == 1
        assert len(first) == 1 and first[0]['outcome'] == 'held'
        assert first[0]['request_id'] == req['request_id']
        assert len(scheduler_actions.open_replans(store, task_id)) == 1
        paused = run_pause.current(store, task_id)
        assert paused is not None
        assert req['request_id'] in paused['reason']

        # Restart / second poll: still 0 Planner calls, still rev 1, still durably paused!
        second = scheduler_actions.run_replans(store, task_id)
        assert planner_calls == []
        assert second == []
        assert taskgraph.plan_get(store, task_id)['rev'] == 1
        assert run_pause.current(store, task_id) is not None


# ---------------------------------------------------------------------------
# 6. Parallel worktree_lane, TLA execution_model, #595 STALL_TURNS & store guard
# ---------------------------------------------------------------------------

def test_tla_check_accepts_worktree_lane_and_ignores_dict_branch():
    doc = {
        'nodes': [
            {
                'node_id': 'integrate_a',
                'kind': 'integrate',
                'authority_ceiling': {'workspace': 'write'},
                'worktree_lane': 'lane_a',
                'branch': {'parent_id': None, 'hypothesis': 'h1', 'allocation': {'cpu_seconds': 0, 'gpu_seconds': 0}, 'stage': 'hypothesis'},
            },
            {
                'node_id': 'integrate_b',
                'kind': 'integrate',
                'authority_ceiling': {'workspace': 'write'},
                'branch': {'parent_id': None, 'hypothesis': 'h2', 'allocation': {'cpu_seconds': 0, 'gpu_seconds': 0}, 'stage': 'hypothesis'},
            },
            {
                'node_id': 'deliver_out',
                'kind': 'deliver',
                'predecessors': ['integrate_a', 'integrate_b'],
                'authority_ceiling': {'workspace': 'none'},
            },
        ]
    }
    model = tla_check.execution_model(doc)
    assert model['exclusive']['integrate_a'] == ['checkout:lane_a']
    assert model['exclusive']['integrate_b'] == ['checkout']


def test_worktree_lane_validation_holds_and_key():
    lane_a = {'node_id': 'integrate_a', 'kind': 'integrate', 'title': 'A', 'worktree_lane': 'lane_a'}
    lane_b = {'node_id': 'integrate_b', 'kind': 'integrate', 'title': 'B', 'worktree_lane': 'lane_b'}
    taskgraph._validate({'integrate_a': taskgraph._node(lane_a, 0), 'integrate_b': taskgraph._node(lane_b, 0)})

    for bad_lane in ('', '   ', 123, {'nested': 'bad'}):
        bad_node = taskgraph._node({'node_id': 'bad', 'kind': 'integrate', 'title': 'Bad', 'worktree_lane': bad_lane}, 0)
        with pytest.raises(ValueError, match='worktree_lane'):
            taskgraph._validate({'bad': bad_node})

    bare_task = {'source': {'subpath': 'llama.cpp'}, 'constraints': {'parallel': {'max_nodes': 2}}}
    hold_wt = parallel.holds(bare_task, worktrees=True)
    assert hold_wt(lane_a) == {'checkout:lane_a'}
    assert hold_wt(lane_b) == {'checkout:lane_b'}
    assert hold_wt(lane_a).isdisjoint(hold_wt(lane_b))

    hold_shared = parallel.holds(bare_task, worktrees=False)
    assert hold_shared(lane_a) == {'checkout'}
    assert hold_shared(lane_b) == {'checkout'}
    assert parallel.worktree_key({'node_id': 'step_1', 'worktree_lane': 'shared_lane'}) == 'shared_lane'


def _seed_parallel_stall_task(controller: Controller, *, max_turns: int = 12, node_max_turns: int = 8) -> None:
    controller.store.create_task({
        'task_id': 'p595',
        'objective': 'stall proxy test',
        'constraints': {'parallel': {'max_nodes': 2, 'node_max_turns': node_max_turns}},
        'budget': {'max_turns': max_turns, 'wall_clock_s': 600},
        'allowed_effects': [],
    })
    host = controller.store
    check = {
        'outputs': [{'name': 'engine_map', 'kind': 'evidence', 'criteria': ['Record engine map.']}],
        'ccs': [],
        'verifier': {'review': True},
    }
    with host._transaction():
        taskgraph._apply_patch(
            host,
            'p595',
            {'add': [taskgraph._node({'node_id': 'inspect_engine', 'kind': 'inspect', 'title': 'inspect', 'check': check}, 0)]},
            0,
            0,
            seed=True,
            planner='test',
        )


def _admit_inspect_final(store: Store, task_id: str, node_id: str, turn=None) -> None:
    node = _node(store, task_id, node_id)
    final = node_finalize.draft_final(scheduler.preliminary_for(store.get_task(task_id), node, None))
    final['ccs'] = [{'cc': 'factory.evidence', 'outputs': ['engine_map'], 'checker': {'tools': []}}]
    res = scheduler.finalize(store, task_id, node_id, final, 'bind evidence cc', turn=turn)
    assert res['admitted'], res


def test_595_node_signature_ignores_non_closing_check_observations_and_tracks_real_progress(tmp_path: Path):
    controller = Controller(tmp_path / 'home')
    _seed_parallel_stall_task(controller)
    store = controller.store
    sig0 = parallel.node_signature(store, 'p595', 'inspect_engine')

    # Repeated non-closing check / closure-blocked observations must NOT advance node_signature.
    for kind in ('node_check', 'node_check_request', 'node_check_error', 'closure_blocked'):
        store.append_observation('p595', {'kind': kind, 'values': {'node_id': 'inspect_engine', 'passed': True}})
        assert parallel.node_signature(store, 'p595', 'inspect_engine') == sig0, f'{kind} spuriously changed node_signature'

    # Legitimate progress (engine_map / measurement observation) MUST advance node_signature.
    store.append_observation('p595', {'kind': 'engine_map', 'values': {'node_id': 'inspect_engine', 'files': ['a.cpp']}})
    sig1 = parallel.node_signature(store, 'p595', 'inspect_engine')
    assert sig1 != sig0

    # Updating node graph state MUST also advance node_signature.
    _admit_inspect_final(store, 'p595', 'inspect_engine')
    sig2 = parallel.node_signature(store, 'p595', 'inspect_engine')
    assert sig2 != sig1


def test_595_repeated_non_closing_node_checks_trigger_stall_turns(tmp_path: Path):
    from jiuwenswarm.factory import final_binding
    from jiuwenswarm.factory.controller import STALL_TURNS

    controller = Controller(tmp_path / 'home')
    _seed_parallel_stall_task(controller, max_turns=12, node_max_turns=8)
    _admit_inspect_final(controller.store, 'p595', 'inspect_engine')
    turns_seen: list[int] = []

    async def looping_actor(request):
        turn_num = len(turns_seen) + 1
        turns_seen.append(turn_num)
        controller.store.append_observation(
            'p595',
            {
                'kind': 'node_check_request',
                'values': {
                    'node_id': 'inspect_engine',
                    'output': 'node',
                    'seq': turn_num,
                    'key': f'k-{turn_num}',
                    'generation': 0,
                    'candidates': {'engine_map': 'empty'},
                },
                'host_run': {'by': 'node_check'},
            },
        )
        controller.store.append_observation(
            'p595',
            {
                'kind': 'node_check',
                'values': {
                    'node_id': 'inspect_engine',
                    'output': 'node',
                    'request_seq': turn_num,
                    'key': f'k-{turn_num}',
                    'generation': 0,
                    'state': 'finished',
                    'outcome': 'pass',
                    'passed': True,
                    'candidates': {'engine_map': 'empty'},
                    'subjects': {},
                },
                'host_run': {'by': 'node_check'},
            },
        )
        controller.store.append_observation(
            'p595',
            {
                'kind': 'closure_blocked',
                'values': {'node_id': 'inspect_engine', 'reason': 'engine_map=0'},
                'host_run': {'by': 'scheduler_actions'},
            },
        )
        yield {'event': 'chat.final'}

    controller.facade = looping_actor
    result = asyncio.run(asyncio.wait_for(controller.run('p595'), timeout=30))
    assert result['outcome'] == 'partial'
    assert f'stalled: {STALL_TURNS} consecutive turns changed nothing on it' in result['stop_reason']
    assert len(turns_seen) == STALL_TURNS + 1
    assert len(turns_seen) < 8

    # When node_dispatch_binding is already frozen, STALL_TURNS fires in exactly STALL_TURNS turns.
    c2 = Controller(tmp_path / 'home2')
    _seed_parallel_stall_task(c2, max_turns=12, node_max_turns=8)
    _admit_inspect_final(c2.store, 'p595', 'inspect_engine')
    final_binding.freeze_binding(c2.store, 'p595', 'inspect_engine')
    turns_frozen: list[int] = []

    async def looping_actor_frozen(request):
        turn_num = len(turns_frozen) + 1
        turns_frozen.append(turn_num)
        c2.store.append_observation(
            'p595',
            {
                'kind': 'node_check_request',
                'values': {
                    'node_id': 'inspect_engine',
                    'output': 'node',
                    'seq': turn_num,
                    'key': f'kf-{turn_num}',
                    'generation': 0,
                    'candidates': {'engine_map': 'empty'},
                },
                'host_run': {'by': 'node_check'},
            },
        )
        c2.store.append_observation(
            'p595',
            {
                'kind': 'node_check',
                'values': {
                    'node_id': 'inspect_engine',
                    'output': 'node',
                    'request_seq': turn_num,
                    'key': f'kf-{turn_num}',
                    'generation': 0,
                    'state': 'finished',
                    'outcome': 'pass',
                    'passed': True,
                    'candidates': {'engine_map': 'empty'},
                    'subjects': {},
                },
                'host_run': {'by': 'node_check'},
            },
        )
        yield {'event': 'chat.final'}

    c2.facade = looping_actor_frozen
    res2 = asyncio.run(asyncio.wait_for(c2.run('p595'), timeout=30))
    assert res2['outcome'] == 'partial'
    assert f'stalled: {STALL_TURNS} consecutive turns changed nothing on it' in res2['stop_reason']
    assert len(turns_frozen) == STALL_TURNS


def test_store_fsync_dir_windows_guard_is_safe_without_o_directory(tmp_path, monkeypatch):
    monkeypatch.delattr(os, 'O_DIRECTORY', raising=False)
    Store._fsync_dir(tmp_path)


# ---------------------------------------------------------------------------
# Additional Edge-Case & Integration Boundary Tests
# ---------------------------------------------------------------------------

def test_finalize_pending_parallel_mixed_outcomes_merges_per_node_deltas(tmp_path, monkeypatch):
    node_ids = ['ok_1', 'ok_2', 'stuck_3', 'ok_4']
    nodes = [
        _prelim_node(
            nid, kind='inspect', objective=f'Inspect {nid}', output_name='result',
            criteria=(f'Complete {nid}',), effects=('process.exec',),
        )
        for nid in node_ids
    ]
    contract_path = tmp_path / 'mixed-par.json'
    sha, _ = _write_format2_contract(contract_path, contract_id='parallel-mixed', nodes=nodes)

    with Store(tmp_path / 'home') as store:
        task = store.create_task(dict(
            task_id='parmix',
            objective='Parallel finalize mixed outcomes',
            contract_id=str(contract_path),
            allowed_effects=['process.exec'],
            constraints=dict(contract_sha256=sha, auto_finalize=False, parallel=dict(max_nodes=4)),
            budget=dict(max_turns=10, wall_clock_s=600),
        ))
        taskgraph.seed_plan(store, task)
        ctrl = Controller(store=store, grants=['process.exec'], scheduler=None)
        barrier = threading.Barrier(4)

        def fake_subprocess(home, task_id, node_id, attempt=1, mode='finalize', check_id=None, turn=None, timeout=None):
            if attempt == 1:
                barrier.wait(timeout=10)
            if node_id == 'stuck_3':
                return 0  # completes without admitting a final -> missing_final
            with Store(home) as worker_store:
                node = _node(worker_store, task_id, node_id)
                wt = worker_store.get_task(task_id)
                prelim = scheduler.preliminary_for(wt, node, scheduler._contracts(worker_store, wt))
                final = node_finalize.draft_final(prelim)
                res = scheduler.finalize(worker_store, task_id, node_id, final, f'admit {node_id}', turn=turn)
                assert res['admitted'], res
            return 0

        monkeypatch.setattr(scheduler_agent, 'run_subprocess', fake_subprocess)
        state = ctrl._load('parmix')
        stuck = ctrl._finalize_pending('parmix', state)
        assert stuck == ['stuck_3']
        assert state['scheduler_outcomes']['ok_1'] == 'admitted'
        assert state['scheduler_outcomes']['ok_2'] == 'admitted'
        assert state['scheduler_outcomes']['ok_4'] == 'admitted'
        assert state['scheduler_outcomes']['stuck_3'] == 'missing_final'
        assert set(state['parallel_stuck'].keys()) == {'stuck_3'}


def test_token_normalization_codex_partial_and_handoff_merge(tmp_path, monkeypatch):
    # Partial Codex usage preserves exact dict compatibility with test_telemetry.py:118
    from jiuwenswarm.factory.controller import _normalize_token_usage

    assert _normalize_token_usage({'input_tokens': 12, 'output_tokens': None}) == {
        'input_tokens': 12, 'output_tokens': None,
    }
    codex = _normalize_token_usage({
        'input_tokens': 1000,
        'output_tokens': 250,
        'cached_input_tokens': 400,
        'input_tokens_details': {'cached_tokens': 400},
    })
    assert codex == {
        'input_tokens': 1000,
        'output_tokens': 250,
        'cached_input_tokens': 400,
        'total_tokens': 1250,
        'input_tokens_details': {'cached_tokens': 400},
    }

    # Agent runtime merges usage across exhausted primary actor turn + handoff turn
    (tmp_path / '.git').mkdir()
    mcp_path = tmp_path / 'mcp.toml'
    mcp_path.write_text(
        '[mcp_servers.cc]\ncommand="unused"\nargs=[]\n[mcp_servers.cc.env]\n'
        + 'FACTORY_WORKSPACE=' + json.dumps(str(tmp_path)) + '\nFACTORY_NODE_ID="patch"\n',
        encoding='utf-8',
    )

    @asynccontextmanager
    async def transport(_):
        yield None, None

    @asynccontextmanager
    async def session(*_, **__):
        async def initialize():
            return None

        async def list_tools():
            return SimpleNamespace(tools=[SimpleNamespace(name='cc_call')])

        yield SimpleNamespace(initialize=initialize, list_tools=list_tools)

    mcp_mod = types.ModuleType('mcp')
    mcp_mod.ClientSession = session
    mcp_mod.StdioServerParameters = lambda **kw: SimpleNamespace(**kw)
    mcp_client_mod = types.ModuleType('mcp.client')
    mcp_stdio_mod = types.ModuleType('mcp.client.stdio')
    mcp_stdio_mod.stdio_client = transport
    monkeypatch.setitem(sys.modules, 'mcp', mcp_mod)
    monkeypatch.setitem(sys.modules, 'mcp.client', mcp_client_mod)
    monkeypatch.setitem(sys.modules, 'mcp.client.stdio', mcp_stdio_mod)
    if 'jiuwenswarm.factory.deep_agent_runtime' not in sys.modules:
        dar_stub = types.ModuleType('jiuwenswarm.factory.deep_agent_runtime')
        dar_stub.SCHEDULER_HARD_BUDGET = 24
        dar_stub.DEFAULT_MAX_TOOL_OUTPUT_BYTES = 8192
        monkeypatch.setitem(sys.modules, 'jiuwenswarm.factory.deep_agent_runtime', dar_stub)

    responses = iter([
        {
            'result_type': 'error',
            'output': agent_runtime.ITERATIONS_EXHAUSTED,
            'usage': {'prompt_tokens': 1000, 'completion_tokens': 50, 'total_tokens': 1050},
        },
        {
            'result_type': 'answer',
            'output': 'Checks submitted',
            'usage': {'prompt_tokens': 400, 'completion_tokens': 20, 'total_tokens': 420},
        },
    ])

    async def invoke_seq(*_a, **_kw):
        return next(responses)

    async def dirty_true(_checkout):
        return True

    monkeypatch.setattr(agent_runtime, '_invoke_agent', invoke_seq)
    monkeypatch.setattr(agent_runtime, '_has_working_diff', dirty_true)
    query = json.dumps(dict(
        node_id='patch',
        checkout=str(tmp_path),
        node=dict(
            objective='Diff lane',
            final_contract='final-pin',
            outputs=[{'name': 'change', 'kind': 'diff'}],
            capsule_checks=[],
            verifier={'review': False},
        ),
    ))
    events = asyncio.Queue()
    req = SimpleNamespace(params={'query': query}, request_id='req-merge')
    asyncio.run(agent_runtime._run(req, mcp_path, 'actor', events, ('key', 'https://example.invalid', 'actor')))
    assert events.get_nowait()['event_type'] == 'factory.actor_handoff'
    final_ev = events.get_nowait()
    assert final_ev['event_type'] == 'chat.final'
    assert final_ev['usage'] == {'prompt_tokens': 1400, 'completion_tokens': 70, 'total_tokens': 1470}


def test_node_worker_preserves_backwards_compatible_minimal_caller(tmp_path, monkeypatch):
    monkeypatch.setenv('FACTORY_AGENT_OPENAI_BASE_URL', 'https://model.invalid/v1')
    monkeypatch.setenv('FACTORY_ACTOR_MODEL', 'actor-fixture')
    checkout = tmp_path / 'wt'
    checkout.mkdir()
    captured = []

    async def capture_stream(request, _config, *, role):
        captured.append(json.loads(request.params['query']))
        yield dict(event_type='chat.final', content='ok')

    monkeypatch.setattr(agent_runtime, 'runtime_stream', capture_stream)
    with Store(tmp_path / 'home') as store:
        store.create_task(dict(task_id='min', objective='inspect the source', allowed_effects=['process.exec']))
        err = asyncio.run(node_worker._run(dict(
            home=tmp_path / 'home', task_id='min', node_id='inspect', cwd=checkout,
            query=json.dumps(dict(node_id='inspect', evidence_cursor=7)), turn=2, session_id='min-1',
            grants=['process.exec'],
        )))
        assert err is None
        assert captured[0]['objective'] == 'inspect the source'
        assert captured[0]['instructions']
        assert captured[0]['workspace'] == str(checkout.resolve())


def test_run_replans_crash_recovery_after_operator_revise_and_unrelated_pause_preserved(tmp_path, monkeypatch):
    store, _v1_sha, v2_sha = _setup_replan_task(tmp_path, 'replcrash')
    with store:
        ev = store.append_observation('replcrash', dict(kind='observation', values={'why': 'need audit'}))
        turn = scheduler.issue_turn(store, 'replcrash', 'inspect', 1, deadline_s=120)
        req = scheduler_actions.request_replan(
            store, 'replcrash', 'inspect', 'Add audit step', [ev['obs_id']], turn=turn['token'],
        )
        assert req['admitted']
        scheduler.close_turn(store, 'replcrash', turn['turn_id'], 0)

        # Simulate crash right after operator_revise committed, BEFORE REPLAN_DONE_KIND was written!
        taskgraph.operator_revise(
            store, 'replcrash', f'replan: Add audit step [request={req["request_id"]}]', contract_revision='rev2',
        )
        planner_calls = []
        monkeypatch.setattr(
            scheduler_actions, '_replanner',
            lambda: lambda *_a, **_kw: planner_calls.append(1) or {'contract_revision': 'rev2'},
        )
        recovered = scheduler_actions.run_replans(store, 'replcrash')
        assert planner_calls == [], 'Crash recovery must NOT dispatch Planner a second time'
        assert len(recovered) == 1 and recovered[0]['outcome'] == 'revised'
        assert store.read('replcrash', 'release-contract:' + v2_sha)['sha256'] == v2_sha
        assert run_pause.current(store, 'replcrash') is None

    # Unrelated newer pause is preserved when replan admits
    store2, _, _ = _setup_replan_task(tmp_path / 'other', 'replother')
    with store2:
        ev2 = store2.append_observation('replother', dict(kind='observation', values={'why': 'need audit'}))
        req2 = scheduler_actions.request_replan(store2, 'replother', 'inspect', 'Add audit', [ev2['obs_id']])
        assert req2['admitted']
        # Replace pause with a different unrelated pause reason
        run_pause.resume(store2, 'replother', 'clear replan pause', by='operator')
        run_pause.pause(store2, 'replother', 'Unrelated maintenance window pause', by='scheduler-agent')
        monkeypatch.setattr(
            scheduler_actions, '_replanner',
            lambda: lambda *_a, **_kw: {'contract_revision': 'rev2'},
        )
        done = scheduler_actions.run_replans(store2, 'replother')
        assert len(done) == 1 and done[0]['outcome'] == 'revised'
        paused = run_pause.current(store2, 'replother')
        assert paused is not None and 'Unrelated maintenance window' in paused['reason']


def test_run_replans_holds_open_unclosed_turn_and_preserves_operator_pause(tmp_path, monkeypatch):
    store, _v1_sha, _v2_sha = _setup_replan_task(tmp_path, 'replopen')
    with store:
        run_pause.pause(store, 'replopen', 'Operator pause in force', by='operator')
        ev = store.append_observation('replopen', dict(kind='observation', values={'why': 'open turn'}))
        turn = scheduler.issue_turn(store, 'replopen', 'inspect', 1, deadline_s=120)
        req = scheduler_actions.request_replan(
            store, 'replopen', 'inspect', 'Open turn replan', [ev['obs_id']], turn=turn['token'],
        )
        assert req['admitted']
        # Note: turn intentionally NOT closed!
        planner_calls = []
        monkeypatch.setattr(
            scheduler_actions, '_replanner',
            lambda: lambda *_a, **_kw: planner_calls.append(1) or {'contract_revision': 'rev2'},
        )
        out = scheduler_actions.run_replans(store, 'replopen')
        assert planner_calls == []
        assert len(out) == 1 and out[0]['outcome'] == 'held'
        paused = run_pause.current(store, 'replopen')
        assert paused is not None and paused['by'] == 'operator'
