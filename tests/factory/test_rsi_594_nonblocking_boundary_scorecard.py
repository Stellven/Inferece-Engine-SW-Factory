"""Regression & boundary tests for Issue #594:
Non-blocking M3 Spark RSI read-only boundary, single-CC + multi-CC SQLite scorecard attribution,
non-fatal post-Lab scorecard bookkeeping, and ScopedStore write guard.
"""
from __future__ import annotations

import copy
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from jiuwenswarm.ccv2.ccv2 import Host
from jiuwenswarm.factory import (
    ai_planner,
    cc_scorecard,
    final_binding,
    gui_wave_executor,
    node_check,
    node_contract,
    plan_catalog,
    plan_compile,
    plan_select,
    scheduler,
    scheduler_direct,
    scheduler_handoff,
    taskgraph,
)
from jiuwenswarm.factory.cockpit_adapters import SparkRsiBridgeAdapter
from jiuwenswarm.factory.spark_rsi.blackboard import BlackboardProjector
from jiuwenswarm.factory.store import ScopedStore, Store

TARGET = 'bluezone-sm89'


def _pair(rate: float) -> list[dict]:
    return [
        dict(
            gpu=gpu,
            parity=True,
            gpu_seconds=75,
            decode_tok_s=rate,
            vram_peak_mib=10,
            ttft_p95_ms=12,
            itl_p95_ms=4,
        )
        for gpu in ('left', 'right')
    ]


def _good_row(row_id: str, rate: float, role: str = 'candidate') -> dict:
    return dict(
        id=row_id,
        role=role,
        quant='Q4_K_M',
        stage1_ok=True,
        parity=True,
        decode_tok_s=rate,
        gpu_results=dict(tier1=_pair(rate), tier2=_pair(rate)),
    )


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()


def _init_git_base_and_two_lane_worktrees(root: Path) -> tuple[Path, str, Path, str, Path, str]:
    """Create a real base repo + 2 disjoint-file lane worktrees for zero-mock combine_cdr."""
    base = root / 'base_repo'
    base.mkdir(parents=True, exist_ok=True)
    _git(base, 'init', '-q')
    _git(base, 'config', 'user.email', 'test@example.invalid')
    _git(base, 'config', 'user.name', 'Test')
    (base / 'lane_a.cu').write_text('int lane_a() { return 1; }\n', encoding='utf-8')
    (base / 'lane_b.cu').write_text('int lane_b() { return 1; }\n', encoding='utf-8')
    _git(base, 'add', 'lane_a.cu', 'lane_b.cu')
    _git(base, 'commit', '-q', '-m', 'base')
    base_commit = _git(base, 'rev-parse', 'HEAD')

    wt_a = root / 'wt_a'
    _git(base, 'worktree', 'add', '-q', '--detach', str(wt_a), base_commit)
    (wt_a / 'lane_a.cu').write_text('int lane_a() { return 10; }\n', encoding='utf-8')
    _git(wt_a, 'add', 'lane_a.cu')
    _git(wt_a, 'commit', '-q', '-m', 'opt_a')
    tree_a = _git(wt_a, 'rev-parse', 'HEAD^{tree}')

    wt_b = root / 'wt_b'
    _git(base, 'worktree', 'add', '-q', '--detach', str(wt_b), base_commit)
    (wt_b / 'lane_b.cu').write_text('int lane_b() { return 20; }\n', encoding='utf-8')
    _git(wt_b, 'add', 'lane_b.cu')
    _git(wt_b, 'commit', '-q', '-m', 'opt_b')
    tree_b = _git(wt_b, 'rev-parse', 'HEAD^{tree}')
    return base, base_commit, wt_a, tree_a, wt_b, tree_b


def _record_real_diff_accept(store: Store, task: dict, node: dict, checkout: Path, base_commit: str, head_tree: str) -> list[str]:
    """Record real accepted node_check observations for every verifier entry on a diff output."""
    task_id = task['task_id']
    spec = node_check.effective_spec(task, node)
    obs_ids = []
    for entry in node_check.tool_entries(spec):
        if entry.get('kind') != 'diff':
            continue
        obs = store.append_observation(
            task_id,
            dict(
                kind=node_check.RESULT_KIND,
                host_run=node_check.ORIGIN,
                values=dict(
                    node_id=node['node_id'],
                    final_contract=node['final_contract'],
                    generation=node['checks_after'],
                    output=entry['name'],
                    output_kind='diff',
                    tool=entry.get('verifier'),
                    stage=entry.get('stage') or 'native CC execution',
                    passed=True,
                    subject={'checkout': str(checkout), 'base_commit': base_commit, 'head_tree': head_tree},
                    output_digest=head_tree + '0' * 24,
                ),
                limitations='Accepted diff check in zero-mock #594 test.',
            ),
        )
        obs_ids.append(obs['obs_id'])
    assert obs_ids, f'Expected diff tool entries on {node["node_id"]}'
    return obs_ids


def test_594_single_cc_co_checked_with_source_workbench_resolves_owner(tmp_path: Path, monkeypatch):
    """#594 negative control: plan_compile binds both <builder_cc>.verify and
    factory.source_workbench.verify_change on writable diffs; _scorecard_owner must exclude
    infrastructure verifier factory.source_workbench instead of silently returning None.
    """
    home = tmp_path / 'factory'
    rel_a = 'a' * 64
    rel_wb = 'b' * 64
    with Store(home) as store:
        task = dict(task_id='t-single', objective='Single-CC wave co-checked with source_workbench')
        store.create_task(task)
        nodes = [
            {'node_id': 'integrate_a', 'kind': 'integrate', 'depends_on': []},
            {'node_id': 'deliver', 'kind': 'deliver', 'depends_on': ['integrate_a']},
        ]

        monkeypatch.setattr(node_check, 'accepted_groups', lambda s, tid, n, kind=None: (
            [('change', {'obs_id': 'obs-1'})] if n['node_id'] == 'integrate_a' and kind == 'diff' else []
        ))
        monkeypatch.setattr(node_check, 'effective_spec', lambda t, n: {
            'ccs': [
                {'cc': 'kernel.cuda_decode_optimizer', 'outputs': ['change']},
                {'cc': 'factory.source_workbench', 'outputs': ['change']},
            ]
        })
        monkeypatch.setattr(final_binding, 'frozen_binding', lambda s, tid, nid: {
            'releases': {
                'kernel.cuda_decode_optimizer': {'release': rel_a},
                'factory.source_workbench': {'release': rel_wb},
            }
        })

        owner = gui_wave_executor._scorecard_owner(store, task, nodes, nodes[1])
        assert owner == dict(
            cc_id='kernel.cuda_decode_optimizer',
            release=rel_a,
            node_id='integrate_a',
            task_id='t-single',
            home=home,
        )

        # Negative control: diff checked ONLY by infrastructure verifier factory.source_workbench
        # still has no domain optimization CC owner and must return None.
        monkeypatch.setattr(node_check, 'effective_spec', lambda t, n: {
            'ccs': [{'cc': 'factory.source_workbench', 'outputs': ['change']}]
        })
        assert gui_wave_executor._scorecard_owner(store, task, nodes, nodes[1]) is None


def test_594_zero_mock_combine_cdr_wave_attribution_stock_runtime_isolation_and_sqlite(tmp_path: Path, monkeypatch):
    """#594 zero-mock integration test (real seed_plan + scheduler.finalize + final_binding.freeze_binding
    + real NodeChecks with real co-bound factory.source_workbench + real host-direct try_direct_combine_cdr,
    ZERO mocks on accepted_groups, effective_spec, or frozen_binding):
    1. Host-direct combine_cdr (frozen_binding=None, scheduler.select_cdr_wave bound, real
       node_check.accepted_groups returning [('combined', ...)]) traverses upstream integrate_*
       lanes cleanly instead of returning [].
    2. 2-lane composed combo resolves BOTH verified code CCs (never factory.source_workbench or
       scheduler.select_cdr_wave).
    3. 1-lane combo resolves ONLY lane A.
    4. stock + runtime flag combo (all C-slots='stock') returns [] (never falls through to code CCs).
    5. Unowned sibling lane does NOT poison a 1-lane combo that excludes it.
    6. Findings, receipts, and rsi_nominations persist strictly into factory.sqlite.
    """
    from test_node_check_binding import THING, VERIFY
    from test_node_kit_fixtures import RoleReviewer, classify_capsule, judge_candidate

    spec = dict(campaign_id='crun-594abcdef012', iteration=1, target_profile=TARGET)
    wave = tmp_path / gui_wave_executor.wave_id(spec['campaign_id'], 1)
    home = gui_wave_executor._campaign_home(wave, spec)
    wave.mkdir(parents=True)

    # Install two real local diff-builder capsules alongside real builtin capsules (source_workbench,
    # cdr_wave_selector, lab_manager) in one unified ccs_root for zero-mock scheduler + NodeChecks.
    import shutil
    from jiuwenswarm.factory import scheduler_brief

    local_ccs = tmp_path / 'local-ccs'
    cc_a, cc_b = 'test.lane_alpha', 'test.lane_beta'
    for folder_name, cc_id in (('lane_alpha', cc_a), ('lane_beta', cc_b)):
        folder = local_ccs / folder_name
        folder.mkdir(parents=True)
        (folder / 'cc.yaml').write_text(THING.replace('test.build_thing', cc_id), encoding='utf-8')
        (folder / 'run.py').write_text(VERIFY, encoding='utf-8')
        (folder / 'METHOD.md').write_text(f'Implement {cc_id}', encoding='utf-8')
        classify_capsule(folder)
    for builtin_dir in ('source_workbench', 'cdr_wave_selector', 'lab_manager'):
        shutil.copytree(plan_catalog.CCS / builtin_dir, local_ccs / builtin_dir)

    orig_capsule_folder = node_check.capsule_folder
    monkeypatch.setattr(
        node_check,
        'capsule_folder',
        lambda cc, roots=None: orig_capsule_folder(cc, [local_ccs] if roots is None else roots),
    )
    monkeypatch.setattr(scheduler_brief, 'ccs_root', lambda: local_ccs)
    monkeypatch.setenv('FACTORY_HOME', str(home))
    monkeypatch.setenv('PYTHONPATH', str(Path(__file__).resolve().parents[2]))

    from jiuwenswarm.factory import parallel as _parallel

    ws_root = home / 'agent-workspace'
    ws_root.mkdir(parents=True, exist_ok=True)
    base_repo = ws_root / 'base_repo'
    base_repo.mkdir(parents=True, exist_ok=True)
    _git(base_repo, 'init', '-q')
    _git(base_repo, 'config', 'user.email', 'test@example.invalid')
    _git(base_repo, 'config', 'user.name', 'Test')
    (base_repo / 'lane_a.cu').write_text('int lane_a() { return 1; }\n', encoding='utf-8')
    (base_repo / 'lane_b.cu').write_text('int lane_b() { return 1; }\n', encoding='utf-8')
    _git(base_repo, 'add', 'lane_a.cu', 'lane_b.cu')
    _git(base_repo, 'commit', '-q', '-m', 'base')
    base_commit = _git(base_repo, 'rev-parse', 'HEAD')

    def _lane_contract(nid: str, cc_id: str) -> dict:
        return {
            'node_id': nid,
            'stage': 'preliminary',
            'kind': 'integrate',
            'objective': f'Implement optimization via {cc_id}.',
            'predecessors': [],
            'inputs': [{'name': 'source', 'from': 'task:source'}],
            'outputs': [{'name': 'change', 'kind': 'diff', 'criteria': [f'Verified by {cc_id}.']}],
            'verifier': {'review': False},
            'ccs': [
                {
                    'cc': cc_id,
                    'outputs': ['change'],
                    'checker': {'tools': [{'tool': f'{cc_id}.verify', 'outputs': ['change'], 'stage': 'native CC execution'}]},
                },
                {
                    'cc': 'factory.source_workbench',
                    'outputs': ['change'],
                    'checker': {'tools': [{'tool': 'factory.source_workbench.verify_change', 'outputs': ['change'], 'stage': 'native CC execution'}]},
                },
            ],
            'requirement_ids': ['O1'],
            'evidence_obligations': [],
            'hands_to': 'combine_cdr',
        }

    compiled_doc = {
        'format': 'factory.node-contracts/2',
        'nodes': [
            _lane_contract('integrate_a', cc_a),
            _lane_contract('integrate_b', cc_b),
            {
                'node_id': 'combine_cdr',
                'stage': 'preliminary',
                'kind': 'integrate',
                'objective': 'Host-direct CDR matrix composition across lane A and lane B.',
                'predecessors': ['integrate_a', 'integrate_b'],
                'inputs': [
                    {'name': 'change_a', 'from': 'integrate_a.change'},
                    {'name': 'change_b', 'from': 'integrate_b.change'},
                ],
                'outputs': [{'name': 'combined', 'kind': 'diff', 'criteria': ['Composed matrix manifest.']}],
                'verifier': {'review': False},
                'work': {'capability': 'scheduler.select_cdr_wave.select_wave'},
                'ccs': [{'cc': 'scheduler.select_cdr_wave', 'outputs': ['combined'], 'checker': {'tools': []}}],
                'requirement_ids': ['O1'],
                'evidence_obligations': [],
                'hands_to': 'deliver_wave',
            },
            {
                'node_id': 'deliver_wave',
                'stage': 'preliminary',
                'kind': 'deliver',
                'objective': 'Deliver composed wave candidates to Lab.',
                'predecessors': ['combine_cdr'],
                'inputs': [{'name': 'combined', 'from': 'combine_cdr.combined'}],
                'outputs': [{'name': 'lab_request', 'kind': 'lab_request', 'criteria': ['Delivered to Lab.']}],
                'verifier': {'review': False},
                'ccs': [{'cc': 'factory.lab_manager', 'outputs': ['lab_request'], 'checker': {'tools': []}}],
                'requirement_ids': ['O1'],
                'evidence_obligations': [],
                'hands_to': 'lab_manager',
            },
        ],
    }
    assert node_contract.problems(compiled_doc) == []

    contract_file = tmp_path / 'contract-594-cdr.json'
    contract_file.write_text(json.dumps({
        'contract_id': 'c-594-cdr',
        'version': 1,
        'tolerance': 'byte-identical stdout',
        'extensions': {node_contract.EXTENSION: compiled_doc},
    }), encoding='utf-8')

    with Store(home) as store:
        task = {
            'task_id': 't-cdr',
            'objective': 'Zero-mock combine_cdr scorecard attribution',
            'contract_id': str(contract_file),
            'constraints': {
                'local_commits': True,
                'dimension_shape': {'C': 4, 'D': 1, 'R': 2},
                'parallel': {'max_nodes': 2, 'worktrees': True},
            },
            'allowed_effects': ['workspace.read', 'workspace.write', 'process.exec'],
            'target': TARGET,
            'budget': {'max_steps': 20},
            'source': {'subpath': 'base_repo', 'pre_integration_commit': base_commit},
        }
        store.create_task(task)
        taskgraph.seed_plan(store, task)
        store.advance_decision('t-cdr', 0, {'hypothesis': 'complete_lanes'})

        checks = node_check.NodeChecks(store, reviewer=RoleReviewer(), ccs_roots=[local_ccs, plan_catalog.CCS])
        for nid, fname, new_code in (
            ('integrate_a', 'lane_a.cu', 'int lane_a() { return 10; }\n'),
            ('integrate_b', 'lane_b.cu', 'int lane_b() { return 20; }\n'),
        ):
            final = scheduler.finalize_brief(store, 't-cdr', nid)['draft_final']
            fin = scheduler.finalize(store, 't-cdr', nid, final, f'Finalize {nid}')
            assert fin['admitted'], fin
            binding = final_binding.freeze_binding(store, 't-cdr', nid, ccs_roots=[local_ccs, plan_catalog.CCS])
            assert 'factory.source_workbench' in binding['releases']
            wt_info = _parallel.node_worktree(store, 't-cdr', nid, base_repo, base_commit)
            wt = Path(wt_info[0] if isinstance(wt_info, tuple) else wt_info)
            (wt / fname).write_text(new_code, encoding='utf-8')
            ev_ids, _ = judge_candidate(checks, 't-cdr', nid, {'change': {'checkout': str(wt)}})
            graph = taskgraph.plan_get(store, 't-cdr')
            taskgraph.plan_patch(
                store, 't-cdr',
                {'update': [{'node_id': nid, 'state': 'done', 'evidence_ids': ev_ids}]},
                graph['rev'], 1,
            )

        # Finalize combine_cdr (like controller.py does before execute_direct_node) WITHOUT calling
        # freeze_binding, then execute real host-direct try_direct_combine_cdr!
        final_cdr = scheduler.finalize_brief(store, 't-cdr', 'combine_cdr')['draft_final']
        fin_cdr = scheduler.finalize(store, 't-cdr', 'combine_cdr', final_cdr, 'Finalize combine_cdr')
        assert fin_cdr['admitted'], fin_cdr
        graph = taskgraph.plan_get(store, 't-cdr')
        combine_node = next(n for n in graph['nodes'] if n['node_id'] == 'combine_cdr')
        assert final_binding.frozen_binding(store, 't-cdr', 'combine_cdr') is None
        cdr_res = scheduler_direct.try_direct_combine_cdr(
            store,
            't-cdr',
            combine_node,
            wave_dir=tmp_path / 'cdr-wave',
            base_repo=base_repo,
            base_ref=base_commit,
            deliveries_budget=16,
            target_profile=TARGET,
        )
        assert cdr_res is not None and cdr_res['selected_count'] >= 4 and cdr_res.get('completed') is True
        manifest = json.loads(Path(cdr_res['manifest_path']).read_text(encoding='utf-8'))

        # Verify real node_check.accepted_groups returns [('combined', ...)] on host-direct combine_cdr
        # with frozen_binding=None (the exact production failure mode!).
        graph_after = taskgraph.plan_get(store, 't-cdr')
        all_nodes = graph_after['nodes']
        combine_done = next(n for n in all_nodes if n['node_id'] == 'combine_cdr')
        assert combine_done['state'] == 'done'
        assert final_binding.frozen_binding(store, 't-cdr', 'combine_cdr') is None
        assert [name for name, _ in node_check.accepted_groups(store, 't-cdr', combine_done, kind='diff')] == ['combined']

        # Identify real composed trees from manifest: 2-lane, 1-lane (A only), and stock+runtime!
        def _tree_for(want_a: str, want_b: str) -> str:
            for row in manifest['deliveries']:
                if 'composition_error' in row:
                    continue
                ch = row.get('choices') or {}
                if ch.get('C_integrate_a') == want_a and ch.get('C_integrate_b') == want_b:
                    return manifest['sources'][row['source_key']]['tree']
            raise AssertionError(f'No manifest combo for C_integrate_a={want_a}, C_integrate_b={want_b}')

        tree_both = _tree_for('integrate_a', 'integrate_b')
        tree_a_only = _tree_for('integrate_a', 'stock')
        tree_stock_rt = _tree_for('stock', 'stock')

        deliver_node = next(n for n in all_nodes if n['node_id'] == 'deliver_wave')
        task_row = store.get_task('t-cdr')

        bind_a = final_binding.frozen_binding(store, 't-cdr', 'integrate_a')
        bind_b = final_binding.frozen_binding(store, 't-cdr', 'integrate_b')
        rel_a = bind_a['releases'][cc_a]['release']
        rel_b = bind_b['releases'][cc_b]['release']

        # 1. 2-lane composed combo resolves BOTH verified code CCs (zero infra CCs).
        owners_both = gui_wave_executor._scorecard_owners(
            store, task_row, all_nodes, deliver_node, source_head_tree=tree_both,
        )
        assert {(o['cc_id'], o['release'], o['node_id']) for o in owners_both} == {
            (cc_a, rel_a, 'integrate_a'),
            (cc_b, rel_b, 'integrate_b'),
        }
        assert all(o['cc_id'] not in {'factory.source_workbench', 'scheduler.select_cdr_wave'} for o in owners_both)

        # 2. 1-lane combo resolves ONLY lane A.
        owners_a = gui_wave_executor._scorecard_owners(
            store, task_row, all_nodes, deliver_node, source_head_tree=tree_a_only,
        )
        assert [(o['cc_id'], o['release'], o['node_id']) for o in owners_a] == [(cc_a, rel_a, 'integrate_a')]

        # 3. Stock + runtime flag combo (all C-slots='stock') returns [] — never blames/credits code CCs!
        owners_stock = gui_wave_executor._scorecard_owners(
            store, task_row, all_nodes, deliver_node, source_head_tree=tree_stock_rt,
        )
        assert owners_stock == []

        # 4. Unowned sibling lane (integrate_b lacks frozen_binding) must NOT poison 1-lane combo-a,
        # while 2-lane combo-both (which uses unowned integrate_b) conservatively returns [].
        orig_frozen_binding = final_binding.frozen_binding
        with monkeypatch.context() as mp:
            mp.setattr(
                final_binding,
                'frozen_binding',
                lambda s, t, n, *a, **kw: None if n == 'integrate_b' else orig_frozen_binding(s, t, n, *a, **kw),
            )
            owners_a_isolated = gui_wave_executor._scorecard_owners(
                store, task_row, all_nodes, deliver_node, source_head_tree=tree_a_only,
            )
            assert [(o['cc_id'], o['release'], o['node_id']) for o in owners_a_isolated] == [(cc_a, rel_a, 'integrate_a')]
            assert gui_wave_executor._scorecard_owners(
                store, task_row, all_nodes, deliver_node, source_head_tree=tree_both,
            ) == []

    # 5. Wave 1 passing + Waves 2..4 failing persist per-lane receipts & rsi_nominations strictly in factory.sqlite.
    delivery = dict(id='combo-both', cc_scorecard_owners=owners_both, executable_sha256='a' * 64)
    board_rows = [_good_row('stock', 20.0, 'baseline'), _good_row('combo-both', 24.0)]
    handoff = dict(
        gpu_ids=['left', 'right'],
        vram_limit_mib=20,
        deliveries=[dict(combo_id='combo-both', executable_sha256='a' * 64)],
    )
    gui_wave_executor._update_cc_scorecard(
        wave, spec, [delivery], board_rows,
        certified=True, handoff=handoff, board={'results': board_rows},
    )

    with Store(home) as store:
        stored = cc_scorecard.stored_receipts(store, TARGET)
        assert {(r['cc_id'], r['release']) for r in stored} == {(cc_a, rel_a), (cc_b, rel_b)}
        certified = cc_scorecard.certified_receipts(store, TARGET, campaign_id=spec['campaign_id'])
        assert len(certified) == 2

    last_scorecard = None
    for iteration in range(2, 5):
        failed_wave = tmp_path / gui_wave_executor.wave_id(spec['campaign_id'], iteration)
        failed_wave.mkdir()
        wave_spec = spec | {'iteration': iteration}
        cand_id = f'combo-fail-{iteration}'
        lane = dict(id=cand_id, cc_scorecard_owners=owners_both)
        failed_row = dict(id=cand_id, status='build_failed')
        last_scorecard = gui_wave_executor._update_cc_scorecard(
            failed_wave, wave_spec, [lane], [failed_row],
            diagnostic=True, board={'results': [failed_row]},
        )

    assert last_scorecard is not None
    assert {(row['cc'], row['parent_release']) for row in last_scorecard['rsi_nominations']} == {
        (cc_a, rel_a),
        (cc_b, rel_b),
    }
    with Store(home) as store:
        finding_rows = [
            json.loads(raw)
            for (raw,) in store._db.execute(
                'SELECT "values" FROM observations WHERE task_id=? AND kind=?',
                ('t-cdr', 'cc_wave_finding'),
            )
        ]
        assert {(row['cc_id'], row['release']) for row in finding_rows} == {(cc_a, rel_a), (cc_b, rel_b)}


def test_594_safe_update_cc_scorecard_is_nonfatal_on_conflicting_finding(tmp_path: Path):
    """#594 negative control: a conflicting cc_wave_finding inside _update_cc_scorecard must NOT
    fail a completed Lab wave when invoked through _safe_update_cc_scorecard; instead it records
    a structured scorecard_warning observation in factory.sqlite and returns cleanly.
    """
    spec = dict(campaign_id='crun-594abcdef013', iteration=1, target_profile=TARGET)
    wave = tmp_path / gui_wave_executor.wave_id(spec['campaign_id'], 1)
    home = gui_wave_executor._campaign_home(wave, spec)
    wave.mkdir(parents=True)

    release = Host(home / 'ccstore').prepare(plan_catalog.CCS / 'cuda_op_timer')
    cc_id = Host(home / 'ccstore').release(release)[0]['id']
    with Store(home) as store:
        store.create_task(dict(task_id='t-conflict', objective='Seed conflicting CC finding'))
        store.append_observation(
            't-conflict',
            dict(
                obs_id='cc-wave-finding:cand-1',
                kind='cc_wave_finding',
                values={'corrupted': True},
                host_run=cc_scorecard.PROVENANCE,
                limitations='Seeded conflicting finding for negative control.',
            ),
        )

    owner = dict(home=home, task_id='t-conflict', node_id='integrate', cc_id=cc_id, release=release)
    delivery = dict(id='cand-1', cc_scorecard_owner=owner, executable_sha256='a' * 64)
    board_rows = [_good_row('stock', 20.0, 'baseline'), _good_row('cand-1', 25.0)]
    handoff = dict(
        gpu_ids=['left', 'right'],
        vram_limit_mib=20,
        deliveries=[dict(combo_id='cand-1', executable_sha256='a' * 64)],
    )

    # Direct call raises ValueError as before.
    with pytest.raises(ValueError, match='Conflicting CC wave finding'):
        gui_wave_executor._update_cc_scorecard(
            wave, spec, [delivery], board_rows,
            certified=True, handoff=handoff, board={'results': board_rows},
        )

    # Non-fatal wrapper catches it, returns structured warning, and records scorecard_warning in SQLite.
    warning = gui_wave_executor._safe_update_cc_scorecard(
        wave, spec, [delivery], board_rows,
        certified=True, handoff=handoff, board={'results': board_rows},
    )
    assert warning is not None
    assert warning['error_type'] == 'ValueError'
    assert 'Conflicting CC wave finding' in warning['reason']

    with Store(home) as store:
        warnings = [
            json.loads(raw)
            for (raw,) in store._db.execute(
                'SELECT "values" FROM observations WHERE task_id=? AND kind=?',
                (spec['campaign_id'], 'scorecard_warning'),
            )
        ]
        assert len(warnings) == 1
        assert warnings[0]['wave_id'] == wave.name
        assert 'Conflicting CC wave finding' in warnings[0]['reason']


def test_594_builtin_planner_compiler_zero_bwrap_and_rejects_external_pins(tmp_path: Path, monkeypatch):
    """#594 boundary check: Planner and Scheduler handoff run strictly through built-in
    plan_compile ('builtin') with zero bwrap subprocess invocations and reject non-builtin pins.
    """
    from jiuwenswarm.gateway.channel_manager.web import production_studio

    monkeypatch.delenv('FACTORY_PLANNER_RELEASES', raising=False)

    def _forbid_bwrap(cmd, *args, **kwargs):
        if cmd and 'bwrap' in str(cmd[0]):
            raise AssertionError('bwrap must not be invoked by built-in planner compiler')
        raise AssertionError(f'Unexpected subprocess call: {cmd}')

    monkeypatch.setattr(subprocess, 'run', _forbid_bwrap)
    assert ai_planner.BUILTIN_COMPILER_VERSION == 'builtin'
    assert production_studio.active_version({}) == 'builtin'

    with pytest.raises(ValueError, match='retired'):
        ai_planner.evaluate({}, {}, {}, {}, tmp_path, compiler_source=b'# external compiler')

    from fastapi import HTTPException
    from jiuwenswarm.gateway.channel_manager.web.factory_scheduler_http import FactorySchedulerService

    monkeypatch.setattr(production_studio, 'settings', lambda: {'socket': '/tmp/studio.sock'})
    sched_svc = FactorySchedulerService(tmp_path / 'sched-root', planner_root=tmp_path / 'plan-root')
    pid = 'plan-20261215T000000Z-abcdef'
    pdir = tmp_path / 'plan-root' / pid
    pdir.mkdir(parents=True)
    (pdir / 'graph.json').write_text(json.dumps({'compiler_version': 'a' * 64}), encoding='utf-8')
    (pdir / 'plan-record.json').write_text(json.dumps({'compiler_version': 'a' * 64}), encoding='utf-8')
    with pytest.raises(HTTPException) as exc_http:
        sched_svc.init_from_payload({'plan_id': pid})
    assert exc_http.value.status_code == 409


def test_594_spark_rsi_blackboard_readonly_boundary_and_scoped_store_guard(tmp_path: Path):
    """#594 boundary check: SparkRsiBridgeAdapter / BlackboardProjector strictly read factory.sqlite
    via ?mode=ro without mutating .campaigns or factory.sqlite, degrade cleanly on missing/corrupt DBs,
    and ScopedStore blocks untrusted rsi_* writes.
    """
    # 1. Cold/read-only directory creates zero SQLite files and returns degraded_offline cleanly.
    ro_home = tmp_path / 'ro-home'
    ro_home.mkdir()
    (ro_home / '.read_only').write_text('1', encoding='utf-8')
    st_cold = SparkRsiBridgeAdapter(spark_rsi_home=ro_home).get_status()
    assert st_cold['status'] == 'degraded_offline'
    assert not (ro_home / 'factory.sqlite').exists()

    # 2. Active Cockpit .campaigns/<crun-id>.json + factory.sqlite is read strictly read-only without mutation.
    waves_root = tmp_path / 'gui-waves'
    crun_id = 'crun-abcdef123456'
    cockpit_home = waves_root / crun_id / 'factory'
    with Store(cockpit_home) as store:
        store.create_task(dict(task_id=crun_id, objective='Active E2E campaign'))
    campaigns_dir = waves_root / '.campaigns'
    campaigns_dir.mkdir(parents=True)
    camp_file = campaigns_dir / f'{crun_id}.json'
    camp_bytes = json.dumps({'schema': 'factory.continuous-run/1', 'campaign_id': crun_id, 'status': 'running'}).encode('utf-8')
    camp_file.write_bytes(camp_bytes)
    db_mtime_before = (cockpit_home / 'factory.sqlite').stat().st_mtime_ns

    snap = BlackboardProjector(cockpit_home).project()
    assert snap.block2_lineage['nodes'] == []
    assert camp_file.read_bytes() == camp_bytes
    assert (cockpit_home / 'factory.sqlite').stat().st_mtime_ns == db_mtime_before

    # 3. Corrupt factory.sqlite fails gracefully inside BlackboardProjector without crashing Cockpit.
    corrupt_home = tmp_path / 'corrupt-home'
    corrupt_home.mkdir()
    (corrupt_home / 'factory.sqlite').write_bytes(b'not-a-sqlite-database')
    st_corrupt = SparkRsiBridgeAdapter(spark_rsi_home=corrupt_home).get_status()
    assert st_corrupt['status'] == 'degraded_offline'

    # 4. ScopedStore blocks cross-task writes and BlackboardProjector ignores untrusted actor rsi_* observations.
    from jiuwenswarm.factory.store import ScopeDenied

    scoped_home = tmp_path / 'scoped-home'
    with Store(scoped_home) as store:
        store.create_task(dict(task_id='t-scoped', objective='Scoped actor guard'))
        scoped = ScopedStore(store, 't-scoped', readable=set())
        with pytest.raises(ScopeDenied):
            scoped.append_observation('spark_rsi_control', {'kind': 'rsi_broadcast_cmd', 'values': {'cmd_type': 'HARD_STOP'}})
        with pytest.raises(ScopeDenied, match='reserved for the host'):
            scoped.append_observation('t-scoped', {'kind': 'rsi_broadcast_cmd', 'values': {'cmd_type': 'HARD_STOP'}})
        store.append_observation(
            't-scoped',
            {
                'kind': 'rsi_broadcast_cmd',
                'host_run': {'by': 'actor', 'module': 'untrusted.actor'},
                'values': {'cmd_seq': 1, 'idem_key': 'spoof-1', 'issuer': 'UI_COCKPIT_RSI_TAB', 'cmd_type': 'HARD_STOP', 'payload': {}},
            },
        )
    assert BlackboardProjector(scoped_home).project().block5_outbox['commands'] == []
