"""Regression & boundary tests for Issue #594:
Non-blocking M2 RSI boundary, single-CC + multi-CC SQLite scorecard attribution,
non-fatal post-Lab scorecard bookkeeping, and rsi_cc_requests write guard.
"""
from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import pytest

from jiuwenswarm.ccv2.ccv2 import Host
from jiuwenswarm.factory import (
    cc_scorecard,
    gui_wave_executor,
    plan_catalog,
    planner_versions,
    rsi_cc_requests,
    scheduler,
)
from jiuwenswarm.factory.store import Store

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

        from jiuwenswarm.factory import final_binding, node_check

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


def test_594_multi_cc_combine_cdr_wave_persists_per_lane_sqlite_findings_and_nominations(
    tmp_path: Path, monkeypatch
):
    """#594 negative control: a 2-CC combine_cdr wave attributes per-lane verified CCs from
    cdr-composed-manifest.json + each lane's frozen_binding and persists findings & rsi_nominations
    strictly into factory.sqlite (zero reliance on sidecar JSON files).
    """
    spec = dict(campaign_id='crun-594abcdef012', iteration=1, target_profile=TARGET)
    wave = tmp_path / gui_wave_executor.wave_id(spec['campaign_id'], 1)
    home = gui_wave_executor._campaign_home(wave, spec)
    wave.mkdir(parents=True)

    cc_host = Host(home / 'ccstore')
    rel_a = cc_host.prepare(plan_catalog.CCS / 'cuda_op_timer')
    rel_b = cc_host.prepare(plan_catalog.CCS / 'cuda_decode_optimizer')
    cc_a = cc_host.release(rel_a)[0]['id']
    cc_b = cc_host.release(rel_b)[0]['id']
    assert cc_a != cc_b

    tree_both = '1' * 40
    tree_a_only = '2' * 40
    manifest = {
        'sources': {
            'src-both': {'ok': True, 'tree': tree_both},
            'src-a': {'ok': True, 'tree': tree_a_only},
        },
        'deliveries': [
            {
                'combo_id': 'combo-both',
                'source_key': 'src-both',
                'choices': {'C_integrate_a': 'integrate_a', 'C_integrate_b': 'integrate_b', 'R_runtime': 'stock'},
            },
            {
                'combo_id': 'combo-a',
                'source_key': 'src-a',
                'choices': {'C_integrate_a': 'integrate_a', 'C_integrate_b': 'stock', 'R_runtime': 'stock'},
            },
        ],
    }

    with Store(home) as store:
        task = dict(task_id='t-cdr', objective='Multi-CC combine_cdr scorecard attribution')
        store.create_task(task)
        manifest_path = tmp_path / 'cdr-composed-manifest.json'
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        scheduler.host_record(
            store,
            't-cdr',
            'direct_combine_cdr',
            {'node_id': 'combine_cdr', 'manifest_path': str(manifest_path)},
            by='controller',
            module='test',
            limitations='Test combine_cdr manifest record.',
        )
        nodes = [
            {'node_id': 'integrate_a', 'kind': 'integrate', 'depends_on': []},
            {'node_id': 'integrate_b', 'kind': 'integrate', 'depends_on': []},
            {'node_id': 'combine_cdr', 'kind': 'merge', 'depends_on': ['integrate_a', 'integrate_b']},
            {'node_id': 'deliver_wave', 'kind': 'deliver', 'depends_on': ['combine_cdr']},
        ]

        from jiuwenswarm.factory import final_binding, node_check

        monkeypatch.setattr(node_check, 'accepted_groups', lambda s, tid, n, kind=None: (
            [('change', {'obs_id': f"obs-{n['node_id']}"})]
            if n['node_id'] in {'integrate_a', 'integrate_b'} and kind == 'diff'
            else []
        ))
        monkeypatch.setattr(node_check, 'effective_spec', lambda t, n: {
            'ccs': [
                {'cc': cc_a if n['node_id'] == 'integrate_a' else cc_b, 'outputs': ['change']},
                {'cc': 'factory.source_workbench', 'outputs': ['change']},
            ]
        })
        monkeypatch.setattr(final_binding, 'frozen_binding', lambda s, tid, nid: {
            'releases': {
                (cc_a if nid == 'integrate_a' else cc_b): {'release': rel_a if nid == 'integrate_a' else rel_b},
                'factory.source_workbench': {'release': 'f' * 64},
            }
        })

        # 2-lane composed combo resolves BOTH CCs; single-lane combo resolves ONLY lane A.
        owners_both = gui_wave_executor._scorecard_owners(
            store, task, nodes, nodes[3], source_head_tree=tree_both,
        )
        assert {(o['cc_id'], o['release'], o['node_id']) for o in owners_both} == {
            (cc_a, rel_a, 'integrate_a'),
            (cc_b, rel_b, 'integrate_b'),
        }
        owners_a = gui_wave_executor._scorecard_owners(
            store, task, nodes, nodes[3], source_head_tree=tree_a_only,
        )
        assert [(o['cc_id'], o['release'], o['node_id']) for o in owners_a] == [(cc_a, rel_a, 'integrate_a')]

    # Wave 1: certified passing 2-CC combo persists BOTH CC receipts into factory.sqlite.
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

    # Waves 2..4: repeated build failures nominate BOTH CCs in factory.sqlite (no sidecar reads).
    for iteration in range(2, 5):
        failed_wave = tmp_path / gui_wave_executor.wave_id(spec['campaign_id'], iteration)
        failed_wave.mkdir()
        wave_spec = spec | {'iteration': iteration}
        cand_id = f'combo-fail-{iteration}'
        lane = dict(id=cand_id, cc_scorecard_owners=owners_both)
        failed_row = dict(id=cand_id, status='build_failed')
        gui_wave_executor._update_cc_scorecard(
            failed_wave, wave_spec, [lane], [failed_row],
            diagnostic=True, board={'results': [failed_row]},
        )

    with Store(home) as store:
        nom_rows = [
            json.loads(raw)
            for (raw,) in store._db.execute(
                'SELECT "values" FROM observations WHERE task_id=? AND kind=?',
                ('t-cdr', cc_scorecard.NOMINATION),
            )
        ]
        assert {(row['cc'], row['parent_release']) for row in nom_rows} == {(cc_a, rel_a), (cc_b, rel_b)}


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


def test_594_planner_versions_default_builtin_zero_bwrap_when_unset(monkeypatch):
    """#594 boundary check: when FACTORY_PLANNER_RELEASES is unset (the live E2E host default),
    planner_versions.head(None) returns (0, 'builtin') with zero bwrap subprocess invocations,
    while host_revision() remains intact for isolated RSI trials.
    """
    monkeypatch.delenv('FACTORY_PLANNER_RELEASES', raising=False)

    def _forbid_bwrap(cmd, *args, **kwargs):
        if cmd and 'bwrap' in str(cmd[0]):
            raise AssertionError('bwrap must not be invoked when FACTORY_PLANNER_RELEASES is unset')
        raise AssertionError(f'Unexpected subprocess call: {cmd}')

    monkeypatch.setattr(subprocess, 'run', _forbid_bwrap)
    assert planner_versions.registry() is None
    assert planner_versions.head(planner_versions.registry()) == (0, planner_versions.BUILTIN)
    assert planner_versions.pinned(planner_versions.BUILTIN) is None
    assert len(planner_versions.host_revision()) == 64


def test_594_rsi_cc_requests_cli_refuses_read_only_and_active_e2e_homes(tmp_path: Path, monkeypatch):
    """#594 boundary check: rsi_cc_requests CLI refuses writing rsi-cc:* observations into a
    read-only or active E2E-owned Factory home unless targeting an explicit RSI staging workspace.
    """
    # 1. Read-only marker refused.
    ro_home = tmp_path / 'ro-home'
    ro_home.mkdir()
    (ro_home / '.read_only').write_text('1', encoding='utf-8')
    with pytest.raises(SystemExit) as exc_ro:
        rsi_cc_requests.main([str(ro_home), 't1', 'n1'])
    assert exc_ro.value.code == 2

    # 2. Active E2E campaign home (crun-* task in factory.sqlite) refused.
    e2e_home = tmp_path / 'e2e-home'
    with Store(e2e_home) as store:
        store.create_task(dict(task_id='crun-live123456', objective='Active E2E campaign'))
        store.create_task(dict(task_id='t1', objective='Live E2E task'))
    with pytest.raises(SystemExit) as exc_e2e:
        rsi_cc_requests.main([str(e2e_home), 't1', 'n1'])
    assert exc_e2e.value.code == 2

    # 3. Active E2E campaign.json next to factory/ home refused.
    camp_root = tmp_path / 'crun-active'
    camp_home = camp_root / 'factory'
    camp_home.mkdir(parents=True)
    (camp_root / 'campaign.json').write_text(json.dumps({'status': 'running'}), encoding='utf-8')
    with pytest.raises(SystemExit) as exc_camp:
        rsi_cc_requests.main([str(camp_home), 't1', 'n1'])
    assert exc_camp.value.code == 2

    # 4. Explicit --rsi-staging workspace passes the home guard cleanly.
    staging_home = tmp_path / 'rsi-staging-home'
    staging_home.mkdir()
    (staging_home / '.e2e_active').write_text('1', encoding='utf-8')
    rsi_cc_requests._guard_rsi_write_home(staging_home, task_id='t1', rsi_staging=True)
    (staging_home / '.rsi_staging').write_text('1', encoding='utf-8')
    rsi_cc_requests._guard_rsi_write_home(staging_home, task_id='t1', rsi_staging=False)
