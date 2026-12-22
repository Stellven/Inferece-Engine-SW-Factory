"""Regression test for solo-arm 1-to-1 check ignoring all-arm target_requirement guards."""
from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CLI = REPO / 'system-ontology' / 'compiler' / 'intent_compile.py'
MUSE_TARGET = 'spec/muse-spark-open-on-dgx-spark/target'


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, '-B', str(CLI), *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        encoding='utf-8',
    )


def _dump_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')


def test_solo_arm_ignores_all_arm_target_guards_and_rejects_broken_activation(tmp_path: Path) -> None:
    work = tmp_path / 'solo-ok'
    text = (
        'Add two independent optional changes for Muse Spark Open NVFP4 on DGX Spark '
        'that can each be switched on alone or together (both default off) to reduce TTFT '
        'and explain misses while keeping off-mode parity, existing runtime recency-frequency '
        'eviction unchanged, and non-regression on memory, context, and quality: '
        '(1) optional startup preloading of top-frequency MoE experts from an offline ranking '
        'table into the GPU expert cache (residency-policy), and (2) optional per-layer expert '
        'cache miss-reason counters (telemetry). Measure reference, off, on, and each solo arm independently.'
    )
    g = _run_cli('ground', '--target', MUSE_TARGET, '--id', 'solo-ok', '--text', text, '--out-dir', str(work))
    assert g.returncode == 0, g.stderr

    all_arms = ['reference', 'off', 'on-residency-policy', 'on-telemetry', 'on']
    dec = {
        'schema': 'intent.decision/1',
        'request_id': 'solo-ok',
        'written_by': {'agent': 'test', 'instructions': 'test'},
        'objective': {
            'kind': 'change',
            'in_target_terms': {
                'requirements': ['c-ttft'],
                'aims_at': 'c-ttft',
                'relation': 'below_ref',
                'optional': True,
                'changes': [
                    {'part': 'residency-policy', 'form_added': 'a preloaded list'},
                    {'part': 'telemetry'},
                ],
            },
            'mechanism': 'mech/hot-expert-residency',
            'because': ['M1'],
        },
        'scope': {
            'means_bounded_by': 'U-allowed',
            'parts': [
                {
                    'node_type': 'residency-policy',
                    'role': 'changed',
                    'why': 'Add optional startup preloading, defaulting to "off".',
                    'change': {
                        'form_added': 'a preloaded list',
                        'takes': 'a ranking made offline',
                        'takes_from_need': 'N-ranking',
                        'owns_state': 'the ranking',
                    },
                    'stays': {
                        'forms': ['adjusted while running from use counts'],
                        'choices': ['how use counts age, so that recent use outweighs old use'],
                        'because_quote': 'existing runtime recency-frequency eviction unchanged',
                    },
                },
                {
                    'node_type': 'telemetry',
                    'role': 'changed',
                    'why': 'Add optional per-layer miss-reason counters, defaulting to "off".',
                    'stays': {
                        'choices': ['what is recorded by default and what on request'],
                        'because_quote': 'both default off',
                    },
                },
                {'node_type': 'expert-cache', 'role': 'relied_on', 'why': 'Holds MoE experts in fast memory.'},
                {'node_type': 'expert-source', 'role': 'relied_on', 'why': 'Supplies complete expert weight blocks.'},
                {'node_type': 'expert-fetch', 'role': 'relied_on', 'why': 'Transfers absent experts in order.'},
                {'node_type': 'expert-dispatch', 'role': 'relied_on', 'why': 'Plans selected experts and miss events.'},
                {'node_type': 'memory-planning', 'role': 'relied_on', 'why': 'Bounds unified memory capacity.'},
            ],
        },
        'arms': {
            'list': [
                {'id': 'reference', 'settings': 'Pinned base engine, prompt cache disabled, greedy seed 1234.'},
                {'id': 'off', 'settings': 'Patched engine; residency-policy and telemetry features both "off".'},
                {'id': 'on-residency-policy', 'settings': 'residency-policy startup preloading is "on"; other feature is "off".'},
                {'id': 'on-telemetry', 'settings': 'telemetry per-layer miss-reason counters are "on"; other feature is "off".'},
                {'id': 'on', 'settings': 'Patched engine; residency-policy and telemetry features both "on".'},
            ],
            'held_equal': ['DGX Spark, NVFP4 checkpoint, prompt cache disabled, greedy seed 1234.'],
            'recorded_settings': ['residency-policy: preloaded count', 'telemetry: miss-reason counter state'],
        },
        'obligations': [
            {'id': 'O1', 'form': 'provide', 'statement': 'Provide source change for both optional features.', 'from': {'origin': 'kind', 'item': 'SOURCE'}, 'deliverable': {'kind': 'source_change'}, 'judged_by': 'inspection', 'verdict': {'rule': 'Applies cleanly and passes unit tests.', 'instrument': 'git apply and tests'}},
            {'id': 'O2', 'form': 'provide', 'statement': 'Build patched engine.', 'from': {'origin': 'kind', 'item': 'BUILD'}, 'deliverable': {'kind': 'build'}, 'judged_by': 'inspection', 'verdict': {'rule': 'Builds and records build digest.', 'instrument': 'build probe'}, 'depends_on': ['O1']},
            {'id': 'O3', 'form': 'provide', 'statement': 'Collect per-arm evidence.', 'from': {'origin': 'kind', 'item': 'EVIDENCE'}, 'deliverable': {'kind': 'evidence', 'per_arm': True, 'verifies': ['c-mem', 'c-context', 'c-ttft', 'c-decode', 'c-peak', 'c-quality']}, 'arms': all_arms, 'judged_by': 'inspection', 'verdict': {'rule': 'Evidence covers all arms and metrics.', 'instrument': 'ontology validator'}, 'depends_on': ['O2', 'N-ranking']},
            {'id': 'O4', 'form': 'invariant', 'statement': 'Arm off matches reference output.', 'from': {'origin': 'kind', 'item': 'OPT-OFF'}, 'observe': 'greedy tokens', 'arms': ['off', 'reference'], 'level': 'within_ref_spread', 'judged_by': 'comparison', 'verdict': {'rule': 'Matches reference within spread.', 'instrument': 'token comparator'}, 'depends_on': ['O3']},
            {'id': 'O5', 'form': 'bound', 'statement': 'residency-policy startup preloading activates on on-residency-policy vs off.', 'from': {'origin': 'kind', 'item': 'OPT-ON', 'quote': 'optional startup preloading of top-frequency MoE experts from an offline ranking table into the GPU expert cache (residency-policy)'}, 'bound': {'relation': 'holds'}, 'observe': 'startup preloaded count', 'arms': ['on-residency-policy', 'on', 'off'], 'judged_by': 'comparison', 'verdict': {'rule': 'Non-zero preloaded experts vs zero.', 'instrument': 'startup counter'}, 'depends_on': ['O3', 'N-ranking']},
            {'id': 'O6', 'form': 'bound', 'statement': 'telemetry per-layer miss-reason counters emit on on-telemetry vs off.', 'from': {'origin': 'kind', 'item': 'OPT-ON', 'quote': 'optional per-layer expert cache miss-reason counters (telemetry)'}, 'bound': {'relation': 'holds'}, 'observe': 'per-layer counter output', 'arms': ['on-telemetry', 'on', 'off'], 'judged_by': 'comparison', 'verdict': {'rule': 'Counters emitted vs absent.', 'instrument': 'counter log'}, 'depends_on': ['O3']},
            {'id': 'O7', 'form': 'bound', 'statement': 'Reduce TTFT below reference on on-residency-policy and on.', 'from': {'origin': 'target_requirement', 'requirement': 'c-ttft', 'as': 'aim', 'quote': 'reduce TTFT'}, 'bound': {'relation': 'below_ref', 'basis': 'relative_to_ref', 'quantity': 'ttft', 'against': 'reference'}, 'observe': 'TTFT', 'arms': ['on-residency-policy', 'on', 'reference'], 'judged_by': 'measurement', 'verdict': {'rule': 'TTFT below reference beyond spread.', 'instrument': 'external timer'}, 'depends_on': ['O3']},
            {'id': 'O8', 'form': 'bound', 'statement': 'All active arms off, on-residency-policy, on-telemetry, on do not regress TTFT.', 'from': {'origin': 'target_requirement', 'requirement': 'c-ttft', 'as': 'guard', 'quote': 'Measure reference, off, on, and each solo arm independently.'}, 'bound': {'relation': 'no_worse_than_ref', 'basis': 'relative_to_ref', 'quantity': 'ttft', 'against': 'reference'}, 'observe': 'TTFT', 'arms': all_arms, 'judged_by': 'measurement', 'verdict': {'rule': 'TTFT no worse than reference beyond spread.', 'instrument': 'external timer'}, 'depends_on': ['O3']},
            {'id': 'O9', 'form': 'bound', 'statement': 'All active arms off, on-residency-policy, on-telemetry, on do not regress memory.', 'from': {'origin': 'target_requirement', 'requirement': 'c-mem', 'as': 'guard', 'quote': 'non-regression on memory, context, and quality'}, 'bound': {'relation': 'no_worse_than_ref', 'basis': 'relative_to_ref', 'quantity': 'memory_budget', 'against': 'reference'}, 'observe': 'peak memory', 'arms': all_arms, 'judged_by': 'measurement', 'verdict': {'rule': 'Memory no worse than reference beyond spread.', 'instrument': 'cgroup monitor'}, 'depends_on': ['O3']},
            {'id': 'O10', 'form': 'bound', 'statement': 'All active arms off, on-residency-policy, on-telemetry, on do not regress context.', 'from': {'origin': 'target_requirement', 'requirement': 'c-context', 'as': 'guard', 'quote': 'non-regression on memory, context, and quality'}, 'bound': {'relation': 'no_worse_than_ref', 'basis': 'relative_to_ref', 'quantity': 'context_length', 'against': 'reference'}, 'observe': 'context length', 'arms': all_arms, 'judged_by': 'measurement', 'verdict': {'rule': 'Context no worse than reference.', 'instrument': 'context probe'}, 'depends_on': ['O3']},
            {'id': 'O11', 'form': 'bound', 'statement': 'All active arms off, on-residency-policy, on-telemetry, on do not regress quality.', 'from': {'origin': 'target_requirement', 'requirement': 'c-quality', 'as': 'guard', 'quote': 'non-regression on memory, context, and quality'}, 'bound': {'relation': 'no_worse_than_ref', 'basis': 'relative_to_ref', 'quantity': 'quality_score', 'against': 'reference'}, 'observe': 'quality score', 'arms': all_arms, 'judged_by': 'measurement', 'verdict': {'rule': 'Quality no worse than reference beyond spread.', 'instrument': 'quality eval'}, 'depends_on': ['O3']},
            {'id': 'O12', 'form': 'report', 'statement': 'Report c-decode across arms.', 'from': {'origin': 'target_requirement', 'requirement': 'c-decode', 'as': 'report'}, 'observe': 'decode rate', 'arms': all_arms, 'judged_by': 'measurement', 'verdict': {'none': 'Report-only.', 'who_could': 'target owner', 'instrument': 'external timer'}, 'depends_on': ['O3']},
            {'id': 'O13', 'form': 'report', 'statement': 'Report c-peak across arms.', 'from': {'origin': 'target_requirement', 'requirement': 'c-peak', 'as': 'report'}, 'observe': 'peak memory', 'arms': all_arms, 'judged_by': 'measurement', 'verdict': {'none': 'Report-only.', 'who_could': 'target owner', 'instrument': 'cgroup monitor'}, 'depends_on': ['O3']},
            {'id': 'O14', 'form': 'invariant', 'statement': 'Preserve output equivalence across all active arms.', 'from': {'origin': 'output_level'}, 'observe': 'greedy tokens', 'arms': all_arms, 'level': 'within_ref_spread', 'judged_by': 'comparison', 'verdict': {'withheld': 'U-allowed', 'until_then': 'report', 'rule_once_decided': 'Meets allowed transformation floor.', 'instrument': 'token comparator'}, 'depends_on': ['O3']},
        ],
        'extra_needs': [
            {'id': 'N-ranking', 'need': 'input', 'says': 'Offline expert frequency ranking table.', 'settled_by': 'offline calibration run'},
        ],
    }

    _dump_yaml(work / 'decision.yaml', dec)
    v_ok = _run_cli('verify', '--work-dir', str(work))
    assert v_ok.returncode == 0, v_ok.stdout + v_ok.stderr

    dec_miss = copy.deepcopy(dec)
    dec_miss['obligations'] = [o for o in dec_miss['obligations'] if o['id'] != 'O6']
    _dump_yaml(work / 'decision.yaml', dec_miss)
    v_miss = _run_cli('verify', '--work-dir', str(work))
    assert v_miss.returncode == 1
    assert 'distinguishing on-telemetry from off' in v_miss.stdout, v_miss.stdout

    dec_cross = copy.deepcopy(dec)
    dec_cross['obligations'][4]['statement'] = 'residency-policy and telemetry both activate on on-residency-policy vs off.'
    _dump_yaml(work / 'decision.yaml', dec_cross)
    v_cross = _run_cli('verify', '--work-dir', str(work))
    assert v_cross.returncode == 1
    assert "matched ['residency-policy', 'telemetry']" in v_cross.stdout, v_cross.stdout