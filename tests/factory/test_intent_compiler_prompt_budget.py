"""Negative-control and regression tests for Intent Compiler headless prompts and session/delta turns."""
from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
import re
import yaml
import pytest

from jiuwenswarm.factory import intent_compiler as compiler, intent_prompt
from tests.factory.test_intent_compiler_invariants import ONTO_DIR, run_cli

MUSE_TARGET = 'spec/muse-spark-open-on-dgx-spark/target'


def _preload_request_and_decision(request_id: str) -> tuple[str, dict]:
    ex = ONTO_DIR / 'compiler' / 'examples' / 'muse-nvfp4-preload'
    req_text = json.loads((ex / 'request.json').read_text(encoding='utf-8'))['description']
    dec = yaml.safe_load((ex / 'decision.yaml').read_text(encoding='utf-8'))
    dec['request_id'] = request_id
    return req_text, dec

BASELINE_BYTES = {
    'muse-nvfp4-preload': 87_469,
    'muse-nvfp4-task-input-demo': 97_022,
    'improve-peak-within-budget': 87_432,
}
BASELINE_CHUNKED_PRELOAD_BYTES = 88_709

# Independently pinned expectations (never imported from production constants).
EXPECTED_CHECKS_DROPPED_KEYS = {
    'format',
    'roles',
    'origins',
    'need_kinds',
    'comparable',
    'tautological_settings_patterns',
    'vague_settings_patterns',
    'forbidden_in_a_contract',
}

# Structural rule lines/clauses that must survive intact (not bare words found elsewhere in schemas).
MANDATORY_UNIVERSAL_RULES = (
    'You do **not** hand-copy',
    '## Decision Rules (What the Agent Must Get Right)',
    'On `engine_changed: false` contracts (`characterize`, `deliver`), every `relied_on` part MUST be cited verbatim',
    'Check each `on-*` arm with an activation bound against `"off"`.',
    'Every observed `pass_fail` requirement needs a `bound` obligation on a non-`characterize` contract.',
    'list unused target requirements in `not_observed` with their reasons.',
    'Every `engine_changed: true` contract (including 1-arm `enable`) MUST have at least 1 `form: invariant`, `from: {origin: output_level}` obligation',
    'Only declare request-specific inputs/instruments/premises (e.g. `N-ranking`, `N-model-files`, `N-cache-in-build`) in `extra_needs`',
    'contract/request undecided items in `extra_undecided`',
    'Local host paths are forbidden even in quotes.',
    'Write `"wait_for_report false."`, `"off"`, and `"on"` as quoted strings.',
    'dirty/unversioned local checkout on fresh inventory use N-local-diff instead',
    '`verify` automatically attaches canonical `N-baseline` and target instrument needs',
    '`document_type_hints` lists node types whose names occur in the full document texts',
    'comparable_requires: [engine, revision, model, machine, requirement, settings]',
    'TBD',
    'as recorded',
    'final packaged',
    'to be determined',
    'non-repo URL',
    'source line reference',
)

MANDATORY_CHUNKED_RULES = (
    'tier: inline',
    'needs_digest: false',
    'tier: chunked',
    'needs_digest: true',
    'chunks_index',
    'skipped_tail',
    'intent.resource-digest/1',
    'digest_template',
    'spec_constraints',
    'paper_method',
    'verbatim_quote',
    'chunks_covered',
    '[DIGEST-SCHEMA]',
    '[UNANCHORED_QUOTE]',
    '[WARN] UNCOVERED_HARD_SIGNALS',
    '[INGESTION_GUARD]',
    'extracted_docs/<doc_id>.receipt.json',
    '<doc_id>.read.json',
    'minItems: 1',
    'verify --strict-docs',
    '--allow-undigested-docs',
)


def assert_mandatory_prompt_invariants(prompt: str, *, chunked_docs: bool) -> None:
    """Assert that every required structural semantic (and optional chunked-doc) rule survives."""
    for rule in MANDATORY_UNIVERSAL_RULES:
        assert rule in prompt, f'Missing structural rule: {rule!r}'
    if chunked_docs:
        assert '## Resource Digest Schema' in prompt
        for rule in MANDATORY_CHUNKED_RULES:
            assert rule in prompt, f'Missing chunked_docs rule: {rule!r}'
    else:
        assert '## Resource Digest Schema' not in prompt


def _extract_fenced(prompt: str, header: str, lang: str) -> str:
    match = re.search(rf'{re.escape(header)}\n```{lang}\n(.*?)\n```', prompt, flags=re.S)
    assert match, f'Missing fenced {lang} section for {header!r}'
    return match.group(1)


def _golden_ground_and_types(tmp_path: Path, task_name: str) -> tuple[str, str]:
    examples = ONTO_DIR / 'compiler' / 'examples'
    work = tmp_path / task_name
    if task_name == 'muse-nvfp4-task-input-demo':
        args = ('ground', '--task-dir', str(examples / task_name), '--out-dir', str(work), '--ontology', str(ONTO_DIR))
    elif task_name == 'muse-nvfp4-preload':
        args = (
            'ground',
            '--input', str(examples / task_name / 'request.json'),
            '--target', 'spec/muse-spark-open-on-dgx-spark/target',
            '--id', task_name,
            '--out-dir', str(work),
            '--ontology', str(ONTO_DIR),
        )
    else:
        args = (
            'ground',
            '--input', str(Path('tests/factory/fixtures/improve-peak-within-budget/request.json').resolve()),
            '--target', 'spec/muse-spark-open-on-dgx-spark/target',
            '--id', '3-peak-within-budget',
            '--out-dir', str(work),
            '--ontology', str(ONTO_DIR),
        )
    proc = run_cli(*args)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ground_text = (work / 'ground.yaml').read_text(encoding='utf-8')
    cands = compiler.select_candidate_types(yaml.safe_load(ground_text) or {})
    itypes = compiler.inspect_node_types(cands, onto=ONTO_DIR)
    return ground_text, itypes


def test_mandatory_invariants_preserved_and_cli_noise_stripped():
    skill_disk = (ONTO_DIR / 'compiler' / 'SKILL.md').read_text(encoding='utf-8')
    assert '## Headless Factory Invocation' in skill_disk
    assert '```bash' in skill_disk

    ground_text = (ONTO_DIR / 'compiler' / 'examples' / 'muse-nvfp4-preload' / 'ground.yaml').read_text(encoding='utf-8')
    cands = compiler.select_candidate_types(yaml.safe_load(ground_text) or {})
    itypes = compiler.inspect_node_types(cands, onto=ONTO_DIR)

    for chunked in (False, True):
        prompt = compiler.build_prompt(
            ground_text, itypes, onto=ONTO_DIR, chunked_docs=chunked, compact_static_refs=True,
        )
        assert_mandatory_prompt_invariants(prompt, chunked_docs=chunked)
        assert 'name: compile-intent' not in prompt
        assert '## Workflow (4 Steps)' not in prompt
        assert '## Headless Factory Invocation' not in prompt
        assert '```bash' not in prompt

        dec_block = _extract_fenced(prompt, intent_prompt._HEADER_DECISION_SCHEMA, 'json')
        assert '\n' not in dec_block
        assert json.loads(dec_block) == json.loads((ONTO_DIR / 'compiler' / 'references' / 'decision.schema.json').read_text(encoding='utf-8'))

        checks_block = _extract_fenced(prompt, intent_prompt._HEADER_CHECKS, 'yaml')
        checks_proj = yaml.safe_load(checks_block)
        checks_raw = yaml.safe_load((ONTO_DIR / 'compiler' / 'references' / 'checks.yaml').read_text(encoding='utf-8'))
        for drop_key in EXPECTED_CHECKS_DROPPED_KEYS:
            assert drop_key not in checks_proj
        for keep_key, keep_val in checks_raw.items():
            if keep_key not in EXPECTED_CHECKS_DROPPED_KEYS:
                assert checks_proj[keep_key] == keep_val
        assert checks_proj['constraints']['comparable_requires'] == ['engine', 'revision', 'model', 'machine', 'requirement', 'settings']
        assert 'TBD' in checks_proj['constraints']['avoid_in_arm_settings']
        assert 'as recorded' in checks_proj['constraints']['avoid_in_arm_settings']
        assert 'final packaged' in checks_proj['constraints']['avoid_in_arm_settings']
        assert 'link (a non-repo URL)' in checks_proj['constraints']['forbidden_in_authored_fields']
        assert 'source_line (a source line reference)' in checks_proj['constraints']['forbidden_in_authored_fields']
        # Ensure raw regex dumps stay stripped.
        assert '(?:^|[\\s(' not in checks_block

        if chunked:
            dig_match = re.search(rf'{re.escape(intent_prompt._HEADER_DIGEST_SCHEMA)}\n(.*?)$', prompt, flags=re.S)
            assert dig_match
            dig_line = dig_match.group(1).strip()
            assert '\n' not in dig_line
            assert json.loads(dig_line) == json.loads(
                (ONTO_DIR / 'compiler' / 'references' / 'resource-digest.schema.json').read_text(encoding='utf-8')
            )


@pytest.mark.parametrize(
    ('chunked', 'removed'),
    [
        (False, 'engine_changed: false'),
        (False, 'Check each `on-*` arm'),
        (False, 'list unused target requirements in `not_observed`'),
        (False, '`document_type_hints` lists node types'),
        (False, 'source line reference'),
        (True, '[INGESTION_GUARD]'),
        (True, 'verbatim_quote'),
        (True, '[UNANCHORED_QUOTE]'),
    ],
)
def test_seeded_negative_control_detects_missing_rule(chunked: bool, removed: str):
    ground_text = (ONTO_DIR / 'compiler' / 'examples' / 'muse-nvfp4-preload' / 'ground.yaml').read_text(encoding='utf-8')
    prompt = compiler.build_prompt(
        ground_text, 'types: []', onto=ONTO_DIR, chunked_docs=chunked, compact_static_refs=True,
    )
    assert_mandatory_prompt_invariants(prompt, chunked_docs=chunked)
    mutated = prompt.replace(removed, '')
    assert mutated != prompt
    with pytest.raises(AssertionError):
        assert_mandatory_prompt_invariants(mutated, chunked_docs=chunked)


def test_p2_05_targeted_cli_stripping_keeps_inserted_rule_and_hints():
    orig = (ONTO_DIR / 'compiler' / 'SKILL.md').read_text(encoding='utf-8').replace('\r\n', '\n')
    sentinel = '- **Inserted rule:** Preserve custom policy guidance inserted between CLI blocks.'
    anchor = '- **Optional digest for Tier 1:**'
    assert anchor in orig
    mutated = orig.replace(anchor, f'{sentinel}\n{anchor}', 1)
    proj_chunked = intent_prompt.project_skill_headless(mutated, chunked_docs=True)
    assert sentinel in proj_chunked
    assert '```bash' not in proj_chunked
    proj_inline = intent_prompt.project_skill_headless(orig, chunked_docs=False)
    assert '`document_type_hints` lists node types' in proj_inline


def test_p2_06_same_mtime_same_size_edit_reloads_and_broken_anchor_fails(tmp_path: Path):
    skill_path = tmp_path / 'SKILL.md'
    orig = (ONTO_DIR / 'compiler' / 'SKILL.md').read_text(encoding='utf-8')
    skill_path.write_text(orig, encoding='utf-8')
    fixed_ns = skill_path.stat().st_mtime_ns
    first = intent_prompt._read_cached(
        skill_path, 'headless', lambda raw: intent_prompt.project_skill_headless(raw, chunked_docs=False)
    )
    assert '## Decision Rules' in first

    # Exact same byte length AND exact same mtime_ns!
    repl_src = '## Decision Rules (What the Agent Must Get Right)'
    repl_dst = '## Broken Heading (What the Agent Must Get Right)'
    assert len(repl_src) == len(repl_dst)
    broken = orig.replace(repl_src, repl_dst, 1)
    assert len(broken.encode('utf-8')) == len(orig.encode('utf-8'))
    skill_path.write_text(broken, encoding='utf-8')
    os.utime(skill_path, ns=(fixed_ns, fixed_ns))
    with pytest.raises(ValueError, match='decision rules'):
        intent_prompt._read_cached(
            skill_path, 'headless', lambda raw: intent_prompt.project_skill_headless(raw, chunked_docs=False)
        )


def test_p1_01_p2_01_p2_02_p2_03_p2_04_lossless_ground_projection():
    # P1-01: non-canonical desired_outcomes never collide via substring match.
    base_g = {
        'request': {
            'description': 'Consider TTFT and peak memory. Optimize only the selected metric.',
            'desired_outcomes': ['TTFT'],
        }
    }
    alt_g = copy.deepcopy(base_g)
    alt_g['request']['desired_outcomes'] = ['peak memory']
    proj_a = intent_prompt.project_ground_headless(yaml.safe_dump(base_g, sort_keys=False), '')
    proj_b = intent_prompt.project_ground_headless(yaml.safe_dump(alt_g, sort_keys=False), '')
    assert proj_a != proj_b
    assert yaml.safe_load(proj_a)['request']['desired_outcomes'] == ['TTFT']
    assert yaml.safe_load(proj_b)['request']['desired_outcomes'] == ['peak memory']

    # Canonical suffix produced by ground_core.normalize_request still deduplicates cleanly.
    canon_g = {
        'request': {
            'description': 'Reduce latency. Desired outcomes: Lower TTFT; Keep memory safe',
            'desired_outcomes': ['Lower TTFT', 'Keep memory safe'],
        }
    }
    assert 'desired_outcomes' not in yaml.safe_load(
        intent_prompt.project_ground_headless(yaml.safe_dump(canon_g, sort_keys=False), '')
    )['request']

    # P2-01: sha256/size_bytes retained when absent or different in user_resources.
    res_g = {
        'request': {
            'workspace_resources': {
                'documents': [
                    {'id': 'doc-unmatched', 'format': 'md', 'sha256': 'aaa', 'size_bytes': 10, 'note': 'n1'},
                    {'id': 'doc-diff', 'format': 'md', 'sha256': 'bbb', 'size_bytes': 20, 'note': 'n2'},
                    {'id': 'doc-same', 'format': 'md', 'sha256': 'ccc', 'size_bytes': 30, 'note': 'n3', 'role': 'paper'},
                ]
            }
        },
        'user_resources': {
            'documents': [
                {'id': 'doc-diff', 'sha256': 'zzz', 'size_bytes': 99},
                {'id': 'doc-same', 'sha256': 'ccc', 'size_bytes': 30, 'role': 'paper'},
            ]
        },
    }
    res_d = yaml.safe_load(intent_prompt.project_ground_headless(yaml.safe_dump(res_g, sort_keys=False), ''))
    docs = {d['id']: d for d in res_d['request']['workspace_resources']['documents']}
    assert docs['doc-unmatched']['sha256'] == 'aaa' and docs['doc-unmatched']['size_bytes'] == 10
    assert docs['doc-diff']['sha256'] == 'bbb' and docs['doc-diff']['size_bytes'] == 20
    assert 'sha256' not in docs['doc-same'] and 'size_bytes' not in docs['doc-same'] and 'role' not in docs['doc-same']
    assert docs['doc-same']['note'] == 'n3' and docs['doc-same']['format'] == 'md'

    # P2-02: substring workload NOT folded; exact equality IS folded.
    wl_g = {
        'target': {
            'workload': {'value': 'Full prompt suite: 2k tokens, 128 output. Quality: GSM8K.'},
            'requirements': [
                {'id': 'c-sub', 'workload': '2k tokens, 128 output.'},
                {'id': 'c-eq', 'workload': 'Full prompt suite: 2k tokens, 128 output. Quality: GSM8K.'},
            ],
        }
    }
    wl_d = yaml.safe_load(intent_prompt.project_ground_headless(yaml.safe_dump(wl_g, sort_keys=False), ''))
    reqs = {r['id']: r for r in wl_d['target']['requirements']}
    assert reqs['c-sub']['workload'] == '2k tokens, 128 output.'
    assert reqs['c-eq']['workload'] == '(see target.workload)'

    # P2-03 & P2-04 on real demo ground.yaml.
    demo_g = (ONTO_DIR / 'compiler' / 'examples' / 'muse-nvfp4-task-input-demo' / 'ground.yaml').read_text(encoding='utf-8')
    demo_d = yaml.safe_load(demo_g)
    cands = compiler.select_candidate_types(demo_d)
    itypes = compiler.inspect_node_types(cands, onto=ONTO_DIR)
    proj_d = yaml.safe_load(intent_prompt.project_ground_headless(demo_g, itypes))

    assert proj_d['pins']['target_spec'] == demo_d['pins']['target_spec']
    assert proj_d['pins']['target_checked'] == demo_d['pins']['target_checked']
    assert 'request_sha256' not in proj_d['pins']
    na_mechs = [m for m in proj_d['mechanisms'] if m['on_this_target'] == 'does not apply']
    assert len(na_mechs) == 2
    for m in na_mechs:
        assert m['unknown_preconditions'] and all(u.get('canonical_need_id') for u in m['unknown_preconditions'])
    assert 'N-mech-draft-acceptance-rate' in str(na_mechs)

    # Mismatched or stub-only inspected YAML must NOT strip menu summary/needed_when.
    stub_itypes = yaml.safe_dump({'types': [{'id': cands[0], 'summary': 'DIFFERENT TEXT'}]})
    proj_mismatch = yaml.safe_load(intent_prompt.project_ground_headless(demo_g, stub_itypes))
    menu_item = next(e for e in proj_mismatch['node_types_menu'] if e['id'] == cands[0])
    assert 'summary' in menu_item and 'needed_when' in menu_item

    assert intent_prompt.project_ground_headless('not: [valid', itypes) == 'not: [valid'


def test_material_byte_reduction_on_all_golden_tasks(tmp_path: Path):
    for task_name, baseline in BASELINE_BYTES.items():
        ground_text, itypes = _golden_ground_and_types(tmp_path, task_name)
        prompt = compiler.build_prompt(
            ground_text, itypes, onto=ONTO_DIR, chunked_docs=False, compact_static_refs=True,
        )
        size = len(prompt.encode('utf-8'))
        assert size <= baseline - 15_000, f'{task_name}: {size} B vs baseline {baseline} B'
        assert size / baseline <= 0.85, f'{task_name}: ratio {size / baseline:.3f} > 0.85'
        assert_mandatory_prompt_invariants(prompt, chunked_docs=False)

    pre_ground, pre_types = _golden_ground_and_types(tmp_path / 'chunked', 'muse-nvfp4-preload')
    chunked_prompt = compiler.build_prompt(
        pre_ground, pre_types, onto=ONTO_DIR, chunked_docs=True, compact_static_refs=True,
    )
    assert len(chunked_prompt.encode('utf-8')) <= BASELINE_CHUNKED_PRELOAD_BYTES - 12_000
    assert_mandatory_prompt_invariants(chunked_prompt, chunked_docs=True)


def test_p1_04_invoke_supports_session_strict_contract():
    async def stateless_two_arg(prompt, system):
        return {'text': ''}

    async def generic_kwargs(prompt, system, **kwargs):
        return {'text': ''}

    async def explicit_session(prompt, system, *, session_id=None, is_delta=False):
        return {'text': ''}

    async def explicitly_disabled(prompt, system, *, session_id=None, is_delta=False):
        return {'text': ''}

    explicitly_disabled.supports_session = False  # type: ignore[attr-defined]

    async def positional_only(prompt, system, session_id=None, is_delta=False, /):
        return {'text': ''}

    positional_only.supports_session = True  # type: ignore[attr-defined]

    async def opted_in_kwargs(prompt, system, **kwargs):
        return {'text': ''}

    opted_in_kwargs.supports_session = True  # type: ignore[attr-defined]

    assert not intent_prompt.invoke_supports_session(stateless_two_arg)
    assert not intent_prompt.invoke_supports_session(generic_kwargs)
    assert not intent_prompt.invoke_supports_session(explicitly_disabled)
    assert not intent_prompt.invoke_supports_session(positional_only)
    assert intent_prompt.invoke_supports_session(explicit_session)
    assert intent_prompt.invoke_supports_session(opted_in_kwargs)


def test_p1_03_delta_tool_budget_and_eviction_notice():
    msg_a = '## Tool result — read_doc (policy --chunk=C1)\n' + ('A' * 30_000)
    msg_b = '## Tool result — read_doc (policy --chunk=C2)\n' + ('B' * 30_000)
    delta = intent_prompt.build_delta_prompt(new_tool_messages=[msg_a, msg_b])
    assert len(delta) <= intent_prompt.DEFAULT_TOOL_CONTEXT_CHARS + 200
    assert 'Tool context notice' in delta
    assert 'policy --chunk=C1' in delta
    assert 'BBB' in delta

    single_huge = intent_prompt.clamp_tool_message('X' * 60_000, limit=1000)
    assert len(single_huge) <= 1000
    assert 'of 60000 chars' in single_huge

    # Cold resend after _append_tool_context eviction must carry an explicit notice naming evicted outputs.
    ctx: list[str] = []
    evicted: list[str] = []
    compiler._append_tool_context(ctx, msg_a, evicted)
    compiler._append_tool_context(ctx, msg_b, evicted)
    assert evicted and 'policy --chunk=C1' in evicted[0]
    ground_text = (ONTO_DIR / 'compiler' / 'examples' / 'muse-nvfp4-preload' / 'ground.yaml').read_text(encoding='utf-8')
    cold = compiler.build_prompt(
        ground_text, 'types: []', onto=ONTO_DIR, tool_context=ctx, evicted_tool_summaries=evicted,
        compact_static_refs=True,
    )
    assert 'Tool context notice' in cold and 'policy --chunk=C1' in cold


def test_p1_02_session_id_isolation_sequential_and_concurrent(tmp_path: Path):
    req_text, dec_ok = _preload_request_and_decision('sid-iso')
    seen: list[tuple[str, str]] = []

    def make_invoke(tag: str):
        async def invoke(prompt, system, *, session_id=None, is_delta=False):
            seen.append((tag, str(session_id)))
            return {'text': yaml.safe_dump(dec_ok, sort_keys=False, allow_unicode=True)}
        return invoke

    async def run_all():
        d_one = tmp_path / 'one' / 'run'
        d_two = tmp_path / 'two' / 'run'
        await asyncio.gather(
            compiler.compile_intent(req_text, d_one, slug='sid-iso', target=MUSE_TARGET, rounds=1, invoke=make_invoke('c1')),
            compiler.compile_intent(req_text, d_two, slug='sid-iso', target=MUSE_TARGET, rounds=1, invoke=make_invoke('c2')),
        )
        await compiler.compile_intent(req_text, d_one, slug='sid-iso', target=MUSE_TARGET, rounds=1, invoke=make_invoke('seq2'))

    asyncio.run(run_all())
    ids = [sid for _, sid in seen]
    assert len(ids) == 3 and len(set(ids)) == 3
    assert all(sid != 'run' for sid in ids)


def test_p1_04_empty_delta_session_reset_retries_once_and_caps(tmp_path: Path):
    req_text, dec_ok = _preload_request_and_decision('reset-cap')

    # Case 1: single empty session_reset=True on delta triggers ONE cold retry with full packet.
    calls: list[dict] = []
    seq = iter([
        {'text': 'inspect_types: [configuration]'},
        {'text': '', 'session_reset': True},
        {'text': yaml.safe_dump(dec_ok, sort_keys=False, allow_unicode=True)},
    ])

    async def invoke_recover(prompt, system, *, session_id=None, is_delta=False):
        calls.append({'is_delta': is_delta, 'prompt': prompt})
        return next(seq)

    run1 = tmp_path / 'recover'
    st1 = asyncio.run(compiler.compile_intent(req_text, run1, slug='reset-cap', target=MUSE_TARGET, rounds=1, invoke=invoke_recover))
    assert st1['state'] == 'succeeded', st1
    assert [c['is_delta'] for c in calls] == [False, True, False]
    assert '## Grounding Packet (ground.yaml)' in calls[2]['prompt']
    assert (run1 / 'rounds' / '1' / 'prompt-1-retry.txt').is_file()

    # Case 2: repeated empty session_reset=True after cold retry fails loudly instead of looping.
    stuck_calls: list[str] = []

    async def invoke_stuck(prompt, system, *, session_id=None, is_delta=False):
        if is_delta:
            stuck_calls.append('delta')
            return {'text': '', 'session_reset': True}
        if '## Grounding Packet' in prompt and len(stuck_calls) == 0:
            stuck_calls.append('t0')
            return {'text': 'inspect_types: [configuration]'}
        stuck_calls.append('retry')
        return {'text': '', 'session_reset': True}

    st2 = asyncio.run(compiler.compile_intent(req_text, tmp_path / 'stuck', slug='reset-cap', target=MUSE_TARGET, rounds=1, invoke=invoke_stuck))
    assert st2['state'] == 'failed' and 'session_reset' in (st2.get('error') or '')
    assert stuck_calls == ['t0', 'delta', 'retry']


def test_p2_07_partial_inspect_types_registers_only_returned_ids(tmp_path: Path, monkeypatch):
    req_text, dec_ok = _preload_request_and_decision('partial-types')
    real_inspect = compiler.inspect_node_types
    real_run_cli = compiler._run_cli

    # Initial selection requests multiple types; return only 'configuration' -> others stay unregistered.
    monkeypatch.setattr(
        compiler,
        'inspect_node_types',
        lambda ids, *, onto=None, cancel_event=None: real_inspect(['configuration'], onto=onto, cancel_event=cancel_event),
    )

    def fake_cli(args, *, onto=None, timeout=120, cancel_event=None):
        if args and args[0] == 'type' and 'telemetry' in args:
            # Return ONLY configuration even though telemetry + configuration were requested.
            return real_run_cli(['type', 'configuration', '--ontology', str(onto)], onto=onto, timeout=timeout, cancel_event=cancel_event)
        return real_run_cli(args, onto=onto, timeout=timeout, cancel_event=cancel_event)

    monkeypatch.setattr(compiler, '_run_cli', fake_cli)
    replies = iter([
        'inspect_types: [configuration, telemetry]',
        yaml.safe_dump(dec_ok, sort_keys=False, allow_unicode=True),
    ])

    async def invoke(prompt, system):
        return {'text': next(replies)}

    run_dir = tmp_path / 'partial'
    st = asyncio.run(compiler.compile_intent(req_text, run_dir, slug='partial-types', target=MUSE_TARGET, rounds=1, invoke=invoke))
    assert st['state'] == 'succeeded', st
    rec = json.loads((run_dir / 'intent-record.json').read_text(encoding='utf-8'))
    assert rec['inspected_types'] == ['configuration']
    assert 'telemetry' not in rec['inspected_types']


def test_compile_intent_stateless_delta_and_chunked_eviction_on_reset(tmp_path: Path):
    req_text, dec_ok = _preload_request_and_decision('delta-check')
    dec_ok['scope']['parts'].append(
        {'node_type': 'engine-supervision', 'role': 'relied_on', 'why': 'Supervises engine liveness during runs.'}
    )
    dec_ok['arms']['recorded_settings'].append('engine-supervision: standard process watchdog')
    dec_fail = copy.deepcopy(dec_ok)
    dec_fail['obligations'][0]['statement'] += ' via --port 8080'

    stateless_prompts: list[str] = []
    s_replies = iter([
        'inspect_types: [configuration]',
        yaml.safe_dump(dec_fail, sort_keys=False, allow_unicode=True),
        yaml.safe_dump(dec_ok, sort_keys=False, allow_unicode=True),
    ])

    async def stateless_invoke(prompt, system):
        stateless_prompts.append(prompt)
        return {'text': next(s_replies)}

    run_s = tmp_path / 'stateless'
    assert asyncio.run(compiler.compile_intent(
        req_text, run_s, slug='delta-check', target=MUSE_TARGET, rounds=2, invoke=stateless_invoke
    ))['state'] == 'succeeded'
    assert all('## Grounding Packet (ground.yaml)' in p for p in stateless_prompts)
    assert 'Your previous decision.yaml:' in stateless_prompts[2]
    assert (run_s / 'rounds' / '1' / 'reply.txt').is_file()
    assert (run_s / 'rounds' / '1' / 'reply-1.txt').is_file()

    # Session-capable run: delta turns stay tiny and carry distinct random session_id.
    session_calls: list[dict] = []
    d_replies = iter([
        'inspect_types: [configuration]',
        yaml.safe_dump(dec_fail, sort_keys=False, allow_unicode=True),
        yaml.safe_dump(dec_ok, sort_keys=False, allow_unicode=True),
    ])

    async def session_invoke(prompt, system, *, session_id=None, is_delta=False):
        session_calls.append({'prompt': prompt, 'session_id': session_id, 'is_delta': is_delta})
        return {'text': next(d_replies)}

    run_d = tmp_path / 'delta'
    assert asyncio.run(compiler.compile_intent(
        req_text, run_d, slug='delta-check', target=MUSE_TARGET, rounds=2, invoke=session_invoke
    ))['state'] == 'succeeded'
    assert [c['is_delta'] for c in session_calls] == [False, True, True]
    assert len({c['session_id'] for c in session_calls}) == 1 and session_calls[0]['session_id'] != run_d.name
    assert '## Grounding Packet (ground.yaml)' not in session_calls[1]['prompt']
    assert 'Your previous decision.yaml:' not in session_calls[2]['prompt']
    assert len(session_calls[1]['prompt']) < len(session_calls[0]['prompt']) * 0.25
    assert len(session_calls[2]['prompt']) < len(session_calls[0]['prompt']) * 0.25
    assert sum(len(c['prompt']) for c in session_calls) < sum(len(p) for p in stateless_prompts) * 0.45


def test_chunked_doc_delta_sends_each_tool_result_once(tmp_path: Path):
    quote = 'Keep the startup cache entries evictable.'
    long_doc = tmp_path / 'policy.md'
    long_doc.write_text('# Policy\n' + (quote + '\n') * 650, encoding='utf-8')
    digest = {
        'schema': 'intent.resource-digest/1', 'doc_id': 'policy', 'template': 'spec_constraints',
        'chunks_covered': ['C1'],
        'items': [{'chunk_id': 'C1', 'locator': 'Policy', 'category': 'policy_decision', 'statement': quote, 'verbatim_quote': quote}],
    }
    preload_dir = ONTO_DIR / 'compiler' / 'examples' / 'muse-nvfp4-preload'
    replies = iter([
        json.dumps({'read_doc': {'doc_id': 'policy', 'chunk': 'C1'}}),
        json.dumps({'check_digest': digest, 'strict': False}),
        (preload_dir / 'decision.yaml').read_text(encoding='utf-8'),
    ])
    calls: list[dict] = []

    async def session_invoke(prompt, system, *, session_id=None, is_delta=False):
        calls.append({'prompt': prompt, 'system': system, 'is_delta': is_delta})
        return {'text': next(replies)}

    st = asyncio.run(compiler.compile_intent(
        json.loads((preload_dir / 'request.json').read_text(encoding='utf-8'))['description'],
        tmp_path / 'run-chunked',
        target=MUSE_TARGET,
        docs=[{'id': 'policy', 'role': 'design_spec', 'path': long_doc}],
        rounds=1,
        invoke=session_invoke,
    ))
    assert st['state'] == 'succeeded', st
    assert [c['is_delta'] for c in calls] == [False, True, True]
    assert '## Resource Digest Schema' in calls[0]['prompt']
    assert 'intent.resource-digest/1' in calls[0]['prompt']
    assert '=== policy C1' in calls[1]['prompt']
    assert '=== policy C1' not in calls[2]['prompt']
    assert 'DIGEST OK' in calls[2]['prompt']
