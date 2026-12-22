"""Real-boundary regression tests and negative controls for Intent Compiler root-cause fixes."""
from __future__ import annotations

import asyncio
import contextlib
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
import yaml

from jiuwenswarm.factory import intent_compiler as compiler, requirements as req
from jiuwenswarm.gateway.channel_manager.web.factory_intent_http import (
    FactoryIntentService,
    attach_intent_routes,
)

ONTO_DIR = compiler.ontology_root()
COMPILER_CLI = ONTO_DIR / 'compiler' / 'intent_compile.py'
SCRIPTS_DIR = ONTO_DIR / 'compiler' / 'scripts'
PRELOAD = ONTO_DIR / 'compiler' / 'examples' / 'muse-nvfp4-preload'
MUSE_TARGET = 'spec/muse-spark-open-on-dgx-spark/target'
BLUEZONE_TARGET = 'bluezone-sm89'
GRANITE_TARGET = 'spec/granite-4.0-h-tiny-on-bluezone-sm89/target'
PINNED_REPO = 'https://github.com/ggml-org/llama.cpp'
PINNED_REV = '9048bad8d6e3a0f9f1726e238e451181c7e02613'


@contextlib.contextmanager
def _script_module(name: str, *, path: Path | None = None, add_scripts_to_path: bool = True):
    """Load an ontology script without leaking sys.path or sys.modules changes across tests."""
    target_path = path or (SCRIPTS_DIR / f'{name}.py')
    saved_path = list(sys.path)
    mod_name = f'_root_fix_{name}'
    had_mod = mod_name in sys.modules
    prev_mod = sys.modules.get(mod_name)
    try:
        if add_scripts_to_path:
            if str(SCRIPTS_DIR) not in sys.path:
                sys.path.insert(0, str(SCRIPTS_DIR))
        else:
            scripts_resolved = SCRIPTS_DIR.resolve()
            filtered: list[str] = []
            for entry in sys.path:
                if entry:
                    try:
                        if Path(entry).resolve() == scripts_resolved:
                            continue
                    except (OSError, ValueError):
                        pass
                filtered.append(entry)
            sys.path[:] = filtered
        spec = importlib.util.spec_from_file_location(mod_name, target_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.path[:] = saved_path
        if had_mod:
            sys.modules[mod_name] = prev_mod
        else:
            sys.modules.pop(mod_name, None)


def _cli_env() -> dict[str, str]:
    return {
        **os.environ,
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONIOENCODING': 'utf-8',
        'PYTHONUTF8': '1',
    }


def _run_cli(*args: str, timeout: int = 90) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, '-B', str(COMPILER_CLI), *args],
        env=_cli_env(),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=timeout,
        check=False,
    )


def _run_check_core(
    req_path: Path,
    contract_path: Path,
    out_check: Path,
    *,
    onto: Path = ONTO_DIR,
    json_out: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable, '-B', str(SCRIPTS_DIR / 'check_core.py'),
        '--request', str(req_path),
        '--contract', str(contract_path),
        '--ontology', str(onto),
        '--out-check', str(out_check),
    ]
    if json_out is not None:
        cmd.extend(['--json-out', str(json_out)])
    return subprocess.run(
        cmd,
        env=_cli_env(),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=90,
        check=False,
    )


def _preload_request() -> dict[str, Any]:
    return json.loads((PRELOAD / 'request.json').read_text(encoding='utf-8'))


def _preload_decision() -> dict[str, Any]:
    return copy.deepcopy(yaml.safe_load((PRELOAD / 'decision.yaml').read_text(encoding='utf-8')))


def _node_type_ids() -> list[str]:
    doc = yaml.safe_load((ONTO_DIR / 'ontology' / 'node-types.draft.yaml').read_text(encoding='utf-8'))
    return [str(entry['id']) for entry in doc['types'] if isinstance(entry, dict) and entry.get('id')]


def _build_37_part_decision() -> dict[str, Any]:
    """Build a live-like decision with 37 relied_on parts placing `calibration` at index 36."""
    dec = _preload_decision()
    existing = {p['node_type'] for p in dec['scope']['parts']}
    others = [nt for nt in _node_type_ids() if nt not in existing and nt != 'calibration']
    parts = list(dec['scope']['parts'])
    for nt in others:
        if len(parts) >= 36:
            break
        parts.append({'node_type': nt, 'role': 'relied_on', 'why': f'Context dependency on {nt}.'})
    assert len(parts) == 36
    parts.append({'node_type': 'calibration', 'role': 'relied_on', 'why': 'Context dependency on calibration.'})
    dec['scope']['parts'] = parts
    return dec


def _dump_yaml(path: Path, data: Any) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8', newline='\n')


def _ground_preload(work: Path) -> None:
    g = _run_cli(
        'ground',
        '--text', _preload_request()['description'],
        '--id', 'muse-nvfp4-preload',
        '--repo', PINNED_REPO,
        '--revision', PINNED_REV,
        '--out-dir', str(work),
    )
    assert g.returncode == 0, f'ground failed:\n{g.stdout}\n{g.stderr}'


def test_used_part_36_audited_pruning_converges_and_protects_required_changed_and_cjk(tmp_path: Path):
    """P1-01/P1-02/P2-01: 37-part calibration converges in 1 round via check.json; required/changed/CJK/change-ref protected."""
    dec = _build_37_part_decision()
    dec_yaml = yaml.safe_dump(dec, sort_keys=False, allow_unicode=True)
    calls: list[str] = []

    async def invoke(prompt: str, system: str) -> dict[str, Any]:
        calls.append(prompt)
        return {'text': f'```yaml\n{dec_yaml}\n```'}

    run_dir = tmp_path / 'run-37'
    status = asyncio.run(
        compiler.compile_intent(
            _preload_request()['description'],
            run_dir,
            ontology_dir=ONTO_DIR,
            invoke=invoke,
            rounds=3,
        )
    )
    assert status['state'] == 'succeeded', status
    assert len(calls) == 1

    record = json.loads((run_dir / 'intent-record.json').read_text(encoding='utf-8'))
    pruned_names = {entry['node_type'] for entry in record.get('pruned_unused_parts', [])}
    assert 'calibration' in pruned_names
    assert all(entry['role'] == 'relied_on' and entry['round'] == 1 for entry in record['pruned_unused_parts'])

    round1 = json.loads((run_dir / 'rounds' / '1' / 'result.json').read_text(encoding='utf-8'))
    assert 'calibration' in {entry['node_type'] for entry in round1.get('pruned_unused_parts', [])}
    orig_dec = yaml.safe_load((run_dir / 'rounds' / '1' / 'decision.original.yaml').read_text(encoding='utf-8'))
    assert orig_dec['scope']['parts'][36]['node_type'] == 'calibration'

    contract = yaml.safe_load((run_dir / 'contract.yaml').read_text(encoding='utf-8'))
    assert 'calibration' not in {p['node_type'] for p in contract['scope']['parts']}
    assert req.problems(contract) == []

    # P1-01 + P2-01 guards via structured findings (not free-form regex).
    prune = getattr(compiler, '_prune_unused_relied_on_parts')
    guarded_doc = {
        'objective': {'in_target_terms': {'changes': [{'part': 'expert-fetch'}]}},
        'obligations': [{'statement': '使用prefix-reuse进行校验'}],
        'arms': {'recorded_settings': []},
        'scope': {
            'parts': [
                {'node_type': 'expert-cache', 'role': 'changed'},
                {'node_type': 'prefix-reuse', 'role': 'relied_on'},
                {'node_type': 'session-persistence', 'role': 'relied_on', 'required': True},
                {'node_type': 'expert-fetch', 'role': 'relied_on'},
                {'node_type': 'calibration', 'role': 'relied_on'},
            ]
        },
    }
    findings = [
        {'tag': 'USED', 'path': f'/scope/parts/{i}', 'node_type': p['node_type'], 'role': p['role'], 'message': 'unused'}
        for i, p in enumerate(guarded_doc['scope']['parts'])
    ]
    updated, pruned = prune(guarded_doc, findings)
    assert updated is not None
    assert [entry['node_type'] for entry in pruned] == ['calibration']
    assert [p['node_type'] for p in updated['scope']['parts']] == [
        'expert-cache', 'prefix-reuse', 'session-persistence', 'expert-fetch',
    ]

    # Conflicting scope.parts preserved by parse_decision_reply and rejected by assemble_core; identical relied_on deduped.
    dup_yaml = (
        'schema: intent.decision/1\nrequest_id: r1\nscope:\n  parts:\n'
        '    - {node_type: calibration, role: relied_on, why: same}\n'
        '    - {node_type: calibration, role: relied_on, why: same}\n'
        '    - {node_type: prefix-reuse, role: relied_on, why: plain}\n'
        '    - {node_type: prefix-reuse, role: relied_on, why: plain, required: true}\n'
    )
    _, parsed_dup, _, dup_err = compiler.parse_decision_reply(dup_yaml)
    assert dup_err is None and parsed_dup is not None
    assert [p['node_type'] for p in parsed_dup['scope']['parts']] == ['calibration', 'prefix-reuse', 'prefix-reuse']


def test_pruning_rolls_back_on_failed_reverify_and_refuses_missing_check_json(tmp_path: Path):
    """P1-02: Failed re-verify rolls back decision/check artifacts entirely; missing check.json never auto-prunes."""
    dec = _preload_decision()
    dec['scope']['parts'].append({'node_type': 'calibration', 'role': 'relied_on', 'why': 'Unused.'})
    # Introduce a real [SOURCE] error so re-verify fails even after pruning calibration.
    dec['obligations'][0]['from'] = {'origin': 'request', 'quote': 'NONEXISTENT VERBATIM QUOTE'}
    dec_yaml = yaml.safe_dump(dec, sort_keys=False, allow_unicode=True)

    async def invoke(prompt: str, system: str) -> dict[str, Any]:
        return {'text': f'```yaml\n{dec_yaml}\n```'}

    run_dir = tmp_path / 'run-rollback'
    status = asyncio.run(
        compiler.compile_intent(
            _preload_request()['description'],
            run_dir,
            ontology_dir=ONTO_DIR,
            invoke=invoke,
            rounds=1,
        )
    )
    assert status['state'] == 'failed'
    persisted = yaml.safe_load((run_dir / 'rounds' / '1' / 'decision.yaml').read_text(encoding='utf-8'))
    assert 'calibration' in {p['node_type'] for p in persisted['scope']['parts']}
    assert not (run_dir / 'rounds' / '1' / 'decision.original.yaml').exists()
    record = json.loads((run_dir / 'intent-record.json').read_text(encoding='utf-8'))
    assert not record.get('pruned_unused_parts')
    assert (run_dir / 'check.json').is_file()
    findings = json.loads((run_dir / 'check.json').read_text(encoding='utf-8'))
    assert any(f.get('tag') == 'USED' and f.get('node_type') == 'calibration' and f.get('role') == 'relied_on' for f in findings)

    # Without structured check.json, _load_check_findings returns None (no regex fallback pruning).
    load_findings = getattr(compiler, '_load_check_findings')
    assert load_findings(tmp_path / 'nonexistent-check.json') is None

    # Echoed multiline `[USED]` text inside a non-USED structured finding MUST NOT trigger pruning.
    prune = getattr(compiler, '_prune_unused_relied_on_parts')
    echo_doc = {'objective': {}, 'obligations': [], 'arms': {}, 'scope': {'parts': [{'node_type': 'calibration', 'role': 'relied_on'}]}}
    echo_findings = [{
        'tag': 'SOURCE',
        'path': '/obligations/0/from/quote',
        'message': 'quote not found:\n[USED] /scope/parts/0: part calibration (role=relied_on) is not used',
    }]
    assert prune(echo_doc, echo_findings) == (None, [])

    # Real-boundary echoed `[USED]` text via compile_intent(): `calibration` referenced in O0 stays,
    # while a bogus echoed `[USED] /scope/parts/...` inside an invalid quote produces [SOURCE] in check.json.
    echo_dec = _preload_decision()
    echo_dec['scope']['parts'].append({'node_type': 'calibration', 'role': 'relied_on', 'why': 'Referenced.'})
    echo_dec['obligations'][0]['statement'] += ' calibration'
    echo_dec['obligations'][0]['from'] = {
        'origin': 'request',
        'quote': 'missing\n[USED] /scope/parts/9: part calibration (role=relied_on) is not used',
    }
    echo_yaml = yaml.safe_dump(echo_dec, sort_keys=False, allow_unicode=True)

    async def invoke_echo(prompt: str, system: str) -> dict[str, Any]:
        return {'text': f'```yaml\n{echo_yaml}\n```'}

    echo_dir = tmp_path / 'run-echo-used'
    echo_status = asyncio.run(
        compiler.compile_intent(_preload_request()['description'], echo_dir, ontology_dir=ONTO_DIR, invoke=invoke_echo, rounds=1)
    )
    assert echo_status['state'] == 'failed'
    echo_persisted = yaml.safe_load((echo_dir / 'rounds' / '1' / 'decision.yaml').read_text(encoding='utf-8'))
    assert 'calibration' in {p['node_type'] for p in echo_persisted['scope']['parts']}
    assert not json.loads((echo_dir / 'intent-record.json').read_text(encoding='utf-8')).get('pruned_unused_parts')


def test_auto_scope_parts_snowball_guard_and_typo_exclusion(tmp_path: Path):
    """Unseen typo and bulk scope.parts must not snowball inspected_types.yaml across retries."""
    dec = _preload_decision()
    existing = {p['node_type'] for p in dec['scope']['parts']}
    valid_unseen = [nt for nt in _node_type_ids() if nt not in existing][:10]
    dec['scope']['parts'].append({'node_type': 'nonexistent-typo-part', 'role': 'changed', 'why': 'Typo.'})
    for nt in valid_unseen:
        dec['scope']['parts'].append({'node_type': nt, 'role': 'changed', 'why': 'Bulk candidate.'})
    dec_yaml = yaml.safe_dump(dec, sort_keys=False, allow_unicode=True)
    prompts: list[str] = []

    async def invoke(prompt: str, system: str) -> dict[str, Any]:
        prompts.append(prompt)
        return {'text': f'```yaml\n{dec_yaml}\n```'}

    run_dir = tmp_path / 'run-snowball'
    status = asyncio.run(
        compiler.compile_intent(
            _preload_request()['description'],
            run_dir,
            ontology_dir=ONTO_DIR,
            invoke=invoke,
            rounds=3,
        )
    )
    assert status['state'] == 'failed'
    assert len(prompts) == 3

    record = json.loads((run_dir / 'intent-record.json').read_text(encoding='utf-8'))
    inspected = record['inspected_types']
    assert 'nonexistent-typo-part' not in inspected
    assert len(inspected) <= 20
    assert 'nonexistent-typo-part' not in (run_dir / 'inspected_types.yaml').read_text(encoding='utf-8')
    assert 'retry attempt 2' in prompts[1]
    assert '{round_no}' not in prompts[1]
    assert prompts[1] != prompts[2]


def test_build_prompt_compaction_canonical_yaml_and_oversized_single_line():
    """P2-02: format round_no, bound 55k single error line <=32k, compact canonical safe_dump '- id: O8', generic hints."""
    errors = '\n'.join([
        *(f'[USED] /scope/parts/{i}: part part-{i} (role=relied_on) is not used' for i in range(200)),
        '[FORBIDDEN] /obligations/0/statement: ' + ('z' * 55000),
    ])
    prev_doc = {
        'schema': 'intent.decision/1',
        'scope': {
            'parts': [
                {'node_type': f'bulk-part-{i}', 'role': 'relied_on', 'why': 'x' * 380}
                for i in range(45)
            ]
        },
        'obligations': [
            {'id': f'O{i}', 'statement': 'unreferenced ' + ('y' * 600)}
            for i in range(8)
        ] + [{'id': 'O8', 'statement': 'final_obligation_marker_present'}],
    }
    prev_yaml = yaml.safe_dump(prev_doc, sort_keys=False, allow_unicode=True)
    assert '\n- id: O8\n' in prev_yaml  # confirm canonical unindented list formatting

    prompt = compiler.build_prompt(
        'request:\n  id: demo\n',
        'types: []\n',
        onto=ONTO_DIR,
        feedback={'round': 4, 'errors': errors + '\n[SOURCE] /obligations/O8: bad quote', 'previous_yaml': prev_yaml, 'stalled': True},
        include_static_refs=False,
    )
    assert 'retry attempt 4' in prompt
    assert '{round_no}' not in prompt
    assert '/scope/parts/199' in prompt
    err_section = prompt.split('Verifier output:\n```\n', 1)[1].split('\n```', 1)[0]
    assert len(err_section) <= 32000
    assert 'final_obligation_marker_present' in prompt
    assert 'omitted' in prompt
    assert 'WARNING:' in prompt and 'identical' in prompt
    hint_section = prompt.split('Targeted repair guidance:', 1)[1].split('Verifier output:', 1)[0]
    assert 'calibration' not in hint_section.lower()
    assert 'llama.cpp' not in hint_section.lower()
    assert '"llama.cpp"' not in compiler.SYSTEM
    assert "Only quote standalone YAML scalar values 'off' and 'on'" not in compiler.SYSTEM


def test_parse_decision_reply_yaml11_block_scalar_dates_fences_xml_and_strict_bool(tmp_path: Path):
    """P2-03/P2-04: block scalars untouched, invalid YAML dates recoverable, strict _coerce_bool, fences/XML guards."""
    assert compiler._quote_yaml11_arms('arms: [{id: off}, {id: on}]') == 'arms: [{id: "off"}, {id: "on"}]'
    assert compiler._quote_yaml11_arms('arms: [reference, off, "on"]') == 'arms: [reference, "off", "on"]'
    assert yaml.safe_load(compiler._quote_yaml11_arms('arms:\n  - off\n  - on\n')) == {'arms': ['off', 'on']}
    assert yaml.safe_load(compiler._quote_yaml11_arms('why: "set [foo, on, off] now"')) == {'why': 'set [foo, on, off] now'}

    # P2-03: block scalar body must NOT be modified by _quote_yaml11_arms.
    block_scalar = 'why: |\n  id: off\n  arms: [reference, off, on]\nother: ok\n'
    assert compiler._quote_yaml11_arms(block_scalar) == block_scalar
    # P2-03: invalid calendar date raises ValueError in PyYAML; parse_decision_reply returns recoverable error.
    _, parsed_date, _, date_err = compiler.parse_decision_reply('schema: intent.decision/1\ndate: 2026-02-30\n')
    assert parsed_date is None and date_err is not None and 'invalid YAML' in date_err

    # P2-04: _coerce_bool rejects unrecognized strings; _tool_action/_xml_tool_action pass 'TRUEE' through so _run_tool rejects.
    coerce = getattr(compiler, '_coerce_bool')
    for bad_bool in ('TRUEE', 'yes', 'no', '1', '0', 1):
        with pytest.raises(ValueError):
            coerce(bad_bool)
    assert coerce('false') is False and coerce('TRUE') is True
    bad_strict = compiler._xml_tool_action(
        '<tool_call><function=check_digest><parameter=digest>{"items": []}</parameter>'
        '<parameter=strict>TRUEE</parameter></function></tool_call>'
    )
    assert bad_strict == ('check_digest', [{'items': []}], 'TRUEE')
    bad_res = compiler._run_tool(('check_digest', [{'items': []}], 'TRUEE'), tmp_path, tmp_path, ONTO_DIR, set(), 0)
    assert bad_res[0][0]['ok'] is False

    upper = '```YAML\nschema: intent.decision/1\nstatus: compiled\n```'
    assert compiler._reply_body(upper) == 'schema: intent.decision/1\nstatus: compiled'
    multi = '```yaml\nschema: intent.decision/1\nrequest_id: r1\n```\nExample:\n```yaml\nschema: other/1\n```'
    assert 'intent.decision/1' in compiler._reply_body(multi)
    xml_with_dec = (
        'schema: intent.decision/1\n'
        '<tool_call><function=inspect_types><parameter=ids>["telemetry"]</parameter></function></tool_call>'
    )
    assert compiler._xml_tool_action(xml_with_dec) is None
    strict_action = compiler._xml_tool_action(
        '<tool_call><function=check_digest><parameter=digest>{"items": []}</parameter>'
        '<parameter=strict>false</parameter></function></tool_call>'
    )
    assert strict_action == ('check_digest', [{'items': []}], False)
    chunk_action = compiler._xml_tool_action(
        '<tool_call><function=read_doc><parameter=doc_id>doc-a</parameter>'
        '<parameter=chunk>["C1", "C2"]</parameter></function></tool_call>'
    )
    assert chunk_action == ('read_doc', {'doc_id': 'doc-a', 'chunk': 'C1,C2'}, False)

    # Malformed shapes must not crash with TypeError or AttributeError:
    # #524 rejects non-list arms.list cleanly; non-list depends_on is left untouched for schema validation.
    _, parsed_bad_arms, _, arms_err = compiler.parse_decision_reply(
        'schema: intent.decision/1\narms:\n  list: 42\nobligations:\n  - id: O1\n    from: {origin: kind, item: DECLARE}\n    depends_on: 123\n'
    )
    assert parsed_bad_arms is None and arms_err == 'arms.list must be a list'
    _, parsed, _, err = compiler.parse_decision_reply(
        'schema: intent.decision/1\nobligations:\n  - id: O1\n    from: {origin: kind, item: DECLARE}\n    depends_on: 123\n'
    )
    assert err is None and parsed is not None and parsed['obligations'][0]['depends_on'] == 123
    _, parsed_str_dep, _, err_str = compiler.parse_decision_reply(
        'schema: intent.decision/1\nobligations:\n  - id: O1\n    from: {origin: kind, item: DECLARE}\n    depends_on: N-foo\n'
    )
    assert err_str is None and parsed_str_dep is not None and parsed_str_dep['obligations'][0]['depends_on'] == 'N-foo'

    async def invoke_bad_scope(prompt: str, system: str) -> dict[str, Any]:
        return {'text': '```yaml\nschema: intent.decision/1\nrequest_id: muse-nvfp4-preload\nscope: "oops"\n```'}

    status = asyncio.run(
        compiler.compile_intent(_preload_request()['description'], tmp_path / 'run-bad-scope', ontology_dir=ONTO_DIR, invoke=invoke_bad_scope, rounds=1)
    )
    assert status['state'] == 'failed'


def test_repo_policy_strip_git_suffix_and_extract_engine_name():
    """repo_policy is the single authority for case-insensitive .git stripping and engine_name extraction."""
    with _script_module('repo_policy') as policy:
        assert policy.strip_git_suffix('https://github.com/org/repo.GIT/') == 'https://github.com/org/repo'
        assert policy.strip_git_suffix('https://github.com/org/repo.Git') == 'https://github.com/org/repo'
        assert policy.strip_git_suffix('https://github.com/org/repo.git.git') == 'https://github.com/org/repo'

        extract = policy.extract_engine_name
        assert extract('https://github.com/ggml-org/llama.cpp.GIT/') == 'llama.cpp'
        assert extract('https://github.com/org/repo.git.git') == 'repo'
        assert extract('git@host:llama.cpp.git') == 'llama.cpp'
        assert extract('git@host:llama.cpp') == 'llama.cpp'
        assert extract('local://my-engine') == 'my-engine'
        for bad in (
            'https://github.com/org/.git',
            'https://github.com/org/.git/',
            'https://github.com/.GIT',
            'https://github.com/.git.git',
            'https://github.com/%2eGIT',
            'git@host:org/.git',
            'git@host:.GIT',
            'git@host:.git.git',
        ):
            assert policy.is_valid_repository(bad) is False, bad
            assert extract(bad) == '', bad


def test_ground_core_heldout_inventory_tail_headings_and_git_hash(tmp_path: Path):
    """P1-04 + held-out typo + untracked file hash + origin stripping."""
    with _script_module('ground_core') as ground, _script_module('grounding_checks') as gc:
        onto = tmp_path / 'onto'
        held = onto / 'validation' / 'held-out'
        held.mkdir(parents=True)
        _dump_yaml(held / 'inv.yaml', {'kind': 'engine_inventory', 'engine': 'demo-eng', 'revision': '11111111aaaa'})
        _dump_yaml(held / 'check-a-11111111.yaml', {'kind': 'engine_map', 'engine': 'demo-eng', 'revision': '11111111bbbb'})
        _dump_yaml(held / 'check-z-22222222.yaml', {'kind': 'engine_map', 'engine': 'demo-eng', 'revision': '22222222cccc'})
        _dump_yaml(held / 'revless.yaml', {'kind': 'engine_inventory', 'engine': 'demo-eng'})

        inv_doc, map_doc = ground.load_engine_inventory(onto, 'demo-eng', '22222222cccc')
        assert inv_doc is not None and map_doc is not None and map_doc['revision'] == '22222222cccc'
        assert ground.load_engine_inventory(onto, '', '22222222cccc') == (None, None)
        ws_inv, _ = ground.load_engine_inventory(onto, 'demo-eng', '   ')
        assert ws_inv == inv_doc

        contradict = tmp_path / 'contradict'
        contradict.mkdir()
        _dump_yaml(contradict / 'check-11112222-wrong.yaml', {'kind': 'engine_map', 'engine': 'demo-eng', 'revision': 'deadbeef99999999'})
        _dump_yaml(contradict / 'check-z-11112222-good.yaml', {'kind': 'engine_map', 'engine': 'demo-eng', 'revision': '11112222aaaa'})
        matched_doc, matched_rev = gc.find_engine_doc([contradict], 'demo-eng', 'demo-eng', 'aaaaaaaa1111', is_map=True, inv_rev='11112222aaaa')
        assert matched_doc is not None and matched_rev == '11112222aaaa'

        # P1-04: integer-numbered heading after Acknowledgments kept in chunks; punctuated reference list skipped.
        assert ground.BODY_AFTER_TAIL_RE.match('6. Limitations') is not None
        assert ground.BODY_AFTER_TAIL_RE.match('1. Smith, J. Faster decoding. 2024.') is None
        md_text = (
            '# Title\n\n## Method\nMain body text.\n\n5. Acknowledgments\nThanks to reviewers.\n\n'
            '6. Limitations\nMemory budget remains 16 GiB.\n\n## References\n1. Smith, J. Faster decoding. 2024.\n'
        )
        payload = ground._chunk_payload({'id': 'doc-tail', 'role': 'paper'}, md_text, None)
        chunk_text = '\n'.join(c['text'] for c in payload['chunks'])
        assert 'Memory budget remains 16 GiB.' in chunk_text
        assert 'Smith, J.' not in chunk_text
        assert payload.get('skipped_tail') is not None

        # Real temp git repo: origin_url stored stripped & untracked file content changes hash.
        repo = tmp_path / 'git-eng'
        repo.mkdir()
        subprocess.run(['git', 'init', str(repo)], check=True, capture_output=True)
        subprocess.run(['git', '-C', str(repo), 'config', 'user.email', 't@example.com'], check=True, capture_output=True)
        subprocess.run(['git', '-C', str(repo), 'config', 'user.name', 'Test'], check=True, capture_output=True)
        (repo / 'README.md').write_text('init\n', encoding='utf-8')
        subprocess.run(['git', '-C', str(repo), 'add', 'README.md'], check=True, capture_output=True)
        subprocess.run(['git', '-C', str(repo), 'commit', '-m', 'init'], check=True, capture_output=True)
        subprocess.run(['git', '-C', str(repo), 'remote', 'add', 'origin', 'https://github.com/ggml-org/llama.cpp.git'], check=True, capture_output=True)
        untracked = repo / 'u.txt'
        untracked.write_text('v1', encoding='utf-8')
        meta1, _, _ = ground._inspect_code_dir({'id': 'eng', 'role': 'local_project', 'path': str(repo)}, tmp_path)
        assert meta1['origin_url'] == 'https://github.com/ggml-org/llama.cpp'
        untracked.write_text('v2-changed-content', encoding='utf-8')
        meta2, _, _ = ground._inspect_code_dir({'id': 'eng', 'role': 'local_project', 'path': str(repo)}, tmp_path)
        assert meta1['tree_or_diff_sha256'] != meta2['tree_or_diff_sha256']


def test_ground_core_normalize_prose_and_scalar_dataset(tmp_path: Path):
    """Unversioned code_dir yields local://<id>, source=None safe, prose paths caught, scalar JSON partial."""
    with _script_module('ground_core') as ground:
        ws = ground.load_so_check(ONTO_DIR).Workspace(ONTO_DIR)
        norm_local, _ = ground.normalize_request(
            {
                'format': 'factory.task-input/1',
                'requirements_id': 'local-req',
                'objective': 'Improve latency.',
                'subject': {'engine': {'revision': 'local-unversioned'}},
            },
            ws,
            MUSE_TARGET,
            workspace_resources={'code_dir': {'id': 'my-local', 'is_git': False}},
        )
        assert norm_local['source']['repository'] == 'local://my-local'
        norm_none_src, _ = ground.normalize_request(
            {'origin': 'test', 'description': 'Improve latency.', 'target': {'model': 'Muse', 'hardware': 'DGX Spark'}, 'source': None},
            ws,
            MUSE_TARGET,
            engine_repo=PINNED_REPO,
            engine_rev=PINNED_REV,
        )
        assert norm_none_src['source']['repository'] == PINNED_REPO
        for payload in (
            {'acceptance_criteria': ['check /home/alice/out.json']},
            {'constraints': {'notes': ['use /opt/secret/bin']}},
            {'execution_constraints': {'allowed_effects': ['/var/secret/token']}},
            {'target': {'hardware': 'C:\\Users\\alice\\hw'}},
        ):
            with pytest.raises(ground.PreflightError):
                ground.check_request_prose(payload)
        ds_path = tmp_path / 'scalar.json'
        ds_path.write_text('42', encoding='utf-8')
        ds_meta = ground._extract_dataset({'id': 'ds-s', 'role': 'quality_eval', 'path': str(ds_path)}, tmp_path)[0]
        assert ds_meta['record_count'] == 1 and ds_meta['usage_scope'] == 'partial'


def test_grounding_checks_evidence_url_matching_sentinels_and_fact_parity():
    """P1-07/P1-08: engine_matches_build URL/SCP rules (no sys.modules leak), sentinel parity, and grounding_checks fixes."""
    had_rp = 'repo_policy' in sys.modules
    prev_rp = sys.modules.pop('repo_policy', None)
    try:
        with _script_module('grounding_checks', add_scripts_to_path=False) as gc:
            # P1-07: valid URL/SCP matches; malformed/extended/unrelated rejected; repo_policy not leaked.
            assert gc.engine_matches_build('llama.cpp', 'https://github.com/ggml-org/llama.cpp.git + DEADBEEF1234') is True
            assert gc.engine_matches_build('llama.cpp', 'git@github.com:ggml-org/llama.cpp.git + DEADBEEF1234') is True
            assert gc.engine_matches_build('llama.cpp', '使用llama.cpp进行校验') is True
            for bad_build in (
                'https://github.com/ggml-org/llama.cpp.git+other + DEADBEEF1234',
                'https://github.com/ggml-org/llama.cpp+other + DEADBEEF1234',
                'https://github.com/ggml-org/llama.cpp%2Fblob%2Fmain + DEADBEEF1234',
                'https://github.com/ggml-org/llama.cpp/blob/main/a.cpp + DEADBEEF1234',
                'https://github.com/ggml-org/llama.cpp?ref=main + DEADBEEF1234',
                'ollama + abcdef123456',
                'src/llama.cpp',
                'llama.cpp.gguf',
            ):
                assert gc.engine_matches_build('llama.cpp', bad_build) is False, bad_build
            assert gc.engine_matches_build('', 'vllm + DEADBEEF1234') is False
            assert gc.engine_matches_build('.git', 'vllm + DEADBEEF1234') is False
            assert 'repo_policy' not in sys.modules
    finally:
        if had_rp:
            sys.modules['repo_policy'] = prev_rp
        else:
            sys.modules.pop('repo_policy', None)

    with _script_module('grounding_checks') as gc, _script_module('ground_core') as ground:

        class _WS:
            def __init__(self, ev):
                self._ev = ev

            def of_kind(self, kind):
                return list(self._ev.values()) if kind == 'evidence' else []

        ws_ev = _WS({
            'ev-ollama': {'id': 'ev-ollama', 'engine_build_digest': 'ollama + abcdef123456', 'measured_under': {'model': 'Demo', 'hardware': 'DGX Spark', 'environment': 'lab'}, 'verifies': ['t#tok_s']},
            'ev-upper': {'id': 'ev-upper', 'engine_build_digest': 'vllm + DEADBEEF1234', 'measured_under': {'model': 'Demo', 'hardware': 'DGX Spark', 'environment': 'lab'}, 'verifies': ['t#tok_s']},
        })
        target = {'given': {'hardware': 'DGX Spark', 'model': 'Demo', 'environment': 'lab'}, 'requirements': {}}
        assert 'engine' in ground.screen_evidence(ws_ev, target, 't', '', 'abcdef123456', ['tok_s'])[0]['fails']
        assert 'engine' in ground.screen_evidence(ws_ev, target, 't', 'llama', 'abcdef123456', ['tok_s'])[0]['fails']
        upper_row = [r for r in ground.screen_evidence(ws_ev, target, 't', 'vllm', 'deadbeef1234', ['tok_s']) if r['evidence'] == 'ev-upper'][0]
        assert 'revision' not in upper_row['fails'] and 'engine' not in upper_row['fails']

        # P1-08: shared sentinel grammar across grounding_checks and requirements.
        for sentinel in ('none', 'NONE', 'none: unavailable', 'none (not recorded)', 'none yet', '   '):
            assert gc.is_none_sentinel(sentinel) is True, sentinel
            assert gc.norm_report_ref(sentinel) == (None, []), sentinel
            assert req._normalize_report_ref(sentinel) is None, sentinel
        for valid_id in ('nonempty-run', 'none-baseline-1', 'none_1', 'run-42'):
            assert gc.is_none_sentinel(valid_id) is False, valid_id
            assert gc.norm_report_ref(valid_id) == (valid_id, []), valid_id
            assert req._normalize_report_ref(valid_id) == {'ref': valid_id}, valid_id

        _, feat_errs = gc.norm_features([{'id': 'f1', 'default_on': 'false'}])
        assert feat_errs
        model_obj = {'id': 'm', 'statements': [{'property': 'pack_id', 'value': 'onto-pack'}, {'property': 'quant', 'value': 'Q4_K_M'}]}
        facts, f_errs = gc.extract_grounding_facts(
            {'objective': 'not-a-dict', 'grounding': {'model': {'pack_id': 'override-pack', 'pack_manifest_sha256': 'SHA256:' + 'A' * 64, 'packs': 42}, 'measurement': {'shared_stock_policy': '  reuse  '}}},
            {}, model_obj, {},
        )
        assert any('packs' in msg for _, msg in f_errs)
        assert facts['measurement']['shared_stock_policy'] == 'reuse'
        gc_errs: list[tuple[str, str, str]] = []
        gc.check_grounding(
            {'contract': {'disposition': 'resolved', 'state': 'ready'}, 'open': {'undecided': []}, 'subject': {'engine': {'revision': PINNED_REV}, 'machine': {}, 'model': {'pack_id': 'override-pack', 'pack_manifest_sha256': 'a' * 64}}, 'measurement': {'shared_stock_policy': 'reuse', 'arms': []}, 'objective': {'features': []}},
            {'objective': 'not-a-dict', 'grounding': {'model': {'pack_id': 'override-pack', 'pack_manifest_sha256': 'SHA256:' + 'A' * 64}, 'measurement': {'shared_stock_policy': '  reuse  '}}},
            {}, model_obj, {}, PINNED_REV, lambda *a: gc_errs.append(a),
        )
        assert not any(k in msg for _, _, msg in gc_errs for k in ('quant', 'pack_manifest_sha256', 'shared_stock_policy'))


def test_assemble_core_and_sheet_core_root_fixes(tmp_path: Path):
    """P2-05 + .GIT engine_name, screened_summary, dup scope.parts, code_dir counts, auto_needs, stock_report_ref, sheet_core misfit."""
    with _script_module('assemble_core') as asm, _script_module('sheet_core') as sheet, _script_module('ground_core') as ground:
        work = tmp_path / 'asm-git'
        g = _run_cli('ground', '--text', _preload_request()['description'], '--id', 'muse-nvfp4-preload', '--repo', 'https://github.com/ggml-org/llama.cpp.GIT', '--revision', PINNED_REV, '--out-dir', str(work))
        assert g.returncode == 0, g.stderr
        dec = _preload_decision()
        _dump_yaml(work / 'decision.yaml', dec)
        ok, errs = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', work / 'decision.yaml', work / 'contract.yaml')
        assert ok, errs
        contract = yaml.safe_load((work / 'contract.yaml').read_text(encoding='utf-8'))
        assert contract['subject']['engine']['name'] == 'llama.cpp'

        orig_screen = ground.screen_evidence
        try:
            asm.ground.screen_evidence = lambda *a, **kw: [
                {'evidence': 'ev/comp-1', 'model': 'Muse', 'fails': []},
                *[{'evidence': f'ev/nc-{i}', 'model': 'Other', 'fails': ['model']} for i in range(4)],
            ]
            out_ev = work / 'contract-ev.yaml'
            ok_ev, errs_ev = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', work / 'decision.yaml', out_ev)
            assert ok_ev, errs_ev
            n_base = {n['id']: n for n in yaml.safe_load(out_ev.read_text(encoding='utf-8'))['open']['needs']}['N-baseline']
            assert '1 comparable' in n_base['screened_summary']
        finally:
            asm.ground.screen_evidence = orig_screen

        # Duplicate scope.parts and P2-05 duplicate extra_needs / extra_undecided rejected before dict conversion.
        dec_dup = copy.deepcopy(dec)
        dec_dup['scope']['parts'].append(copy.deepcopy(dec_dup['scope']['parts'][0]))
        _dump_yaml(work / 'decision-dup.yaml', dec_dup)
        ok_dup, errs_dup = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', work / 'decision-dup.yaml', work / 'contract-dup.yaml')
        assert not ok_dup and errs_dup

        dec_dup_en = copy.deepcopy(dec)
        dec_dup_en.setdefault('extra_needs', []).append(copy.deepcopy(dec_dup_en['extra_needs'][0]))
        _dump_yaml(work / 'decision-dup-en.yaml', dec_dup_en)
        ok_den, errs_den = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', work / 'decision-dup-en.yaml', work / 'contract-den.yaml')
        assert not ok_den and any('/extra_needs/' in e and 'duplicate' in e.lower() for e in errs_den), errs_den

        dec_dup_eu = copy.deepcopy(dec)
        eu_item = {'id': 'U-dup-test', 'in': 'the request', 'about': ['scope'], 'says': ['s'], 'question': 'q', 'owner': 'owner'}
        dec_dup_eu.setdefault('extra_undecided', []).extend([eu_item, copy.deepcopy(eu_item)])
        _dump_yaml(work / 'decision-dup-eu.yaml', dec_dup_eu)
        ok_deu, errs_deu = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', work / 'decision-dup-eu.yaml', work / 'contract-deu.yaml')
        assert not ok_deu and any('/extra_undecided/' in e and 'duplicate' in e.lower() for e in errs_deu), errs_deu

        # Schema-valid code_dir missing counts safe; extra_needs cannot clobber auto N-baseline; stock_report_ref='none' ok.
        req_cd = json.loads((work / 'request.json').read_text(encoding='utf-8'))
        req_cd['workspace_resources'] = {'code_dir': {'id': 'eng-cd', 'role': 'local_project', 'is_git': True, 'dirty': True}}
        (work / 'request-cd.json').write_text(json.dumps(req_cd), encoding='utf-8')
        assert asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request-cd.json', work / 'decision.yaml', work / 'contract-cd.yaml')[0]

        dec_en = copy.deepcopy(dec)
        dec_en.setdefault('extra_needs', []).append({'id': 'N-baseline', 'need': 'description', 'met': False, 'says': 'custom note', 'settled_by': 'manual note'})
        _dump_yaml(work / 'decision-en.yaml', dec_en)
        asm.ground.screen_evidence = lambda *a, **kw: [{'evidence': 'ev/comp-1', 'model': 'Muse', 'fails': []}]
        try:
            ok_en, errs_en = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', work / 'decision-en.yaml', work / 'contract-en.yaml')
            assert ok_en, errs_en
            nb_en = {n['id']: n for n in yaml.safe_load((work / 'contract-en.yaml').read_text(encoding='utf-8'))['open']['needs']}['N-baseline']
            assert nb_en['met'] is True and nb_en['need'] == 'evidence'
        finally:
            asm.ground.screen_evidence = orig_screen

        dec_srr = copy.deepcopy(dec)
        dec_srr['arms']['stock_report_ref'] = 'none'
        _dump_yaml(work / 'decision-srr.yaml', dec_srr)
        assert asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', work / 'decision-srr.yaml', work / 'contract-srr.yaml')[0]

        # sheet_core: string checkpoint, misfit does_not_fit.allocatable=0 (real zero-division path), size_bytes, joined reference_evidence.
        c_sheet = copy.deepcopy(contract)
        c_sheet['subject']['model']['checkpoint'] = 'muse-ckpt-str'
        c_sheet['subject']['model']['files'] = [{'name': 'shard-0.gguf', 'size_bytes': 1234, 'sha256': 'a' * 64}]
        c_sheet['subject']['misfit'] = [{
            'id': 'M1',
            'what': {'data': 'weights', 'size': {'value': 100, 'unit': 'GiB', 'status': 'estimated'}},
            'does_not_fit': {'pool': 'gpu_vram', 'allocatable': {'value': 0, 'unit': 'GiB'}},
        }]
        c_sheet['measurement']['reference_evidence'] = ['ev/comp-1', 'ev/comp-2']
        sheet_in, sheet_out = work / 'sheet-in.yaml', work / 'sheet-out.txt'
        _dump_yaml(sheet_in, c_sheet)
        sheet.render_sheet(sheet_in, sheet_out)
        rendered = sheet_out.read_text(encoding='utf-8')
        assert 'muse-ckpt-str' in rendered and '1234' in rendered
        assert 'allocatable 0 GiB' in rendered
        assert "['ev/comp-1'" not in rendered and 'ev/comp-1' in rendered and 'ev/comp-2' in rendered


def test_check_core_repo_urls_cjk_used_json_out_and_real_numeric_pins(tmp_path: Path):
    """P1-02/P1-03/P1-07/P2-01: rc==0 repo variance, URL spoofs blocked, CJK USED boundary, --json-out, and real ontology numeric pins."""
    work = tmp_path / 'chk'
    _ground_preload(work)
    _dump_yaml(work / 'decision.yaml', _preload_decision())
    with _script_module('assemble_core') as asm:
        ok, errs = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', work / 'decision.yaml', work / 'contract.yaml')
        assert ok, errs
    base_contract = yaml.safe_load((work / 'contract.yaml').read_text(encoding='utf-8'))

    # False-green defect #1 fixed: real ground -> assemble -> check_core with .GIT/ variance MUST exit 0,
    # while mismatched contract vs request repo STILL fails [SOURCE].
    var_work = tmp_path / 'chk-git-var'
    assert _run_cli(
        'ground', '--text', _preload_request()['description'],
        '--id', 'muse-nvfp4-preload',
        '--repo', 'https://github.com/ggml-org/llama.cpp.GIT/',
        '--revision', PINNED_REV, '--out-dir', str(var_work),
    ).returncode == 0
    _dump_yaml(var_work / 'decision.yaml', _preload_decision())
    with _script_module('assemble_core') as asm:
        ok_var, errs_var = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, var_work / 'request.json', var_work / 'decision.yaml', var_work / 'contract.yaml')
        assert ok_var, errs_var
    var_contract = yaml.safe_load((var_work / 'contract.yaml').read_text(encoding='utf-8'))
    var_contract['obligations'][0]['statement'] = 'Compare Llama.cpp runs.'
    var_contract['subject']['model']['checkpoint'] = {'value': 'm', 'files': [{'name': 'model-00001-of-00002.gguf', 'sha256': 'a' * 64}]}
    _dump_yaml(var_work / 'contract.yaml', var_contract)
    var_json = var_work / 'check.json'
    proc_ok = _run_check_core(var_work / 'request.json', var_work / 'contract.yaml', var_work / 'check.txt', json_out=var_json)
    assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
    assert json.loads(var_json.read_text(encoding='utf-8')) == []

    def _run_case(label: str, mutator) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
        c = copy.deepcopy(base_contract)
        mutator(c)
        cp = work / f'{label}.yaml'
        jp = work / f'{label}.json'
        _dump_yaml(cp, c)
        proc = _run_check_core(work / 'request.json', cp, work / f'{label}.check.txt', json_out=jp)
        data = json.loads(jp.read_text(encoding='utf-8'))
        return proc, data

    proc_mismatch, json_mismatch = _run_case(
        'repo_mismatch',
        lambda c: c['subject']['engine'].__setitem__('repository', 'https://github.com/ggml-org/llama.cpp.GIT/'),
    )
    assert proc_mismatch.returncode != 0
    assert any(f['tag'] == 'SOURCE' and f['path'] == '/subject/engine' for f in json_mismatch), json_mismatch

    # P1-07 negative controls: extended/encoded URLs and files MUST fail [FORBIDDEN].
    for idx, bad_text in enumerate((
        'edit src/llama.cpp directly',
        'ship llama.cpp.gguf artifact',
        'run llama.cpp.py helper',
        'see https://github.com/ggml-org/llama.cpp/blob/main/a.cpp',
        'see https://github.com/ggml-org/llama.cpp.git+other',
        'see https://github.com/ggml-org/llama.cpp+other',
        'see https://github.com/ggml-org/llama.cpp%2Fblob%2Fmain%2FREADME',
        'see git@github.com:ggml-org/llama.cpp.git+other',
    )):
        proc_bad, json_bad = _run_case(f'forbid_{idx}', lambda c, t=bad_text: c['obligations'][0].__setitem__('statement', t))
        assert proc_bad.returncode != 0
        assert any(f['tag'] == 'FORBIDDEN' for f in json_bad), f'{bad_text} bypassed FORBIDDEN: {json_bad}'

    # P2-01: CJK text surrounding calibration satisfies [USED]; recalibration/calibration_set fail with structured metadata.
    cjk_dec = _preload_decision()
    cjk_dec['scope']['parts'].append({'node_type': 'calibration', 'role': 'relied_on', 'why': 'CJK test.'})
    cjk_dec['obligations'][0]['statement'] += ' 使用calibration进行校验'
    cjk_dec_p = work / 'decision-cjk.yaml'
    cjk_con_p = work / 'contract-cjk.yaml'
    cjk_json_p = work / 'used_cjk.json'
    _dump_yaml(cjk_dec_p, cjk_dec)
    with _script_module('assemble_core') as asm:
        ok_cjk, errs_cjk = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', cjk_dec_p, cjk_con_p)
        assert ok_cjk, errs_cjk
    proc_cjk = _run_check_core(work / 'request.json', cjk_con_p, work / 'used_cjk.check.txt', json_out=cjk_json_p)
    assert proc_cjk.returncode == 0, proc_cjk.stdout + proc_cjk.stderr
    assert json.loads(cjk_json_p.read_text(encoding='utf-8')) == []

    used_dec = _preload_decision()
    used_dec['scope']['parts'].append({'node_type': 'calibration', 'role': 'relied_on', 'why': 'Boundary test.'})
    used_dec['obligations'][0]['statement'] += ' Skip recalibration and calibration_set.'
    used_dec_p = work / 'decision-used.yaml'
    used_con_p = work / 'contract-used.yaml'
    used_json_p = work / 'used_boundary.json'
    _dump_yaml(used_dec_p, used_dec)
    with _script_module('assemble_core') as asm:
        ok_used, errs_used = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, work / 'request.json', used_dec_p, used_con_p)
        assert ok_used, errs_used
    proc_used = _run_check_core(work / 'request.json', used_con_p, work / 'used_boundary.check.txt', json_out=used_json_p)
    json_used = json.loads(used_json_p.read_text(encoding='utf-8'))
    assert proc_used.returncode != 0
    assert any(f['tag'] == 'USED' and f.get('node_type') == 'calibration' and f.get('role') == 'relied_on' for f in json_used), json_used

    # Duplicate obligation IDs and empty quote rejected.
    _, json_dup = _run_case('dup_ob', lambda c: c['obligations'].append(copy.deepcopy(c['obligations'][0])))
    assert any(f['tag'] == 'SOURCE' and 'duplicate' in f['message'].lower() for f in json_dup), json_dup
    _, json_q = _run_case('empty_quote', lambda c: c['obligations'][0].__setitem__('from', {'origin': 'request', 'quote': ''}))
    assert any(f['tag'] == 'SOURCE' for f in json_q), json_q

    # P1-03 with REAL non-None ontology numeric pins (bluezone-sm89 c-mem=16376 MiB, granite c-context=4096 tokens).
    with _script_module('so_check', path=ONTO_DIR / 'tools' / 'so_check.py') as so_check, _script_module('check_core') as check_mod:
        ws = so_check.Workspace(ONTO_DIR)
        bz_reqs = {r['id']: r for r in ws.objects[BLUEZONE_TARGET]['contract']['requirements']}
        gr_reqs = {r['id']: r for r in ws.objects[GRANITE_TARGET]['contract']['requirements']}
        assert check_mod._requirement_numeric_pin(bz_reqs['c-mem'], ws.quantities) is not None
        assert check_mod._requirement_numeric_pin(gr_reqs['c-context'], ws.quantities) is not None

        def _check_pin(rel: str, against: str, rid: str, rmeta: dict[str, Any]) -> list[tuple[str, str, str]]:
            out: list[tuple[str, str, str]] = []
            check_mod._check_numeric_bound(
                {'bound': {'relation': rel, 'basis': 'absolute', 'against': against}},
                '/obligations/0', rid, rmeta, ws.quantities, lambda *a: out.append(a),
            )
            return out

        # Equal and stricter (spaced + hyphenated) pass; weaker and incompatible fail.
        for ok_against in ('16376 MiB', '16376-MiB cap', '12000 MiB', '12000-MiB cap', '16376 MiB (100% of VRAM)', '4096-token budget'):
            assert _check_pin('at_most', ok_against, 'c-mem', bz_reqs['c-mem']) == [], ok_against
        for bad_against in ('32768 MiB', '32768-MiB cap', '50 ms'):
            assert _check_pin('at_most', bad_against, 'c-mem', bz_reqs['c-mem']), bad_against

        for ok_ctx in ('4096 tokens', '4096-token budget', '8192 tokens', '8192-token budget'):
            assert _check_pin('at_least', ok_ctx, 'c-context', gr_reqs['c-context']) == [], ok_ctx
        for bad_ctx in ('1024 tokens', '1024-token budget', '50 ms'):
            assert _check_pin('at_least', bad_ctx, 'c-context', gr_reqs['c-context']), bad_ctx


def test_intent_compile_cli_stale_cleanup_digest_merge_lock_and_ground_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CLI verify removes stale artifacts (incl. check.json on assembly fail), merges receipts, fails on lock, guards ground."""
    work = tmp_path / 'cli'
    _ground_preload(work)
    _dump_yaml(work / 'decision.yaml', _preload_decision())
    assert _run_cli('verify', '--work-dir', str(work)).returncode == 0
    assert (work / 'contract.yaml').is_file() and (work / 'sheet.txt').is_file() and (work / 'check.json').is_file()

    # Append unused calibration part -> verify fails, removes stale contract.yaml/sheet.txt, writes fresh check.json.
    bad_dec = _preload_decision()
    bad_dec['scope']['parts'].append({'node_type': 'calibration', 'role': 'relied_on', 'why': 'Unused.'})
    _dump_yaml(work / 'decision.yaml', bad_dec)
    assert _run_cli('verify', '--work-dir', str(work)).returncode != 0
    assert not (work / 'contract.yaml').exists()
    assert not (work / 'sheet.txt').exists()
    assert any(f.get('tag') == 'USED' and f.get('node_type') == 'calibration' for f in json.loads((work / 'check.json').read_text(encoding='utf-8')))

    # Broken decision (assembly fail) must remove stale check.json too.
    (work / 'decision.yaml').write_text('schema: wrong/1\n', encoding='utf-8')
    assert _run_cli('verify', '--work-dir', str(work)).returncode != 0
    assert not (work / 'check.json').exists()

    with _script_module('intent_compile', path=COMPILER_CLI) as ic_cli:
        digest_work = tmp_path / 'digest-work'
        chunks_dir = digest_work / 'extracted_docs'
        chunks_dir.mkdir(parents=True)
        chunks_path = chunks_dir / 'doc-a.chunks.json'
        chunks_path.write_text(json.dumps({
            'doc_id': 'doc-a',
            'role': 'design_spec',
            'digest_template': 'spec_constraints',
            'chunks': [
                {'chunk_id': 'C1', 'locator': 'section 1', 'text': 'Latency target is 5 ms.', 'hard_signal_count': 2, 'hard_signals': ['5 ms', 'latency']},
                {'chunk_id': 'C2', 'locator': 'section 2', 'text': 'Memory cap is 24 GiB.', 'hard_signal_count': 2, 'hard_signals': ['24 GiB', 'memory']},
            ],
        }), encoding='utf-8')
        d1, d2 = tmp_path / 'd1.json', tmp_path / 'd2.json'
        d1.write_text(json.dumps({'schema': 'intent.resource-digest/1', 'doc_id': 'doc-a', 'template': 'spec_constraints', 'chunks_covered': ['C1'], 'items': [{'chunk_id': 'C1', 'locator': 'section 1', 'category': 'numeric_bound', 'statement': 'Latency target is 5 ms.', 'verbatim_quote': 'Latency target is 5 ms.'}]}), encoding='utf-8')
        d2.write_text(json.dumps({'schema': 'intent.resource-digest/1', 'doc_id': 'doc-a', 'template': 'spec_constraints', 'chunks_covered': ['C2'], 'items': [{'chunk_id': 'C2', 'locator': 'section 2', 'category': 'numeric_bound', 'statement': 'Memory cap is 24 GiB.', 'verbatim_quote': 'Memory cap is 24 GiB.'}]}), encoding='utf-8')
        assert _run_cli('check-digest', '--work-dir', str(digest_work), '--digest', str(d1)).returncode == 0
        assert _run_cli('check-digest', '--work-dir', str(digest_work), '--digest', str(d2)).returncode == 0
        receipt = json.loads((chunks_dir / 'doc-a.receipt.json').read_text(encoding='utf-8'))
        assert receipt['covered_chunks'] == ['C1', 'C2'] and receipt['uncovered_hard_signal_chunks'] == [] and receipt['verified_items'] == 2
        assert _run_cli('check-digest', '--work-dir', str(digest_work), '--digest', str(d2)).returncode == 0
        assert json.loads((chunks_dir / 'doc-a.receipt.json').read_text(encoding='utf-8'))['verified_items'] == 2

        lock_file = chunks_dir / 'doc-a.read.lock'
        lock_file.write_text(str(os.getpid()), encoding='utf-8')
        os.utime(lock_file, None)
        with pytest.raises(RuntimeError, match='Timed out acquiring read lock'):
            ic_cli._record_read(chunks_path, 'doc-a', ['C1'])
        lock_file.unlink(missing_ok=True)

        bad_chunks_dir = tmp_path / 'bad-ig'
        (bad_chunks_dir / 'extracted_docs' / 'bad.chunks.json').mkdir(parents=True)
        assert ic_cli._ingestion_guard(bad_chunks_dir, True, False) != 0

    blank_out = tmp_path / 'blank-out'
    g_blank = _run_cli('ground', '--text', '   ', '--out-dir', str(blank_out))
    assert g_blank.returncode != 0 and 'Traceback' not in (g_blank.stderr + g_blank.stdout) and not (blank_out / 'request.json').exists()

    list_in = tmp_path / 'list.json'
    list_in.write_text('[]', encoding='utf-8')
    list_out = tmp_path / 'list-out'
    g_list = _run_cli('ground', '--input', str(list_in), '--out-dir', str(list_out))
    assert g_list.returncode != 0 and 'Traceback' not in (g_list.stderr + g_list.stdout) and not (list_out / 'request.json').exists()

    monkeypatch.setenv('FACTORY_INTENT_MAX_ROUNDS', '9')
    assert compiler.IntentRun(tmp_path / 'ir-rounds', ontology_dir=ONTO_DIR).status['rounds'] == 9


def test_requirements_delivery_cardinality_and_intent_http_guards(tmp_path: Path):
    """delivery cardinality aligns with verify, HTTP 400 redacts host paths, and 8.3/alias _write_uploads resolves."""
    work = tmp_path / 'deliv'
    _ground_preload(work)
    dec = _preload_decision()
    dec['delivery'] = {'min_deliveries': 1, 'max_deliveries': 1, 'mode': 'built', 'distinct': False}
    _dump_yaml(work / 'decision.yaml', dec)
    v = _run_cli('verify', '--work-dir', str(work))
    assert v.returncode == 0, v.stdout + v.stderr
    raw = (work / 'contract.yaml').read_bytes()
    doc = yaml.safe_load(raw.decode('utf-8'))
    assert req.problems(doc) == [] and req.grounding_problems(doc, raw_yaml=raw) == []

    doc_min2 = copy.deepcopy(doc)
    doc_min2['delivery']['min_deliveries'] = 2
    assert any(p.get('code') == 'delivery_cardinality_conflict' for p in req.grounding_problems(doc_min2))

    doc_off_cand = copy.deepcopy(doc)
    for arm in doc_off_cand['measurement']['arms']:
        if arm['id'] == 'off':
            arm['role'] = 'candidate'
    assert any(p.get('code') == 'delivery_cardinality_conflict' for p in req.grounding_problems(doc_off_cand))

    svc = FactoryIntentService(tmp_path / 'svc', ontology_dir=ONTO_DIR)
    app = FastAPI()
    attach_intent_routes(app, svc)
    client = TestClient(app, base_url='http://127.0.0.1', client=('127.0.0.1', 50000))
    resp = client.post(
        '/api/factory/intent/runs',
        headers={'Origin': 'http://127.0.0.1'},
        json={'description': 'Improve latency.', 'dimension_shape': 'C:\\Users\\alice\\secret'},
    )
    assert resp.status_code == 400 and 'alice' not in resp.text and 'Users' not in resp.text

    from jiuwenswarm.gateway.channel_manager.web import factory_intent_http as fih
    dest_dir = tmp_path / 'upload-target'
    dest_dir.mkdir()
    alias_dir = dest_dir
    if os.name == 'nt':
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(str(dest_dir), buf, 1024):
            alias_dir = Path(buf.value)
    ups = fih._uploads({'docs': [{'filename': 'note.md', 'content': 'hello'}]})
    written = fih._write_uploads(alias_dir, ups)
    assert written['docs'] and Path(written['docs'][0]['path']).is_file()


def test_task_input_schema_report_ref_matches_is_none_sentinel():
    from jsonschema import Draft202012Validator

    schema = json.loads((ONTO_DIR / 'compiler' / 'references' / 'task-input.schema.json').read_text(encoding='utf-8'))
    validator = Draft202012Validator({'$ref': '#/$defs/report_ref', '$defs': schema['$defs']})
    with _script_module('grounding_checks') as gc:
        for sample in (
            'nonempty-run',
            'none-baseline-1',
            'none_1',
            'nonefoo',
            'baseline-run-1',
            'none',
            'NONE',
            'NONE   ',
            'none: unavailable',
            'none (not recorded)',
            'none yet',
            '   ',
        ):
            expected_valid = not gc.is_none_sentinel(sample)
            assert validator.is_valid(sample) is expected_valid, f'{sample!r}: schema disagreed with is_none_sentinel'
