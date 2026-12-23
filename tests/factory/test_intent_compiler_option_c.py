"""Always-on behavioral tests and negative controls for Option C Intent Compiler guarantees."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from jsonschema import Draft202012Validator
import pytest
import yaml

from jiuwenswarm.factory import intent_compiler as compiler, requirements as req

REPO_ROOT = Path(__file__).resolve().parents[2]
ONTO_DIR = compiler.ontology_root()
COMPILER_CLI = ONTO_DIR / 'compiler' / 'intent_compile.py'
SCRIPTS_DIR = ONTO_DIR / 'compiler' / 'scripts'
SPECS_DIR = ONTO_DIR / 'examples' / 'specs'
PRELOAD = ONTO_DIR / 'compiler' / 'examples' / 'muse-nvfp4-preload'
MUSE_TARGET = 'spec/muse-spark-open-on-dgx-spark/target'
GRANITE_TARGET = 'spec/granite-4.0-h-tiny-on-bluezone-sm89/target'
PINNED_REPO = 'https://github.com/ggml-org/llama.cpp'
PINNED_REV = '9048bad8d6e3a0f9f1726e238e451181c7e02613'
STALE_REV = 'deadbeef12345678'

TASK_INPUT_SCHEMA_PATH = ONTO_DIR / 'compiler' / 'references' / 'task-input.schema.json'
CONTRACT_SCHEMA_PATH = ONTO_DIR / 'compiler' / 'references' / 'contract.schema.json'
PLANNER_SCHEMA_PATH = REPO_ROOT / 'jiuwenswarm' / 'factory' / 'schemas' / 'intent-contract-2.schema.json'
CHECKS_YAML_PATH = ONTO_DIR / 'compiler' / 'references' / 'checks.yaml'


@contextlib.contextmanager
def _script_module(name: str, *, path: Path | None = None):
    target_path = path or (SCRIPTS_DIR / f'{name}.py')
    saved_path = list(sys.path)
    mod_name = f'_optc_{name}'
    had_mod = mod_name in sys.modules
    prev_mod = sys.modules.get(mod_name)
    try:
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))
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
    json_out: Path,
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
    proc = subprocess.run(
        [
            sys.executable, '-B', str(SCRIPTS_DIR / 'check_core.py'),
            '--request', str(req_path),
            '--contract', str(contract_path),
            '--ontology', str(ONTO_DIR),
            '--out-check', str(out_check),
            '--json-out', str(json_out),
        ],
        env=_cli_env(),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=90,
        check=False,
    )
    findings = json.loads(json_out.read_text(encoding='utf-8'))
    return proc, findings


def _dump_yaml(path: Path, data: Any) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8', newline='\n')


def _preload_description() -> str:
    return json.loads((PRELOAD / 'request.json').read_text(encoding='utf-8'))['description']


def _preload_decision() -> dict[str, Any]:
    return copy.deepcopy(yaml.safe_load((PRELOAD / 'decision.yaml').read_text(encoding='utf-8')))


def _minimal_granite_improve_decision(request_id: str, *, output_verdict: dict[str, Any]) -> dict[str, Any]:
    """Build a minimal stale/fresh-compatible Granite `improve` decision omitting N-desc."""
    with _script_module('so_check', path=ONTO_DIR / 'tools' / 'so_check.py') as so_check:
        ws = so_check.Workspace(ONTO_DIR)
        spec = ws.objects[GRANITE_TARGET]
        reqs = spec['contract']['requirements']
    decode_rid = next(r['id'] for r in reqs if r.get('quantity') == 'decode_rate')
    peak_rid = next(r['id'] for r in reqs if r.get('quantity') == 'peak_memory')
    other_reqs = [r for r in reqs if r['id'] not in {decode_rid, peak_rid}]

    all_rids = [r['id'] for r in reqs]
    # Intentionally place IMPLEMENT BEFORE DECLARE to prove priority prefers DECLARE.
    obligations: list[dict[str, Any]] = [
        {
            'id': 'O1',
            'form': 'provide',
            'statement': 'Provide source patch against the inference engine kept off by default behind opt-in switches.',
            'from': {'origin': 'kind', 'item': 'IMPLEMENT'},
            'deliverable': {'kind': 'source_change'},
            'arms': ['changed'],
            'judged_by': 'inspection',
            'verdict': {'rule': 'Patch applies cleanly and preserves default-off opt-in gating.', 'instrument': 'diff inspector'},
            'depends_on': ['O2'],
        },
        {
            'id': 'O2',
            'form': 'provide',
            'statement': 'Declare which inference engine node types were changed.',
            'from': {'origin': 'kind', 'item': 'DECLARE'},
            'deliverable': {'kind': 'description'},
            'judged_by': 'inspection',
            'verdict': {'rule': 'Change description lists every touched node type.', 'instrument': 'ontology validator'},
        },
        {
            'id': 'O10',
            'form': 'provide',
            'statement': 'Build the patched inference engine for the target machine.',
            'from': {'origin': 'kind', 'item': 'BUILD'},
            'deliverable': {'kind': 'build'},
            'arms': ['changed'],
            'judged_by': 'inspection',
            'verdict': {'rule': 'Build succeeds for the target machine.', 'instrument': 'build harness'},
            'depends_on': ['O1'],
        },
        {
            'id': 'O3',
            'form': 'provide',
            'statement': 'Collect comparable evidence covering every target requirement.',
            'from': {'origin': 'kind', 'item': 'EVIDENCE'},
            'deliverable': {'kind': 'evidence', 'per_arm': True, 'verifies': all_rids},
            'arms': ['reference', 'changed'],
            'judged_by': 'inspection',
            'verdict': {'rule': 'Per-arm evidence records resolved settings and measured outcomes.', 'instrument': 'evidence validator'},
            'depends_on': ['O10'],
        },
        {
            'id': 'O4',
            'form': 'bound',
            'statement': f'Improve {decode_rid} above reference.',
            'from': {'origin': 'target_requirement', 'requirement': decode_rid, 'as': 'aim'},
            'observe': f'{decode_rid} across arms',
            'bound': {'relation': 'above_ref', 'basis': 'relative_to_ref', 'quantity': 'decode_rate', 'against': 'reference'},
            'arms': ['reference', 'changed'],
            'judged_by': 'measurement',
            'verdict': {'rule': 'Changed decode rate exceeds reference beyond repeatability spread.', 'instrument': 'benchmark harness'},
            'depends_on': ['O3', 'N-baseline'],
        },
        {
            'id': 'O5',
            'form': 'bound',
            'statement': f'Lower {peak_rid} below reference.',
            'from': {'origin': 'target_requirement', 'requirement': peak_rid, 'as': 'aim'},
            'observe': f'{peak_rid} across arms',
            'bound': {'relation': 'below_ref', 'basis': 'relative_to_ref', 'quantity': 'peak_memory', 'against': 'reference'},
            'arms': ['reference', 'changed'],
            'judged_by': 'measurement',
            'verdict': {'rule': 'Changed peak memory is below reference beyond repeatability spread.', 'instrument': 'memory sampler'},
            'depends_on': ['O3', 'N-baseline'],
        },
        {
            'id': 'O6',
            'form': 'invariant',
            'statement': 'Preserve output equivalence across arms.',
            'from': {'origin': 'output_level'},
            'observe': 'greedy output tokens across arms',
            'arms': ['reference', 'changed'],
            'judged_by': 'comparison',
            'verdict': output_verdict,
            'depends_on': ['O3', 'N-baseline'],
        },
        {
            'id': 'O7',
            'form': 'report',
            'statement': 'Review must-rules of declared changed parts.',
            'from': {'origin': 'node_type_rule', 'item': 'MUST-DECLARED'},
            'observe': 'declared part must-rules',
            'judged_by': 'review',
            'verdict': {'opinion': 'Confirm declared parts satisfy applicable must-rules.', 'reviewer': 'engineering reviewer'},
            'depends_on': ['O2'],
        },
        {
            'id': 'O8',
            'form': 'bound',
            'statement': 'Enabling opt-in switches activates candidate behavior.',
            'from': {'origin': 'kind', 'item': 'OPT-ON', 'quote': 'opt-in switches'},
            'observe': 'activation telemetry with opt-in switches enabled',
            'bound': {'relation': 'holds', 'basis': 'absolute'},
            'arms': ['reference', 'changed'],
            'judged_by': 'comparison',
            'verdict': {'rule': 'Opt-in switches activate the changed path.', 'instrument': 'activation comparator'},
            'depends_on': ['O3', 'N-baseline'],
        },
        {
            'id': 'O9',
            'form': 'invariant',
            'statement': 'Default-off arm matches reference greedy output.',
            'from': {'origin': 'kind', 'item': 'OPT-OFF'},
            'observe': 'default-off greedy output tokens',
            'arms': ['reference', 'changed'],
            'judged_by': 'comparison',
            'verdict': {'rule': 'Default-off tokens match reference.', 'instrument': 'token comparator'},
            'depends_on': ['O3', 'N-baseline'],
        },
    ]
    next_idx = 11
    for r in other_reqs:
        rid = r['id']
        if r.get('kind') == 'behavior':
            obligations.append({
                'id': f'O{next_idx}',
                'form': 'bound',
                'statement': f'Enforce behavior requirement {rid}.',
                'from': {'origin': 'target_requirement', 'requirement': rid},
                'observe': f'{rid} behavior across arms',
                'bound': {'relation': 'holds', 'basis': 'absolute'},
                'arms': ['reference', 'changed'],
                'judged_by': 'comparison',
                'verdict': {'rule': f'{rid} holds on the changed arm.', 'instrument': 'behavior check'},
                'depends_on': ['O3'],
            })
        elif r.get('kind') == 'pass_fail':
            qty = r.get('quantity')
            rel = 'at_most' if qty in ('memory_budget', 'peak_memory', 'ttft') else 'at_least'
            against = f'{r["value"]} {r["unit"]}' if r.get('value') not in (None, 'UNSET') and r.get('unit') else 'target threshold'
            obligations.append({
                'id': f'O{next_idx}',
                'form': 'bound',
                'statement': f'Meet pass_fail requirement {rid}.',
                'from': {'origin': 'target_requirement', 'requirement': rid},
                'observe': f'{rid} across arms',
                'bound': {'relation': rel, 'basis': 'absolute', 'quantity': qty, 'against': against},
                'arms': ['reference', 'changed'],
                'judged_by': 'measurement',
                'verdict': {'rule': f'{rid} satisfies {against}.', 'instrument': 'target check'},
                'depends_on': ['O3', 'N-baseline'],
            })
        else:
            obligations.append({
                'id': f'O{next_idx}',
                'form': 'report',
                'statement': f'Report {rid}.',
                'from': {'origin': 'target_requirement', 'requirement': rid},
                'observe': f'{rid} measurements',
                'arms': ['reference', 'changed'],
                'judged_by': 'measurement',
                'verdict': {'none': 'Target requests reporting without a threshold.', 'who_could': 'target owner'},
                'depends_on': ['O3'],
            })
        next_idx += 1

    return {
        'schema': 'intent.decision/1',
        'request_id': request_id,
        'objective': {
            'kind': 'improve',
            'in_target_terms': {
                'requirements': [decode_rid, peak_rid],
                'aims_at': 'Improve decode rate and lower peak memory.',
                'relation': 'above_ref',
                'observed_by': 'repeated matched measurements',
            },
        },
        'scope': {'parts': []},
        'arms': {
            'list': [
                {'id': 'reference', 'is': 'Unmodified engine.', 'settings': 'Matched weights and greedy decoding.'},
                {'id': 'changed', 'from': 'reference', 'settings': 'Enable opt-in optimization switches.'},
            ],
            'held_equal': ['model weights', 'prompt suite', 'sampling'],
            'recorded_settings': ['source revision', 'opt-in switch states'],
        },
        'obligations': obligations,
    }


def _stale_change_decision_without_ndesc(request_id: str) -> dict[str, Any]:
    dec = _preload_decision()
    dec['request_id'] = request_id
    for ob in dec['obligations']:
        if 'depends_on' in ob:
            ob['depends_on'] = [d for d in ob['depends_on'] if d != 'N-desc']
    return dec


def test_system_and_static_hints_are_target_agnostic():
    """Option C signal 1a: SYSTEM and static _TAG_REPAIR_HINTS carry zero target/model/ID literals."""
    forbidden = (
        'muse', 'granite', 'lfm', 'mimo', 'qwen', 'llama.cpp',
        'u-allowed', 'n-desc', 'n-local-diff', 'n-baseline',
        'opt_in_default_off', 'quality_score', 'memory-planning',
    )
    sys_low = compiler.SYSTEM.lower()
    for token in forbidden:
        assert token not in sys_low, f'forbidden literal {token!r} found in SYSTEM'
    hints_low = '\n'.join(compiler._TAG_REPAIR_HINTS.values()).lower()
    for token in forbidden:
        assert token not in hints_low, f'forbidden literal {token!r} found in _TAG_REPAIR_HINTS'

    compiler.clear_system_prompt_cache()
    sys_prompt = compiler.build_system_prompt(onto=ONTO_DIR)
    assert compiler.SYSTEM.strip() in sys_prompt
    assert len(sys_prompt.encode('utf-8')) >= 48_000
    default_user = compiler.build_prompt('request:\n  id: d\n', 'types: []\n', onto=ONTO_DIR, include_static_refs=True)
    lean_user = compiler.build_prompt('request:\n  id: d\n', 'types: []\n', onto=ONTO_DIR, include_static_refs=False)
    assert len(default_user.encode('utf-8')) - len(lean_user.encode('utf-8')) >= 45_000


def test_render_ground_constraints_and_repair_hints_across_all_targets(tmp_path: Path):
    """Option C signal 1b: real ground subprocess per target drives floor-aware constraints and _repair_hints()."""
    checks_doc = yaml.safe_load(CHECKS_YAML_PATH.read_text(encoding='utf-8'))
    target_files = sorted(SPECS_DIR.glob('*.target.yaml'))
    assert len(target_files) >= 6

    grounded_count = 0
    for spec_path in target_files:
        spec_doc = yaml.safe_load(spec_path.read_text(encoding='utf-8'))
        target_id = str(spec_doc['id'])
        if not target_id.startswith('spec/'):
            # Base profile (e.g. bluezone-sm89.target.yaml) is not a compilable `spec/.../target` ID.
            work_base = tmp_path / f'base-{target_id}'
            g_base = _run_cli(
                'ground', '--target', target_id,
                '--text', 'Improve decode throughput.', '--id', f't-{target_id}',
                '--repo', PINNED_REPO, '--revision', PINNED_REV, '--out-dir', str(work_base),
            )
            if g_base.returncode != 0:
                assert 'target' in (g_base.stdout + g_base.stderr).lower(), g_base.stdout + g_base.stderr
                continue
        work = tmp_path / target_id.replace('/', '_')
        g = _run_cli(
            'ground', '--target', target_id,
            '--text', 'Improve decode throughput and keep outputs valid.',
            '--id', 'optc-target-check',
            '--repo', PINNED_REPO, '--revision', PINNED_REV,
            '--out-dir', str(work),
        )
        assert g.returncode == 0, f'ground failed for {target_id}:\n{g.stdout}\n{g.stderr}'
        grounded_count += 1

        gd = yaml.safe_load((work / 'ground.yaml').read_text(encoding='utf-8'))
        rendered = compiler.render_ground_constraints(gd, checks_doc)
        assert '## Active Ground Constraints (derived from ground.yaml)' in rendered
        binding_hint = compiler._repair_hints('[BINDING] /obligations/0: mismatch', ground_doc=gd, checks_doc=checks_doc)

        target_block = gd['target']
        floor = target_block.get('equivalence_floor')
        u_allowed = next(
            (
                u['id'] for u in (target_block.get('canonical_target_undecided') or [])
                if 'contract.allowed_transformations' in (u.get('about') or [])
            ),
            None,
        )
        if floor is None and u_allowed:
            assert f'verdict.withheld: {u_allowed}' in rendered, (target_id, rendered)
            assert f'verdict.withheld: {u_allowed}' in binding_hint, (target_id, binding_hint)
        elif floor is not None:
            assert f'equivalence_floor: {floor}' in rendered or f'`{floor}`' in rendered, (target_id, rendered)
            assert 'U-allowed' not in rendered, (target_id, rendered)
            assert 'do NOT withhold on `allowed_transformations`' in binding_hint, (target_id, binding_hint)
            assert 'U-allowed' not in binding_hint, (target_id, binding_hint)

    assert grounded_count >= 6

    # Neutral fallback when ground_doc is None; empty dict renders ''.
    assert compiler.render_ground_constraints({}) == ''
    neutral_hint = compiler._repair_hints('[BINDING] /obligations/0: bad', ground_doc=None, checks_doc=None)
    assert 'U-allowed' not in neutral_hint and 'N-baseline' not in neutral_hint and 'memory-planning' not in neutral_hint

    # build_prompt() injects Active Ground Constraints even when ground_doc=None (parsed from ground_yaml_text).
    muse_yaml = (tmp_path / MUSE_TARGET.replace('/', '_') / 'ground.yaml').read_text(encoding='utf-8')
    prompt_from_text = compiler.build_prompt(muse_yaml, 'types: []\n', onto=ONTO_DIR, include_static_refs=False)
    assert '## Active Ground Constraints (derived from ground.yaml)' in prompt_from_text
    assert 'verdict.withheld: U-allowed' in prompt_from_text

    # Matrix: request.grounding.delivery (distinct from target.delivery), stale rev, dirty code_dir, stock_report_ref sentinel vs ID.
    code_dir = tmp_path / 'dirty_eng'
    code_dir.mkdir()
    (code_dir / 'README.md').write_text('local snapshot\n', encoding='utf-8')

    w_stale = tmp_path / 'matrix-stale'
    g_stale = _run_cli(
        'ground', '--target', GRANITE_TARGET,
        '--text', 'Improve decode throughput with opt-in switches.',
        '--id', 'matrix-stale',
        '--repo', PINNED_REPO, '--revision', STALE_REV,
        '--code-dir', f'local-eng:local_project={code_dir}',
        '--delivery-mode', 'source_only', '--delivery-count', '1',
        '--stock-report-ref', 'none: unavailable',
        '--out-dir', str(w_stale),
    )
    assert g_stale.returncode == 0, g_stale.stdout + g_stale.stderr
    gd_stale = yaml.safe_load((w_stale / 'ground.yaml').read_text(encoding='utf-8'))
    r_stale = compiler.render_ground_constraints(gd_stale, checks_doc)
    assert 'N-desc' in r_stale and 'Inventory stale' in r_stale
    assert 'N-local-diff' in r_stale
    assert 'source_only' in r_stale and 'BUILD' in r_stale
    assert 'N-baseline' in r_stale
    assert 'U-allowed' not in r_stale

    w_fresh_ref = tmp_path / 'matrix-fresh-ref'
    g_fresh = _run_cli(
        'ground', '--target', GRANITE_TARGET,
        '--text', 'Improve decode throughput with opt-in switches.',
        '--id', 'matrix-fresh-ref',
        '--repo', PINNED_REPO, '--revision', PINNED_REV,
        '--stock-report-ref', 'nonempty-run',
        '--out-dir', str(w_fresh_ref),
    )
    assert g_fresh.returncode == 0, g_fresh.stdout + g_fresh.stderr
    gd_fresh = yaml.safe_load((w_fresh_ref / 'ground.yaml').read_text(encoding='utf-8'))
    r_fresh = compiler.render_ground_constraints(gd_fresh, checks_doc)
    assert 'Inventory fresh' in r_fresh and '`N-desc`' not in r_fresh
    assert 'N-baseline' not in r_fresh


@pytest.mark.parametrize(
    ('value', 'expect_sentinel', 'expect_schema_valid'),
    [
        ('none', True, False),
        ('NONE', True, False),
        ('  none: unavailable  ', True, False),
        ('none (pending)', True, False),
        ('none\tfoo', True, False),
        ('nonempty-run', False, True),
        ('none-baseline-1', False, True),
        ('none_1', False, True),
        ('run-42', False, True),
        ('', True, False),
        ('   ', True, False),
        ('{bad', False, False),
        ('[bad', False, False),
    ],
)
def test_report_ref_none_sentinel_three_way_parity(value: str, expect_sentinel: bool, expect_schema_valid: bool):
    """Option C signal 2: JSON Schema $defs.report_ref, grounding_checks, and requirements agree."""
    ti_schema = json.loads(TASK_INPUT_SCHEMA_PATH.read_text(encoding='utf-8'))
    validator = Draft202012Validator({'$defs': ti_schema['$defs'], '$ref': '#/$defs/report_ref'})
    with _script_module('grounding_checks') as gc:
        assert gc.is_none_sentinel(value) is expect_sentinel
        assert req._is_none_sentinel(value) is expect_sentinel
        assert validator.is_valid(value) is expect_schema_valid
        if expect_sentinel:
            assert req._normalize_report_ref(value) is None
        elif expect_schema_valid:
            assert req._normalize_report_ref(value) == {'ref': value}


def test_task_input_schema_removed_dead_compile_options_def():
    """Option C signal 2b: compile_options lives solely in properties.compile_options."""
    ti_schema = json.loads(TASK_INPUT_SCHEMA_PATH.read_text(encoding='utf-8'))
    assert 'compile_options' not in ti_schema['$defs']
    assert 'compile_options' in ti_schema['properties']
    opts = compiler.compile_options({'dimension_shape': '2x1x1'}, ontology_dir=ONTO_DIR)
    assert opts['dimension_shape'] == '2x1x1'
    with pytest.raises(ValueError):
        compiler.compile_options({'dimension_shape': 'not-a-shape'}, ontology_dir=ONTO_DIR)
    with pytest.raises(ValueError):
        compiler.compile_options({'delivery_count': 0}, ontology_dir=ONTO_DIR)


def test_dual_contract_schema_parity_and_tightened_producer_checks():
    """Option C signal 3: all shipped contracts pass both schemas; tightened producer bounds reject invalid values."""
    strict_schema = json.loads(CONTRACT_SCHEMA_PATH.read_text(encoding='utf-8'))
    planner_schema = json.loads(PLANNER_SCHEMA_PATH.read_text(encoding='utf-8'))
    strict_val = Draft202012Validator(strict_schema)
    planner_val = Draft202012Validator(planner_schema)

    contract_paths = sorted({
        *REPO_ROOT.glob('jiuwenswarm/factory/**/*.contract.yaml'),
        *REPO_ROOT.glob('jiuwenswarm/factory/**/contract.yaml'),
        *ONTO_DIR.glob('compiler/examples/**/contract.yaml'),
    })
    assert len(contract_paths) >= 6, contract_paths
    for cpath in contract_paths:
        doc = yaml.safe_load(cpath.read_text(encoding='utf-8'))
        assert not list(strict_val.iter_errors(doc)), f'{cpath} failed contract.schema.json'
        assert not list(planner_val.iter_errors(doc)), f'{cpath} failed intent-contract-2.schema.json'

    base_doc = yaml.safe_load((PRELOAD / 'contract.yaml').read_text(encoding='utf-8'))
    first_obs = next(iter(base_doc['measurement']['observed']))
    cases = [
        (lambda d: d['contract'].__setitem__('id', 'a' * 129), ('contract', 'id')),
        (lambda d: d['objective'].__setitem__('request', ''), ('objective', 'request')),
        (lambda d: d['subject']['engine'].__setitem__('name', ''), ('subject', 'engine', 'name')),
        (lambda d: d['subject']['engine'].__setitem__('repository', ''), ('subject', 'engine', 'repository')),
        (lambda d: d['subject']['engine'].__setitem__('revision', 'abc'), ('subject', 'engine', 'revision')),
        (lambda d: d['subject']['machine'].__setitem__('name', ''), ('subject', 'machine', 'name')),
        (lambda d: d['subject']['machine']['platform'].__setitem__('arch', ''), ('subject', 'machine', 'platform', 'arch')),
        (lambda d: d['scope']['parts'][0].__setitem__('node_type', ''), ('scope', 'parts', 0, 'node_type')),
        (lambda d: d['scope']['parts'][0].__setitem__('role', ''), ('scope', 'parts', 0, 'role')),
        (lambda d: d['measurement']['arms'][0].__setitem__('id', ''), ('measurement', 'arms', 0, 'id')),
        (lambda d: d['measurement']['observed'][first_obs].__setitem__('kind', ''), ('measurement', 'observed', first_obs, 'kind')),
        (lambda d: d['measurement']['observed'][first_obs].__setitem__('quantity', ''), ('measurement', 'observed', first_obs, 'quantity')),
        (lambda d: d.setdefault('execution_constraints', {}).setdefault('budget', {}).__setitem__('max_turns', 0), ('execution_constraints', 'budget', 'max_turns')),
        (lambda d: d.setdefault('execution_constraints', {}).setdefault('budget', {}).__setitem__('max_turns', '10'), ('execution_constraints', 'budget', 'max_turns')),
        (lambda d: d.setdefault('execution_constraints', {}).setdefault('budget', {}).__setitem__('wall_clock_s', 0), ('execution_constraints', 'budget', 'wall_clock_s')),
    ]
    for mutate, expected_path in cases:
        bad = copy.deepcopy(base_doc)
        mutate(bad)
        errs = list(strict_val.iter_errors(bad))
        assert any(tuple(e.absolute_path) == expected_path for e in errs), (
            f'expected error at {expected_path}, got {[(list(e.absolute_path), e.message) for e in errs]}'
        )


def test_assemble_core_stale_n_desc_derivation_and_semantic_refusals(tmp_path: Path):
    """Option C signal 4: deterministic stale N-desc attachment + semantic [BINDING] refusals kept strict."""
    decisive_verdict = {'rule': 'Output equivalence holds at the target floor.', 'instrument': 'token comparator'}
    withheld_verdict = {
        'withheld': 'U-allowed',
        'until_then': 'report',
        'rule_once_decided': 'Apply owner transformation policy.',
        'instrument': 'token comparator',
    }

    with _script_module('assemble_core') as asm:
        # 1. Stale `improve` (IMPLEMENT ordered before DECLARE, omitting N-desc) -> attaches N-desc to DECLARE.
        w_si = tmp_path / 'stale-improve'
        assert _run_cli(
            'ground', '--target', GRANITE_TARGET,
            '--text', 'Improve decode rate and peak memory with opt-in switches.',
            '--id', 'stale-improve', '--repo', PINNED_REPO, '--revision', STALE_REV, '--out-dir', str(w_si),
        ).returncode == 0
        dec_si = _minimal_granite_improve_decision('stale-improve', output_verdict=decisive_verdict)
        _dump_yaml(w_si / 'decision.yaml', dec_si)
        ok, errs = asm.assemble_contract(ONTO_DIR, GRANITE_TARGET, w_si / 'request.json', w_si / 'decision.yaml', w_si / 'contract.yaml')
        assert ok, errs
        proc, findings = _run_check_core(w_si / 'request.json', w_si / 'contract.yaml', w_si / 'check.txt', w_si / 'check.json')
        assert proc.returncode == 0, findings
        c_si = yaml.safe_load((w_si / 'contract.yaml').read_text(encoding='utf-8'))
        obs_si = {o['from'].get('item'): o for o in c_si['obligations'] if o['from'].get('origin') == 'kind'}
        assert 'N-desc' in (obs_si['DECLARE'].get('depends_on') or [])
        assert 'N-desc' not in (obs_si['IMPLEMENT'].get('depends_on') or [])
        assert 'N-desc' in {n['id'] for n in c_si['open']['needs']}

        # 2. Fresh `9048bad8` `improve` omitting N-desc -> untouched, passes check_core.
        w_fi = tmp_path / 'fresh-improve'
        assert _run_cli(
            'ground', '--target', GRANITE_TARGET,
            '--text', 'Improve decode rate and peak memory with opt-in switches.',
            '--id', 'fresh-improve', '--repo', PINNED_REPO, '--revision', PINNED_REV, '--out-dir', str(w_fi),
        ).returncode == 0
        _dump_yaml(w_fi / 'decision.yaml', _minimal_granite_improve_decision('fresh-improve', output_verdict=decisive_verdict))
        ok, errs = asm.assemble_contract(ONTO_DIR, GRANITE_TARGET, w_fi / 'request.json', w_fi / 'decision.yaml', w_fi / 'contract.yaml')
        assert ok, errs
        proc, findings = _run_check_core(w_fi / 'request.json', w_fi / 'contract.yaml', w_fi / 'check.txt', w_fi / 'check.json')
        assert proc.returncode == 0, findings
        c_fi = yaml.safe_load((w_fi / 'contract.yaml').read_text(encoding='utf-8'))
        assert not any('N-desc' in (o.get('depends_on') or []) for o in c_fi['obligations'])
        assert 'N-desc' not in {n['id'] for n in c_fi['open']['needs']}

        # 3. Stale `change` omitting N-desc -> attaches N-desc to SOURCE, passes check_core.
        w_sc = tmp_path / 'stale-change'
        assert _run_cli(
            'ground', '--target', MUSE_TARGET,
            '--text', _preload_description(),
            '--id', 'stale-change', '--repo', PINNED_REPO, '--revision', STALE_REV, '--out-dir', str(w_sc),
        ).returncode == 0
        dec_sc = _stale_change_decision_without_ndesc('stale-change')
        _dump_yaml(w_sc / 'decision.yaml', dec_sc)
        ok, errs = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, w_sc / 'request.json', w_sc / 'decision.yaml', w_sc / 'contract.yaml')
        assert ok, errs
        proc, findings = _run_check_core(w_sc / 'request.json', w_sc / 'contract.yaml', w_sc / 'check.txt', w_sc / 'check.json')
        assert proc.returncode == 0, findings
        c_sc = yaml.safe_load((w_sc / 'contract.yaml').read_text(encoding='utf-8'))
        src_ob = next(o for o in c_sc['obligations'] if o['from'].get('origin') == 'kind' and o['from'].get('item') == 'SOURCE')
        assert 'N-desc' in (src_ob.get('depends_on') or [])
        assert 'N-desc' in {n['id'] for n in c_sc['open']['needs']}

        # 4. Stale `improve` with self-settling DECLARE -> skips DECLARE, attaches N-desc to IMPLEMENT.
        dec_ss = _minimal_granite_improve_decision('stale-improve', output_verdict=decisive_verdict)
        dec_ss['extra_needs'] = [{
            'id': 'N-desc', 'need': 'description', 'says': 'Describe engine at stale revision.',
            'met': False, 'owner': 'engine owner', 'settled_by': 'O2',
        }]
        _dump_yaml(w_si / 'decision-ss.yaml', dec_ss)
        ok, errs = asm.assemble_contract(ONTO_DIR, GRANITE_TARGET, w_si / 'request.json', w_si / 'decision-ss.yaml', w_si / 'contract-ss.yaml')
        assert ok, errs
        proc, findings = _run_check_core(w_si / 'request.json', w_si / 'contract-ss.yaml', w_si / 'check-ss.txt', w_si / 'check-ss.json')
        assert proc.returncode == 0, findings
        c_ss = yaml.safe_load((w_si / 'contract-ss.yaml').read_text(encoding='utf-8'))
        obs_ss = {o['from'].get('item'): o for o in c_ss['obligations'] if o['from'].get('origin') == 'kind'}
        assert 'N-desc' not in (obs_ss['DECLARE'].get('depends_on') or [])
        assert 'N-desc' in (obs_ss['IMPLEMENT'].get('depends_on') or [])

        # 5. Semantic refusal controls (check_core MUST NOT weaken or mask contradictions):
        # 5a. Granite (floor='approximate') with withheld: U-allowed -> [BINDING].
        dec_gw = _minimal_granite_improve_decision('fresh-improve', output_verdict=withheld_verdict)
        dec_gw['extra_undecided'] = [{
            'id': 'U-allowed',
            'in': 'the contract',
            'about': ['contract.allowed_transformations'],
            'says': ['allowed_transformations'],
            'question': 'Which transformations are allowed?',
            'owner': 'target owner',
        }]
        _dump_yaml(w_fi / 'decision-withheld.yaml', dec_gw)
        ok, errs = asm.assemble_contract(ONTO_DIR, GRANITE_TARGET, w_fi / 'request.json', w_fi / 'decision-withheld.yaml', w_fi / 'contract-withheld.yaml')
        assert ok, errs
        proc, findings = _run_check_core(w_fi / 'request.json', w_fi / 'contract-withheld.yaml', w_fi / 'check-withheld.txt', w_fi / 'check-withheld.json')
        assert proc.returncode != 0
        assert any(f['tag'] == 'BINDING' for f in findings), findings

        # 5b. Muse (floor=None) with verdict.rule on output_level -> [BINDING].
        w_mr = tmp_path / 'muse-rule'
        assert _run_cli(
            'ground', '--target', MUSE_TARGET, '--text', _preload_description(),
            '--id', 'muse-rule', '--repo', PINNED_REPO, '--revision', PINNED_REV, '--out-dir', str(w_mr),
        ).returncode == 0
        dec_mr = _preload_decision()
        dec_mr['request_id'] = 'muse-rule'
        for ob in dec_mr['obligations']:
            if (ob.get('from') or {}).get('origin') == 'output_level':
                ob['verdict'] = decisive_verdict
        _dump_yaml(w_mr / 'decision.yaml', dec_mr)
        ok, errs = asm.assemble_contract(ONTO_DIR, MUSE_TARGET, w_mr / 'request.json', w_mr / 'decision.yaml', w_mr / 'contract.yaml')
        assert ok, errs
        proc, findings = _run_check_core(w_mr / 'request.json', w_mr / 'contract.yaml', w_mr / 'check.txt', w_mr / 'check.json')
        assert proc.returncode != 0
        assert any(f['tag'] == 'BINDING' for f in findings), findings

        # 5c. Observed pass_fail downgraded to form: report -> [BINDING].
        dec_pf = _minimal_granite_improve_decision('fresh-improve', output_verdict=decisive_verdict)
        for ob in dec_pf['obligations']:
            if (ob.get('from') or {}).get('requirement') == 'f16_kv_greedy_parity':
                ob['form'] = 'report'
                ob.pop('bound', None)
                ob['verdict'] = {'none': 'Downgraded.', 'who_could': 'owner'}
                break
        _dump_yaml(w_fi / 'decision-pf.yaml', dec_pf)
        ok, errs = asm.assemble_contract(ONTO_DIR, GRANITE_TARGET, w_fi / 'request.json', w_fi / 'decision-pf.yaml', w_fi / 'contract-pf.yaml')
        assert ok, errs
        proc, findings = _run_check_core(w_fi / 'request.json', w_fi / 'contract-pf.yaml', w_fi / 'check-pf.txt', w_fi / 'check-pf.json')
        assert proc.returncode != 0
        assert any(f['tag'] == 'BINDING' for f in findings), findings
