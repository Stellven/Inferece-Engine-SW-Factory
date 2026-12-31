"""Managed execution of Cockpit waves through the Factory and Bluezone lab."""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from xml.etree import ElementTree

import yaml

from . import fresh_bluezone, gui_wave_attempts as attempts, reviewer_preflight, tla_check
from . import lab_quality
from .contract import atomic_json
from .gui_wave_archives import stage_evidence
from .gui_wave_isolation import GPU_UUID, GpuLeaseBusy, check_isolation, gpu_locks, lab_python
from .redact import sanitize
from . import bluezone_screen

BLUEZONE = 'bluezone-sm89'
_LOG = logging.getLogger(__name__)
BUILTIN_WORKER = (sys.executable, '-m', 'jiuwenswarm.factory.gui_wave_executor')
DEFAULT_ROOT = Path.home() / 'studio-runs' / 'run5-hillclimb'
WAVE_PATTERN = r'gui-wave-crun-[a-f0-9]{12}-iter[1-9][0-9]?'
WAVE_ID = re.compile(WAVE_PATTERN)
MANAGED_WINNER = re.compile(rf'({WAVE_PATTERN})-[1-9][0-9]*')
ACTOR_MODEL = 'gpt-6.2-sol'
CAPSULES = (
    'profiler.cuda_op_timer', 'compute.kernel_variant_evolver', 'compute.mamba_moe_fusion_methods',
    'runtime.speculative_decode_suite', 'compute.moe_router_fusion_methods',
    'compute.rmsnorm_epilogue_fusion_methods',
)


def read_object(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path.name} must contain a JSON object')
    return value


def write_json(path, value):
    atomic_json(path, sanitize(value))


def _configured_path(name, default):
    return Path(os.environ.get(name) or default).expanduser().resolve()


_PROFILE_SLUG_RE = re.compile(r'[^a-z0-9._-]+')


def _normalize_profile_token(value: str | None) -> str:
    raw = str(value or '').strip().lower()
    if raw.startswith('model/'):
        raw = raw[len('model/'):]
    return _PROFILE_SLUG_RE.sub('-', raw).strip('.-_')


def _is_granite_identity(*values: str | None) -> bool:
    for val in values:
        low = str(val or '').strip().lower()
        if low and 'granite' in low:
            return True
    return False


_PROFILE_QUANT_SUFFIX_RE = re.compile(
    r'(?:[-_.](?:qad|iq\d+_[a-z0-9_]+|q\d+_[a-z0-9_]+|q\d+|mxfp\d+|nvfp\d+|fp\d+|bf\d+|f\d+))+$',
    re.IGNORECASE,
)
_PROFILE_SIZE_TOKEN_RE = re.compile(r'(?<![a-z0-9])a?\d+(?:\.\d+)?[bm](?![a-z0-9])')
_BENIGN_MODEL_VARIANT_SUFFIXES = frozenset({'instruct', 'chat', 'base', 'it', 'hf', 'v1', 'v2'})


def _model_base_slug(value: str | None) -> str:
    raw = str(value or '').strip()
    if not raw:
        return ''
    if '/' in raw or '\\' in raw:
        tail = raw.replace('\\', '/').rstrip('/').rsplit('/', 1)[-1]
        if raw.lower().startswith('model/') and raw.count('/') == 1:
            raw = tail
        elif tail.lower().endswith('.gguf') or '/' in raw or '\\' in raw:
            raw = tail
    if raw.lower().endswith('.gguf'):
        raw = raw[:-5]
    slug = _normalize_profile_token(raw)
    while slug:
        stripped = _PROFILE_QUANT_SUFFIX_RE.sub('', slug).strip('.-_')
        if stripped == slug:
            break
        slug = stripped
    return slug


def _extract_command_model_arg(command: str) -> str | None:
    """Extract only the model path passed to ``-m`` / ``--model`` (never scan executable names)."""
    try:
        argv = shlex.split(command)
    except ValueError:
        argv = command.split()
    if len(argv) <= 1:
        return None
    args = argv[1:]
    for idx, tok in enumerate(args):
        if tok in ('-m', '--model') and idx + 1 < len(args):
            return args[idx + 1]
        if tok.startswith('--model='):
            return tok.split('=', 1)[1]
        if tok.startswith('-m='):
            return tok.split('=', 1)[1]
    return None


def _model_slugs_compatible(req_slug: str, prof_slug: str) -> bool:
    r_base = _model_base_slug(req_slug)
    p_base = _model_base_slug(prof_slug)
    if not r_base or not p_base:
        return False
    if r_base == p_base:
        return True
    r_sizes = _PROFILE_SIZE_TOKEN_RE.findall(r_base)
    p_sizes = _PROFILE_SIZE_TOKEN_RE.findall(p_base)
    if (r_sizes or p_sizes) and set(r_sizes) != set(p_sizes):
        return False
    r_parts = [p for p in re.split(r'[-_]+', r_base) if p]
    p_parts = [p for p in re.split(r'[-_]+', p_base) if p]
    shorter, longer = (r_parts, p_parts) if len(r_parts) <= len(p_parts) else (p_parts, r_parts)
    if len(shorter) >= 2 and longer[:len(shorter)] == shorter:
        tail = set(longer[len(shorter):])
        if tail and tail <= _BENIGN_MODEL_VARIANT_SUFFIXES:
            return True
    return False


def _profile_payload_identity(data: dict) -> tuple[set[str], set[str], bool]:
    """Return ``(model_slugs, arch_tokens, has_granite_or_ssm_marker)`` from an op profile JSON."""
    model_slugs: set[str] = set()
    arch_tokens: set[str] = set()
    granite_marker = False
    for key in ('model_id', 'model', 'model_name'):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            slug = _model_base_slug(val)
            if slug:
                model_slugs.add(slug)
            if _is_granite_identity(val):
                granite_marker = True
    for key in ('architecture', 'arch'):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            norm = _normalize_profile_token(val)
            if norm:
                arch_tokens.add(norm)
            if _is_granite_identity(val):
                granite_marker = True
    for key in ('model_path', 'checkpoint'):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            slug = _model_base_slug(val)
            if slug:
                model_slugs.add(slug)
            if _is_granite_identity(val):
                granite_marker = True
    cmd = data.get('command')
    if isinstance(cmd, str) and cmd.strip():
        cmd_model = _extract_command_model_arg(cmd)
        if cmd_model:
            slug = _model_base_slug(cmd_model)
            if slug:
                model_slugs.add(slug)
            if _is_granite_identity(cmd_model):
                granite_marker = True
    top_ops = data.get('top_ops')
    if isinstance(top_ops, list):
        for row in top_ops:
            if isinstance(row, dict):
                op = str(row.get('op') or '').upper()
                if 'SSM_SCAN' in op or 'MAMBA' in op:
                    granite_marker = True
                    break
    return model_slugs, arch_tokens, granite_marker


def _profile_matches_model(
    path: Path,
    *,
    model_id: str,
    arch: str,
    quant: str,
    allow_unlabelled_granite_default: bool,
) -> tuple[bool, str | None]:
    """Check whether ``path`` matches the requested model/architecture (never cross-feed another model)."""
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False, f'CUDA op profile {path.name} is unreadable or invalid JSON; op profile omitted.'
    if not isinstance(data, dict):
        return False, f'CUDA op profile {path.name} is not a JSON object; op profile omitted.'

    req_slug = _model_base_slug(model_id)
    req_arch = _normalize_profile_token(arch)
    req_quant = _normalize_profile_token(quant)
    req_is_granite = _is_granite_identity(model_id, arch)
    model_slugs, arch_tokens, has_ssm_or_granite = _profile_payload_identity(data)

    # Check quant mismatch only when profile explicitly declares a quant.
    prof_quant = _normalize_profile_token(data.get('quant'))
    if prof_quant and req_quant and prof_quant != req_quant and prof_quant.replace('_', '-') != req_quant.replace('_', '-'):
        return False, (
            f'Staged CUDA op profile {path.name} is for quant {data.get("quant")!r}, '
            f'not {quant!r}; op profile omitted.'
        )

    if model_slugs or arch_tokens or has_ssm_or_granite:
        if req_is_granite:
            if model_slugs:
                if any('granite' in slug or (req_slug and _model_slugs_compatible(req_slug, slug)) for slug in model_slugs):
                    return True, None
                return False, (
                    f'Staged CUDA op profile {path.name} belongs to another model ({sorted(model_slugs)}); '
                    'op profile omitted.'
                )
            if has_ssm_or_granite or any('granite' in tok for tok in arch_tokens):
                return True, None
            return False, (
                f'Staged CUDA op profile {path.name} belongs to another model ({sorted(arch_tokens)}); '
                'op profile omitted.'
            )
        if has_ssm_or_granite and 'ssm' not in req_arch and 'mamba' not in req_arch:
            return False, (
                f'Skipped mismatched Granite/SSM CUDA op profile {path.name} for {model_id or arch or "selected model"}; '
                'no model-matched op profile staged.'
            )
        if model_slugs:
            if req_slug and any(_model_slugs_compatible(req_slug, slug) for slug in model_slugs):
                return True, None
            return False, (
                f'Skipped mismatched CUDA op profile {path.name} ({sorted(model_slugs)}) '
                f'for {model_id or arch or "selected model"}; no model-matched op profile staged.'
            )
        if req_arch and req_arch in arch_tokens:
            return True, None
        return False, (
            f'Skipped mismatched CUDA op profile {path.name} for {model_id or arch or "selected model"}; '
            'no model-matched op profile staged.'
        )

    # Unlabelled legacy op_profile_sm89.json: only safe for Granite or unspecified legacy calls.
    if allow_unlabelled_granite_default or req_is_granite:
        return True, None
    return False, (
        f'No model-matched CUDA op profile staged for {model_id or arch or "selected model"} '
        f'(unlabelled legacy {path.name} omitted to avoid cross-architecture pollution).'
    )


def _resolve_op_profile(
    root: Path,
    *,
    model_meta: dict | None = None,
    spec: dict | None = None,
    release: bool = False,
) -> tuple[Path | None, str | None]:
    """Resolve a model/quant-scoped CUDA op profile or omit it with a neutral diagnostic (#587)."""
    spec = spec or {}
    meta = model_meta if isinstance(model_meta, dict) else {}
    model_id = str(meta.get('model_id') or spec.get('model_id') or '').strip()
    arch = str(meta.get('architecture') or meta.get('arch') or '').strip()
    raw_spec_quant = str(spec.get('weight_quant') or '').strip()
    if raw_spec_quant.lower() in {'auto', 'unspecified'}:
        raw_spec_quant = ''
    quant = raw_spec_quant or str(meta.get('quant') or '').strip()
    if quant.lower() in {'auto', 'unspecified'}:
        quant = ''
    target = str(spec.get('target_profile') or BLUEZONE).strip() or BLUEZONE

    if release:
        p = _configured_path('FACTORY_BLUEZONE_OP_PROFILE', root / 'op_profile_sm89.json')
        return (p if p.is_file() else None), None

    env_raw = (os.environ.get('FACTORY_BLUEZONE_OP_PROFILE') or '').strip()
    env_path = Path(env_raw).expanduser().resolve() if env_raw else None
    default_legacy = (Path(root) / 'op_profile_sm89.json').resolve()

    search_dirs: list[Path] = []
    if env_path is not None and env_path.is_dir():
        search_dirs.append(env_path)
    search_dirs.append(Path(root).resolve())

    slug = _normalize_profile_token(model_id)
    q_slug = _normalize_profile_token(quant)
    q_variants = list(dict.fromkeys(v for v in (q_slug, q_slug.replace('-', '_'), q_slug.replace('_', '-')) if v))
    allow_unlabelled = not slug and not arch
    last_diag: str | None = None

    # 1. Explicit non-legacy FACTORY_BLUEZONE_OP_PROFILE file override takes precedence when compatible.
    if env_path is not None and env_path.is_file() and env_path != default_legacy:
        ok, diag = _profile_matches_model(
            env_path,
            model_id=model_id,
            arch=arch,
            quant=quant,
            allow_unlabelled_granite_default=allow_unlabelled,
        )
        if ok:
            return env_path, None
        if diag:
            last_diag = diag

    # 2. Model(+quant)-scoped files take precedence over legacy op_profile_sm89.json.
    if slug:
        scoped_names: list[str] = []
        for qv in q_variants:
            scoped_names.extend((
                f'op_profile_sm89.{slug}.{qv}.json',
                f'op_profile_{slug}_{qv}_sm89.json',
                f'op_profiles/{slug}/{qv}.json',
            ))
        scoped_names.extend((
            f'op_profile_sm89.{slug}.json',
            f'op_profile_{slug}_sm89.json',
            f'op_profiles/{slug}.json',
        ))
        for base_dir in search_dirs:
            for rel in scoped_names:
                cand = (base_dir / rel).resolve()
                if cand.is_file():
                    ok, diag = _profile_matches_model(
                        cand, model_id=model_id, arch=arch, quant=quant,
                        allow_unlabelled_granite_default=True,
                    )
                    if ok:
                        return cand, None
                    return None, diag

    # 3. Legacy root/op_profile_sm89.json (or env pointing to it) — only if compatible with requested model.
    legacy_candidates: list[Path] = []
    if env_path is not None and env_path.is_file() and env_path == default_legacy:
        legacy_candidates.append(env_path)
    elif default_legacy.is_file():
        legacy_candidates.append(default_legacy)

    for cand in legacy_candidates:
        ok, diag = _profile_matches_model(
            cand,
            model_id=model_id,
            arch=arch,
            quant=quant,
            allow_unlabelled_granite_default=allow_unlabelled,
        )
        if ok:
            return cand, None
        if diag:
            last_diag = diag

    label = model_id or arch or 'selected model'
    q_suffix = f' ({quant})' if quant else ''
    return None, last_diag or (
        f'No model-matched CUDA op profile staged for {label}{q_suffix} on {target}; '
        'op profile omitted — inspect the staged model architecture directly.'
    )


def _gpu_ids():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,name,compute_cap,uuid', '--format=csv,noheader'],
        check=True, capture_output=True, text=True, timeout=8,
    )
    rows = [tuple(field.strip() for field in line.split(',')) for line in result.stdout.splitlines()]
    uuids = {uuid for _, name, sm, uuid in rows if 'RTX 4080 SUPER' in name and sm == '8.9'}
    devices = ElementTree.fromstring(subprocess.check_output(['nvidia-smi', '-q', '-x'], timeout=8))
    cards = {gpu.findtext('uuid'): gpu.findtext('minor_number', '') for gpu in devices.findall('gpu')
             if gpu.findtext('uuid') in uuids}
    if len(cards) != 2 or len(set(cards.values())) != 2 or any(
        not GPU_UUID.fullmatch(uuid) or not index.isascii() or not index.isdecimal()
        for uuid, index in cards.items()
    ):
        raise ValueError('Bluezone verification requires two distinct RTX 4080 SUPER sm_89 GPUs')
    return cards


def _inputs(root, *, release=False, spec=None):
    from . import model_catalog
    from .release_gate.deployment import release_model

    if release:
        model_path = release_model()
        resolved_model_meta = None
    else:
        spec = spec or {}
        selection = {key: spec.get(key) for key in ('model_id', 'pack_id', 'model_path', 'weight_quant')}
        if not any(selection.values()):
            selection['model_path'] = os.environ.get('FACTORY_BLUEZONE_MODEL')
        model_path, resolved_model_meta = model_catalog.resolve_model_pack_path(
            **selection,
            target_profile=spec.get('target_profile') or BLUEZONE,
            registry_path=model_catalog.default_registry_path([Path(root)]),
        )
        # The catalog's path-derived ID can include a filename quant. Only the header pins it.
        if isinstance(resolved_model_meta, dict) and resolved_model_meta.get('model_id'):
            resolved_model_meta['model_id'], _ = model_catalog._canonical_model_key(resolved_model_meta, '')

    profile_path, profile_diagnostic = _resolve_op_profile(
        Path(root),
        model_meta=resolved_model_meta,
        spec=spec,
        release=release,
    )
    paths = {
        'profile': profile_path,
        'stock': _configured_path('FACTORY_BLUEZONE_STOCK_BINARY',
                                  root.parent / 'run4-granite-production/build-cuda-sm89/bin/llama-server'),
        'model': model_path,
        'cuda': _configured_path('FACTORY_BLUEZONE_CUDA_ROOT', Path.home() / 'cuda-13.2'),
    }
    if profile_diagnostic:
        paths['profile_diagnostic'] = profile_diagnostic
    if resolved_model_meta is not None:
        paths['model_meta'] = resolved_model_meta
    required_files = ('profile', 'model', 'stock') if release else ('model', 'stock')
    missing = [name for name in required_files if not (paths[name] and paths[name].is_file())]
    if not (paths['cuda'] / 'bin/nvcc').is_file():
        missing.append('CUDA toolkit')
    if missing:
        raise ValueError('Bluezone lab inputs unavailable: ' + ', '.join(missing))
    return paths


def resolve_target_spec(target, ontology, *, model_id=None, quant=None):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', target):
        raise ValueError('Invalid Factory target profile')
    configured = os.environ.get('FACTORY_TARGET_SPEC_ROOT')
    roots = [Path(configured).expanduser()] if configured else []
    roots.append(ontology / 'examples/specs')
    preferred_names = []
    family = str(model_id or '').lower().removeprefix('model/')
    if target == BLUEZONE and re.fullmatch(r'[a-z0-9][a-z0-9._-]*', family):
        name = f'{family}-on-{target}'
        preferred_names.append((f'{name}.target.yaml', f'spec/{name}/target'))
    preferred_names.append((f'{target}.target.yaml', target))
    for filename, expected_id in preferred_names:
        for root in roots:
            candidate = root / filename
            if candidate.is_file():
                spec = yaml.safe_load(candidate.read_text(encoding='utf-8'))
                if (not isinstance(spec, dict) or spec.get('kind') != 'engine_spec'
                        or spec.get('spec_level') != 'target' or spec.get('id') != expected_id):
                    raise ValueError(f'Invalid target declaration in {candidate.name}')
                return candidate.resolve()
    raise ValueError(f'No ontology target declaration for {target}')


def _phase_succeeded(result, phase):
    if result.get('state') != 'succeeded':
        raise RuntimeError(f"{phase} {result.get('state', 'failed')}: {result.get('error') or 'see retained status'}")


def _planner_batch_failure(status, directory):
    """Recognize batch-local failures from the Planner's retained round verdict."""
    number = status.get('round')
    if status.get('state') != 'failed' or type(number) is not int or number < 1:
        return None
    receipt = directory / 'rounds' / str(number) / 'result.json'
    if not receipt.is_file():
        return None
    final = read_object(receipt)
    # Model invocation failures have only an error. Checking exceptions also
    # write a layer, so they cannot be treated as ordinary failed proposals.
    if final.keys() == {'error'}:
        return 'model_call_failed'
    if (number != status.get('rounds') or 'error' in final or final.get('layer') not in {'parse', 'ir', 'static', 'tla'}
            or not final.get('problems') or final['problems'] != status.get('last_problems')):
        return None
    proof = final.get('verification') or {}
    if final['layer'] == 'tla' and proof.get('passed') is False and any(
        run.get('passed') is False and run.get('error') == 'timeout' for run in proof.get('runs', [])
    ):
        return 'tlc_timeout'
    return 'rounds_exhausted'


def wave_id(campaign_id, iteration):
    value = f'gui-wave-{campaign_id}-iter{iteration}'
    if not WAVE_ID.fullmatch(value):
        raise ValueError('Invalid GUI wave identity')
    return value


def campaign_report(directory, campaign_id, digest):
    """Return only the Lab report pinned by this wave and campaign."""
    path = directory / 'lab-report.json'
    if path.is_symlink() or not path.is_file():
        raise ValueError('Campaign Lab report is missing')
    raw = path.read_bytes()
    report = json.loads(raw)
    if (not isinstance(report, dict) or hashlib.sha256(raw).hexdigest() != digest
            or report.get('campaign_id') != campaign_id or report.get('wave_id') != directory.name):
        raise ValueError('Lab report does not match the submitted campaign')
    return path


def _is_pool_managed_model(model: str) -> bool:
    low = (model or '').strip().lower()
    if not low:
        return False
    return low in {'pool/auto', 'auto'} or low.startswith((
        'gemini-',
        'gemini/',
        'models/gemini',
        'auto-gemini',
        'gpt-',
        'o1',
        'o3',
        'o4',
        'codex/',
        'codex',
    ))


def _discover_model_pool_bridge(env: dict[str, str]) -> tuple[str, str | None] | None:
    """Locate the local multi-provider Model Pool bridge URL + token file when running."""
    explicit_url = (env.get('FACTORY_MODEL_POOL_OPENAI_BASE_URL') or '').strip()
    explicit_key_file = (env.get('FACTORY_MODEL_POOL_API_KEY_FILE') or '').strip() or None
    if explicit_url:
        return explicit_url.rstrip('/'), explicit_key_file

    default_url = 'http://127.0.0.1:18768/v1'
    default_token_file = Path.home() / '.local' / 'share' / 'rsidemo' / 'operations' / 'studio-model' / 'bridge.token'
    try:
        with urllib.request.urlopen('http://127.0.0.1:18768/healthz', timeout=0.6) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode('utf-8'))
                if isinstance(payload, dict) and 'gemini' in (payload.get('providers') or ()):
                    token_path = str(default_token_file) if default_token_file.is_file() else None
                    return default_url, token_path
    except Exception:
        return None
    return None


def _apply_model_pool_bridge_route(env: dict[str, str]) -> None:
    """When Cockpit Settings selects a Codex/Gemini pool model, ensure workers hit the pool bridge."""
    selected = (env.get('FACTORY_AGENT_MODEL') or env.get('FACTORY_ACTOR_MODEL') or '').strip()
    if not _is_pool_managed_model(selected):
        return
    bridge = _discover_model_pool_bridge(env)
    if bridge is None:
        return
    bridge_url, token_file = bridge
    for url_key in (
        'FACTORY_AGENT_OPENAI_BASE_URL',
        'FACTORY_REVIEW_OPENAI_BASE_URL',
    ):
        env[url_key] = bridge_url
    for opt_url_key in (
        'FACTORY_INTENT_OPENAI_BASE_URL',
        'FACTORY_PLANNER_OPENAI_BASE_URL',
        'FACTORY_SCHEDULER_OPENAI_BASE_URL',
        'FACTORY_ACTOR_OPENAI_BASE_URL',
    ):
        if env.get(opt_url_key):
            env[opt_url_key] = bridge_url
    if token_file:
        env['FACTORY_AGENT_API_KEY_FILE'] = token_file
        env['FACTORY_REVIEW_API_KEY_FILE'] = token_file
        env.pop('FACTORY_AGENT_API_KEY', None)
        env.pop('FACTORY_REVIEW_API_KEY', None)


def _pool_routing_model_overrides() -> dict[str, str]:
    """Read user-selected active model routing from Cockpit Settings (routing.json) when present."""
    try:
        from jiuwenswarm.server.runtime.model_pool import default_pool_root
        routing_path = default_pool_root() / 'routing.json'
        if not routing_path.is_file():
            return {}
        data = json.loads(routing_path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            return {}
    except Exception:
        return {}
    default_model = str(data.get('default_model') or '').strip()
    role_models = data.get('role_models') if isinstance(data.get('role_models'), dict) else {}
    overrides: dict[str, str] = {}
    if default_model:
        overrides['FACTORY_AGENT_MODEL'] = default_model
        overrides['FACTORY_ACTOR_MODEL'] = default_model
        overrides['FACTORY_INTENT_MODEL'] = default_model
        overrides['FACTORY_PLANNER_MODEL'] = default_model
        overrides['FACTORY_SCHEDULER_MODEL'] = default_model
        overrides['FACTORY_REVIEW_MODEL'] = default_model
    role_env_map = {
        'intent': 'FACTORY_INTENT_MODEL',
        'planner': 'FACTORY_PLANNER_MODEL',
        'scheduler': 'FACTORY_SCHEDULER_MODEL',
        'actor': 'FACTORY_ACTOR_MODEL',
        'reviewer': 'FACTORY_REVIEW_MODEL',
    }
    for role_key, env_key in role_env_map.items():
        val = str(role_models.get(role_key) or '').strip()
        if val:
            overrides[env_key] = val
    return overrides


def _managed_report(directory, campaign_id, handoff, board, result, wave_seconds):
    """Publish the measured sweep only after the parent certifies the winner."""
    wave = directory.name
    pins = read_object(directory / 'lab' / 'inputs.json')
    sweep_bytes = (directory / 'lab' / 'sweep.json').read_bytes()
    sweep = json.loads(sweep_bytes)
    resident = bool(handoff.get('resident'))
    if (handoff.get('continuous_campaign_id') != campaign_id or pins.get('resident') is not resident
            or pins['gpu_ids'] != handoff['gpu_ids'] or sweep['wave_id'] != wave
            or resident and set(sweep['candidate_sessions']) != set(pins['gpu_ids'])
            or sweep['resident'] is not resident or sweep['fast_screen'] != bool(handoff.get('fast_screen'))
            or not _speed(sweep['elapsed_s']) or not _speed(wave_seconds) or wave_seconds < sweep['elapsed_s']):
        raise ValueError('Lab sweep differs from the admitted campaign')
    sweep['wave_elapsed_s'] = round(wave_seconds, 3)
    report = {
        'schema': 'factory.bluezone-lab-report/1', 'campaign_id': campaign_id, 'wave_id': wave,
        'target_profile': handoff['target_profile'], 'mode': 'managed', 'sweep': sweep,
        'requested': read_object(directory / 'wave-request.json')['deliveries_per_run'],
        'model': {'name': handoff['model'], 'sha256': pins['sha256']['model'], 'quant': pins['quant'], 'kv': pins['kv']},
        'leaderboard_sha256': hashlib.sha256((directory / f'{wave}-leaderboard.json').read_bytes()).hexdigest(),
        'results': board['results'], 'kernel_profiles': result.get('kernel_profiles', {}),
    }
    path, digest_key = directory / 'lab-report.json', 'report_sha256'
    if 'lab_dispatch' in result:
        # The Manager already owns the published report. Pin the parent's
        # end-to-end timing and profiler references to that exact receipt.
        native = read_object(campaign_report(directory, campaign_id, result['report_sha256']))
        if native['evidence'].get('lab/sweep.json') != hashlib.sha256(sweep_bytes).hexdigest():
            raise ValueError('Lab sweep differs from the dispatched report')
        report['lab_report_sha256'] = result['report_sha256']
        path, digest_key = directory / 'managed-sweep.json', 'sweep_report_sha256'
    write_json(path, report)
    result[digest_key] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(directory / 'wave-result.json', result)


def _worker_environment(*, fresh=False, release=False, model_snapshot=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    # Managed waves use the operator's actor. Only release waves pin the model.
    if not fresh and (release or not env.get('FACTORY_ACTOR_MODEL', '').strip()):
        env['FACTORY_ACTOR_MODEL'] = ACTOR_MODEL
    env.pop('COCKPIT_OPERATOR_TOKEN', None)
    env.pop('COCKPIT_OPERATOR_TOKEN_FILE', None)
    env.pop('COCKPIT_RELEASE_TOKEN', None)
    env.setdefault('FACTORY_PLANNER_MODEL', ACTOR_MODEL)
    env.setdefault('FACTORY_SCHEDULER_MODEL', ACTOR_MODEL)
    if not (fresh or release):
        applied_pool_routing = False
        if isinstance(model_snapshot, dict) and isinstance(model_snapshot.get('env'), dict):
            frozen_env = {
                str(k): str(v).strip()
                for k, v in model_snapshot['env'].items()
                if str(k).startswith('FACTORY_') and str(k).endswith('_MODEL') and str(v or '').strip()
            }
            if frozen_env:
                env.update(frozen_env)
                applied_pool_routing = True
        else:
            pool_overrides = _pool_routing_model_overrides()
            if pool_overrides:
                env.update(pool_overrides)
                applied_pool_routing = True
        if applied_pool_routing:
            _apply_model_pool_bridge_route(env)
    return env


class WaveExecutor:
    def __init__(self, root=None):
        self.root = Path(root).expanduser().resolve() if root else _configured_path(
            'FACTORY_CONTINUOUS_RUN_ROOT', DEFAULT_ROOT,
        )
        self._process_lock = threading.Lock()
        self._processes: dict[str, tuple[subprocess.Popen, Path, str | None]] = {}
        self._cancelled_campaigns: set[str] = set()
        self._cancel_errors: dict[str, str] = {}
        self._closed = False

    @staticmethod
    def _popen_session_kwargs() -> dict:
        if os.name == 'nt':
            return {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP}
        return {'start_new_session': True}

    @staticmethod
    def _terminate(process):
        if os.name == 'nt':
            try:
                subprocess.run(
                    ['taskkill', '/PID', str(process.pid), '/T', '/F'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=5,
                )
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                if process.poll() is None:
                    process.kill()
            except OSError:
                pass
            return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    @classmethod
    def _terminate_graceful(cls, process: subprocess.Popen, *, grace_s: float = 3.0) -> None:
        timeout = max(0.0, float(grace_s))
        if os.name == 'nt':
            if process.poll() is None:
                soft_ok = False
                try:
                    res = subprocess.run(
                        ['taskkill', '/PID', str(process.pid), '/T'],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                        timeout=5,
                    )
                    soft_ok = res.returncode == 0
                except (OSError, subprocess.SubprocessError):
                    soft_ok = False
                if soft_ok and timeout > 0:
                    try:
                        process.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        pass
                if process.poll() is None or not soft_ok:
                    cls._terminate(process)
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                cls._terminate(process)
            return

        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    return
                except PermissionError:
                    break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
        cls._terminate(process)
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass

    @staticmethod
    def _worker_pid_path(directory: Path) -> Path:
        return directory / 'worker-pid.json'

    @classmethod
    def _write_worker_pid(
        cls,
        directory: Path,
        *,
        pid: int,
        campaign_id: str,
        wave: str,
        attempt_id: str | None,
    ) -> None:
        target = cls._worker_pid_path(directory)
        if directory.is_symlink() or target.is_symlink():
            return
        try:
            write_json(target, {
                'pid': int(pid),
                'pgid': int(pid),
                'campaign_id': campaign_id,
                'wave_id': wave,
                'attempt_id': attempt_id,
                'started_at': time.time(),
            })
        except OSError:
            pass

    @classmethod
    def _clear_worker_pid(cls, directory: Path) -> None:
        target = cls._worker_pid_path(directory)
        try:
            if target.exists() and not target.is_symlink():
                target.unlink()
        except OSError:
            pass

    @staticmethod
    def _abandon_dispatch(directory, attempt_id, *, cancelled=True):
        # A killed worker cannot release its queue entry. The request lock is
        # still held here and a future Cockpit attempt will have a new ID.
        roots = [root for root in (directory, directory / 'qualification') if (root / 'wave-lab').is_dir()]
        if not roots:
            return
        from .bluezone_wave_dispatch import wave_task_id
        from .lab_dispatcher import default_dispatcher

        dispatcher = default_dispatcher()
        for root in roots:
            dispatcher.abandon_bluezone_wave(wave_task_id(root, attempt_id), cancelled=cancelled)

    def cancel(self, campaign_id: str, *, grace_s: float = 3.0) -> dict[str, object]:
        with self._process_lock:
            entry = self._processes.pop(campaign_id, None)
            if entry is None:
                return {'cancelled': False, 'abandon_error': None}
            self._cancelled_campaigns.add(campaign_id)
            self._cancel_errors.pop(campaign_id, None)
        proc, directory, attempt_id = entry
        try:
            self._terminate_graceful(proc, grace_s=grace_s)
        finally:
            self._clear_worker_pid(directory)
        abandon_error: str | None = None
        try:
            self._abandon_dispatch(directory, attempt_id, cancelled=True)
        except (OSError, sqlite3.Error, ValueError) as exc:
            abandon_error = sanitize(f'{type(exc).__name__}: {exc}')[:240]
            with self._process_lock:
                self._cancel_errors[campaign_id] = abandon_error
            _LOG.warning(
                'WaveExecutor.cancel failed to abandon dispatch for campaign %s (attempt=%s): %s',
                campaign_id,
                attempt_id,
                abandon_error,
            )
        return {'cancelled': True, 'abandon_error': abandon_error}

    def was_cancelled(self, campaign_id: str) -> bool:
        with self._process_lock:
            return campaign_id in self._cancelled_campaigns

    def close(self):
        with self._process_lock:
            self._closed = True
            entries = list(self._processes.values())
            self._processes.clear()
        for proc, directory, _attempt_id in entries:
            self._terminate(proc)
            self._clear_worker_pid(directory)

    def reviewer_blocker(self):
        configured = os.environ.get('FACTORY_CONTINUOUS_RUN_EXECUTOR', '').strip().lower()
        if configured in {'off', 'mock', '0'}:
            return None
        if os.environ.get('FACTORY_CONTINUOUS_RUN_MOCK', '').lower() in {'1', 'true', 'yes'}:
            return None
        try:
            reviewer_preflight.preflight()
        except reviewer_preflight.ReviewerPreflightError as exc:
            return exc.detail
        return None

    def command_for(self, target):
        configured = os.environ.get('FACTORY_CONTINUOUS_RUN_EXECUTOR', '').strip()
        if os.environ.get('FACTORY_CONTINUOUS_RUN_MOCK', '').lower() in {'1', 'true', 'yes'}:
            return None
        if configured.lower() in {'off', 'mock', '0'}:
            return None
        if configured and configured.lower() not in {'auto', 'builtin', '1', 'true'}:
            command = shlex.split(configured)
            if command and shutil.which(command[0]):
                reviewer_preflight.preflight()
                return command
            raise ValueError('Configured Cockpit wave executor is unavailable')
        if target != BLUEZONE:
            raise ValueError('The integrated Cockpit wave executor supports bluezone-sm89')
        tla_check.preflight(_worker_environment())
        reviewer_preflight.preflight()
        return list(BUILTIN_WORKER)

    def run(self, campaign, iteration, spec, command):
        if os.name == 'nt':
            raise RuntimeError('Local Cockpit wave execution requires a POSIX lab host')
        import fcntl

        started = time.monotonic()
        wave = wave_id(campaign['campaign_id'], iteration)
        directory = self.root / wave
        self.root.mkdir(parents=True, exist_ok=True)
        from .spark_rsi import hooks as _spark_rsi_hooks
        _spark_rsi_hooks.maybe_on_wave_checkpoint(self.root, spec)
        with (self.root / f'.gui-wave-{wave}.lock').open('a') as lock, ExitStack() as stack:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another Cockpit worker owns the wave lab') from None
            request = directory / 'wave-request.json'
            fresh = fresh_bluezone.MODE in spec
            outcome = directory / ('worker-result.json' if fresh else 'wave-result.json')
            parent = self._parent(campaign, spec)
            identity = dict(wave_id=wave, campaign_id=campaign['campaign_id'], iteration=iteration)
            if 'attempt_id' in spec:
                identity['attempt_id'] = spec['attempt_id']
            packet = dict(spec, **identity, parent=parent)
            if directory.exists():
                if any(path.is_symlink() for path in (directory, request, outcome)):
                    raise ValueError('Parked wave files must belong to this wave')
                previous = read_object(outcome) if outcome.is_file() else {}
                if (previous.get('status') != 'awaiting_lifecycle' or previous.get('wave_id') != wave
                        or not request.is_file() or read_object(request) != packet):
                    raise ValueError('Only the same parked managed wave can be resumed')
            else:
                directory.mkdir(mode=0o700)
                write_json(request, packet)
            # A separate reader can observe this attempt without taking the lab's dispatch lock.
            owner = stack.enter_context(request.open('rb'))
            fcntl.flock(owner, fcntl.LOCK_EX)
            original = owner.read()
            stack.enter_context(self._publish_fresh_result(directory, fresh, identity))
            release = spec.get('release_gate')
            env = _worker_environment(
                fresh=fresh,
                release=bool(release),
                model_snapshot=spec.get('model_snapshot') or campaign.get('model_snapshot'),
            )
            if spec.get('target_profile') == BLUEZONE and not env.get('FACTORY_GPU_LOCK_DIR'):
                from .gui_wave_isolation import installed_bluezone_lock_dir
                if lock_dir := installed_bluezone_lock_dir():
                    env['FACTORY_GPU_LOCK_DIR'] = lock_dir
            # A worker in its own session may outlive Cockpit. Keep both the lab and
            # the specific attempt leased until the last owner exits.
            launch = {'pass_fds': (lock.fileno(), owner.fileno())}
            if release:
                from .release_gate.deployment import ROOT
                env['PYTHONPATH'] = str(ROOT)
                launch['cwd'] = ROOT
            timeout = int(os.environ.get('FACTORY_CONTINUOUS_WAVE_TIMEOUT_S', '28800'))
            campaign_id = campaign['campaign_id']
            log_path = directory / 'worker.log'
            if log_path.is_symlink():
                raise ValueError('Parked wave files must belong to this wave')
            env.setdefault('PYTHONUNBUFFERED', '1')
            log_mode = 'a' if log_path.exists() and directory.exists() else 'w'
            with log_path.open(log_mode, encoding='utf-8', buffering=1) as log_file:
                with self._process_lock:
                    if self._closed:
                        raise RuntimeError('Cockpit is shutting down')
                    self._cancelled_campaigns.discard(campaign_id)
                    child = subprocess.Popen(
                        [*command, str(request), str(outcome)], env=env, **self._popen_session_kwargs(),
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **launch,
                    )
                    self._processes[campaign_id] = (child, directory, identity.get('attempt_id'))
                    self._write_worker_pid(
                        directory,
                        pid=child.pid,
                        campaign_id=campaign_id,
                        wave=wave,
                        attempt_id=identity.get('attempt_id'),
                    )

                log_lock = threading.Lock()

                def _stream_worker_log() -> None:
                    import codecs
                    pipe = child.stdout
                    if pipe is None:
                        return
                    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
                    fd = pipe.fileno()
                    try:
                        while True:
                            chunk = os.read(fd, 4096)
                            if not chunk:
                                break
                            text = decoder.decode(chunk, final=False)
                            if text:
                                with log_lock:
                                    log_file.write(sanitize(text))
                                    log_file.flush()
                        tail = decoder.decode(b'', final=True)
                        if tail:
                            with log_lock:
                                log_file.write(sanitize(tail))
                                log_file.flush()
                    except OSError:
                        pass
                    finally:
                        try:
                            pipe.close()
                        except OSError:
                            pass

                pump = threading.Thread(target=_stream_worker_log, name=f'wave-log-{wave}', daemon=True)
                pump.start()
                timed_out = False
                try:
                    code = child.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self._terminate(child)
                    code = child.wait()
                finally:
                    self._terminate(child)
                    pump.join(timeout=2.0)
                    self._clear_worker_pid(directory)
                    with self._process_lock:
                        tracked = self._processes.get(campaign_id)
                        if tracked is not None and tracked[0] is child:
                            self._processes.pop(campaign_id, None)
                        cancelled_by_stop = campaign_id in self._cancelled_campaigns
                    if not cancelled_by_stop and (timed_out or child.returncode):
                        try:
                            # A normal error exit can leave a published report awaiting collection.
                            self._abandon_dispatch(directory, identity.get('attempt_id'),
                                                   cancelled=timed_out or self._closed or child.returncode < 0)
                        except (OSError, sqlite3.Error, ValueError) as exc:
                            # Preserve the worker's own diagnostic even when storage is unavailable.
                            with log_lock:
                                log_file.write(sanitize(f'\nLab queue cleanup failed ({type(exc).__name__})\n'))
                                log_file.flush()
            if (request.is_symlink() or not os.path.samestat(os.fstat(owner.fileno()), request.stat())
                    or request.read_bytes() != original):
                raise attempts.WaveAttemptError(attempts.diagnostic('superseded', 'worker'), 'superseded')
            if any(path.is_symlink() for path in (outcome, directory / 'wave-handoff.json',
                                                  directory / f'{wave}-leaderboard.json')):
                raise attempts.WaveAttemptError(attempts.diagnostic('invalid_result', 'worker'), 'incomplete')
            result = read_object(outcome) if outcome.is_file() else {}
            # Legacy custom workers may omit scope in a newly created exclusive directory.
            if any(key in result and (type(result[key]) is not type(value) or result[key] != value)
                   for key, value in identity.items()):
                raise attempts.WaveAttemptError(attempts.diagnostic('invalid_result', 'worker'), 'incomplete')
            if timed_out and result.get('status') != 'failed':
                stage = stage_evidence(directory)['stage']
                raise attempts.WaveAttemptError(attempts.diagnostic('worker_timeout', stage), 'abandoned')
            progress = attempts.delivery_progress(result, wave, spec.get('deliveries_per_run'))
            if result.get('status') in ('partial', 'paused', 'unsettled') or (
                    result.get('status') == 'completed' and attempts.incomplete_delivery(progress)):
                raise attempts.WaveAttemptError(attempts.diagnostic('incomplete_delivery', 'factory'), progress=progress)
            if code or not result or result.get('status') == 'failed' or result.get('error'):
                failure = attempts.worker_failure(result, directory, code, progress=progress)
                if release and result.get('release_error'):
                    from .release_gate.contract import GateError
                    raise GateError('failed', result['release_error']) from failure
                raise failure
            if result.get('wave_id') == wave and result.get('status') == 'awaiting_lifecycle':
                return result
            if (result.get('wave_id') != wave or result.get('status') != 'completed'
                    or result.get('terminal', True) is not True):
                raise ValueError('Wave worker did not return matching completion evidence')
            handoff = read_object(directory / 'wave-handoff.json')
            board = read_object(directory / f'{wave}-leaderboard.json')
            if (handoff.get('schema') != 'factory.wave-handoff/1'
                    or handoff.get('campaign_id') != wave or board.get('campaign_id') != wave
                    or handoff.get('target_profile') != spec['target_profile']):
                raise ValueError('Wave artifacts do not match the active wave')
            if tuple(command) == BUILTIN_WORKER and 'lab_dispatch' not in result:
                raise ValueError('Built-in wave worker did not return a Lab dispatch receipt')
            if 'lab_dispatch' in result:
                from .bluezone_wave_dispatch import verify_wave_report

                if (result.get('report_sha256') != result['lab_dispatch']['report_sha256']
                        or handoff.get('attempt_id') != identity.get('attempt_id')):
                    raise ValueError('Wave attempt differs from the Lab dispatch receipt')
                verify_wave_report(directory, handoff, board, campaign['campaign_id'], result['report_sha256'])
            if release:
                from .release_gate.evidence import wave_evidence
                return dict(result, release_evidence=wave_evidence(directory, release, campaign['campaign_id']))
            if fresh:
                from .fresh_bluezone_evidence import certify

                if handoff.get('continuous_campaign_id') != campaign['campaign_id']:
                    raise ValueError('Fresh Bluezone evidence belongs to a different campaign')
                winner = certify(directory, handoff, board, spec[fresh_bluezone.MODE], result)
                if 'lab_dispatch' not in result:
                    report_path = directory / 'lab-report.json'
                    write_json(report_path, {
                        'schema': 'factory.bluezone-lab-report/1',
                        'campaign_id': campaign['campaign_id'],
                        'wave_id': wave,
                        'target_profile': spec['target_profile'],
                        'model': spec[fresh_bluezone.MODE]['model'],
                        'leaderboard_sha256': hashlib.sha256((directory / f'{wave}-leaderboard.json').read_bytes()).hexdigest(),
                        'results': board['results'],
                    })
                    result['report_sha256'] = hashlib.sha256(report_path.read_bytes()).hexdigest()
                write_json(directory / 'wave-result.json', result)
            else:
                # A pre-fix worker can report success despite retaining an unsettled batch.
                # Legacy workers without batch accounting may only report the winning arm.
                if progress or handoff.get('batch_failures'):
                    handoff_progress = attempts.delivery_progress(dict(
                        requested_deliveries=spec['deliveries_per_run'], actual_deliveries=len(handoff['deliveries']),
                        batch_failures=handoff.get('batch_failures', []),
                    ), wave, spec['deliveries_per_run'])
                    if attempts.incomplete_delivery(handoff_progress):
                        raise attempts.WaveAttemptError(attempts.diagnostic('incomplete_delivery', 'factory'),
                                                        progress=handoff_progress)
                if 'lab_dispatch' in result:
                    winner = _dispatch_winner(handoff, board, result)
                else:
                    winner = _winner(handoff, board)
                    retained = result.get('winner') or {}
                    if retained.get('id') != winner['id'] or retained.get('decode_tok_s') != winner['decode_tok_s']:
                        raise ValueError('Worker winner does not match the certified leaderboard')
                if handoff.get('resident') or (directory / 'lab' / 'sweep.json').is_file():
                    _managed_report(directory, campaign['campaign_id'], handoff, board, result,
                                    time.monotonic() - started)
            if digest := result.get('report_sha256'):
                campaign_report(directory, campaign['campaign_id'], digest)
            return dict(result, best_candidate_id=winner['id'], best_decode_tok_s=winner['decode_tok_s'])

    @staticmethod
    @contextmanager
    def _publish_fresh_result(directory, fresh, identity):
        try:
            yield
        except Exception as exc:
            if fresh:
                from .fresh_bluezone_evidence import recover_custody

                details = attempts.exception_details(exc)
                if details['status'] != 'superseded':
                    # Keep the Fresh Bluezone failure contract. Only a worker verdict proves a terminal attempt.
                    result = dict(identity, **details)
                    result.update(status='failed', error=result.pop('reason'))
                    write_json(directory / 'wave-result.json', result)
                    recover_custody(directory)
            raise

    def _parent(self, campaign, spec):
        candidate = spec.get('resolved_parent_winner')
        if not candidate:
            return None
        if candidate == 'latest':
            raise ValueError('No certified parent is available for latest')
        prior = next((run['wave_id'] for run in reversed(campaign['iterations'][:spec['iteration'] - 1])
                      if run.get('best_candidate_id') == candidate and WAVE_ID.fullmatch(run.get('wave_id') or '')), None)
        if prior is None and (matched := MANAGED_WINNER.fullmatch(candidate)):
            prior = matched[1]
        if prior is not None:
            directory = self.root / prior
            result = read_object(directory / 'wave-result.json')
            winner = result.get('winner')
            if (result.get('status') == 'completed' and result.get('wave_id') == prior
                    and isinstance(winner, dict) and winner.get('id') == candidate):
                handoff = directory / 'wave-handoff.json'
                if handoff.is_file() and candidate in _quality_deliveries(read_object(handoff)):
                    raise ValueError('Requested parent requires separate Lab quality certification')
                return dict(winner, wave_id=prior)
            raise ValueError('Requested parent is missing matching winner evidence')
        return {'id': candidate}


def _quality_deliveries(handoff):
    return {row['combo_id'] for row in handoff['deliveries']
            if lab_quality.requires_quality(row.get('cdr_traits', ()), row.get('gate_policy'))}


def _ranked(handoff, board, *, allow_empty=False):
    deliveries = {row['combo_id']: row for row in handoff['deliveries']}
    quality = _quality_deliveries(handoff)
    expected_gpus = set(handoff.get('gpu_ids', []))
    vram_limit = handoff.get('vram_limit_mib')
    if expected_gpus and (len(expected_gpus) != 2 or not _speed(vram_limit)):
        raise ValueError('Wave must identify its two GPU leases and VRAM budget')
    eligible = []
    for row in board['results']:
        if row.get('id') not in deliveries or row.get('id') in quality or row.get('role') == 'baseline':
            continue
        if row.get('status') in bluezone_screen.UNRANKED:
            continue
        if handoff.get('fast_screen') and not bluezone_screen.verified_finalist(row, expected_gpus):
            continue
        if row.get('parity') is not True or row.get('stage1_ok') is not True:
            continue
        tiers = row.get('gpu_results') or {}
        gpu_sets = []
        for tier in ('tier1', 'tier2'):
            values = tiers.get(tier) or []
            gpus = {sample.get('gpu') for sample in values if sample.get('parity') is True
                    and isinstance(sample.get('gpu'), str) and _speed(sample.get('decode_tok_s'))
                    and (not expected_gpus or (
                        sample['gpu'] in expected_gpus and _speed(sample.get('vram_peak_mib'))
                        and sample['vram_peak_mib'] <= vram_limit
                        and _speed(sample.get('ttft_p95_ms')) and _speed(sample.get('itl_p95_ms'))
                    ))}
            if len(values) == len(gpus) == 2:
                gpu_sets.append(gpus)
        if len(gpu_sets) == 2 and gpu_sets[0] == gpu_sets[1] and _speed(row.get('decode_tok_s')):
            if handoff.get('resident'):
                from .bluezone_resident import verified_residency
                if not verified_residency(deliveries[row['id']], row, screened=handoff.get('fast_screen')):
                    continue
            paired_rate = sum(sample['decode_tok_s'] for sample in tiers['tier2']) / 2
            if math.isclose(paired_rate, row['decode_tok_s'], rel_tol=1e-6):
                eligible.append(row)
    if not eligible and not allow_empty:
        if quality:
            raise ValueError('Wave has no eligible carryover winner. Flagged deliveries need separate Lab quality certification')
        raise ValueError('Wave has no parity-qualified Tier-1 and Tier-2 measurement on both GPUs')
    return sorted(eligible, key=lambda row: -row['decode_tok_s'])


def _winner(handoff, board):
    return _ranked(handoff, board)[0]


def _dispatch_winner(handoff, board, result):
    """Tie the winning launch to the verified build, even when several arms share a binary."""
    from .release import digest_of

    winner = _winner(handoff, board)
    delivery = next(row for row in handoff['deliveries'] if row['combo_id'] == winner['id'])
    expected = dict(id=winner['id'], decode_tok_s=winner['decode_tok_s'], quant=delivery['quant'],
                    runtime=delivery['runtime'], base_commit=delivery['source']['base_commit'],
                    head_tree=delivery['source']['head_tree'])
    retained = result.get('winner') or {}
    if digest_of({key: retained.get(key) for key in expected}) != digest_of(expected):
        raise ValueError('Worker winner does not match the certified Lab launch')
    return winner


def _speed(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _normalized_runtime_signature(runtime):
    if not isinstance(runtime, dict):
        return (), ()
    env_map = {}
    for k, v in (runtime.get('switches') or {}).items():
        if isinstance(v, bool):
            env_map[str(k)] = '1' if v else '0'
    for k, v in (runtime.get('env') or {}).items():
        env_map[str(k)] = str(v)
    env = tuple(sorted(env_map.items()))
    args = runtime.get('args')
    if isinstance(args, (list, tuple)):
        launch = tuple(str(x) for x in args)
    elif isinstance(runtime.get('launch'), dict):
        pairs = []
        for flag, val in sorted(runtime['launch'].items()):
            pairs.extend((str(flag), str(val)))
        launch = tuple(pairs)
    else:
        launch = ()
    return env, launch


def _manifest_row_runtime_signature(row):
    env = tuple(sorted((str(k), str(v)) for k, v in (row.get('env_flags') or {}).items()))
    pairs = []
    for flag, val in sorted((row.get('launch_flags') or {}).items()):
        pairs.extend((str(flag), str(val)))
    return env, tuple(pairs)


def _match_cdr_manifest_row(manifest, *, source_tree=None, runtime=None, used_indices=None):
    if not isinstance(manifest, dict):
        return None, None
    sources = manifest.get('sources') or {}
    rows = manifest.get('deliveries') or []
    used = used_indices if used_indices is not None else set()
    rt_sig = _normalized_runtime_signature(runtime) if runtime is not None else None
    tree_matches = []
    for idx, row in enumerate(rows):
        if idx in used or not isinstance(row, dict) or 'composition_error' in row:
            continue
        skey = row.get('source_key')
        src = sources.get(skey) if isinstance(skey, str) else None
        if source_tree is not None and (not isinstance(src, dict) or src.get('tree') != source_tree):
            continue
        tree_matches.append((idx, row))
    if not tree_matches:
        return None, None
    if rt_sig is not None:
        for idx, row in tree_matches:
            if _manifest_row_runtime_signature(row) == rt_sig:
                return idx, row
    return tree_matches[0]


def _upstream_cdr_artifacts(store, task_id, nodes, delivery):
    """Return ``(manifest, report, record)`` for an upstream direct ``combine_cdr`` node, if any."""
    if not hasattr(store, '_db'):
        return None, None, None
    from .scheduler import _host_records

    by_id = {node['node_id']: node for node in nodes}
    ancestors = set()
    pending = list(delivery.get('depends_on') or ())
    while pending:
        nid = pending.pop()
        if nid in ancestors:
            continue
        ancestors.add(nid)
        parent = by_id.get(nid)
        if parent:
            pending.extend(parent.get('depends_on') or ())
    if not ancestors:
        return None, None, None

    def _load_json(info, fallback_path):
        if isinstance(info, dict) and info.get('id') and hasattr(store, 'artifact_bytes'):
            try:
                parsed = json.loads(store.artifact_bytes(task_id, info['id']))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
        if isinstance(fallback_path, str) and fallback_path:
            path = Path(fallback_path)
            if path.is_file():
                try:
                    parsed = json.loads(path.read_text(encoding='utf-8'))
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    pass
        return None

    for _, record, _ in reversed(_host_records(store, task_id, 'direct_combine_cdr')):
        if record.get('node_id') not in ancestors:
            continue
        artifacts = record.get('artifacts') or {}
        manifest = _load_json(artifacts.get('manifest'), record.get('manifest_path'))
        report = _load_json(artifacts.get('report'), record.get('report_path'))
        if manifest is not None or report is not None:
            return manifest, report, record
    return None, None, None


def _reconcile_cdr_report(report, deliveries, wave_name, *, manifest=None):
    from . import cdr_pipeline

    if not isinstance(report, dict) or report.get('schema') != cdr_pipeline.CDR_REPORT_SCHEMA:
        return None
    funnel = report.get('funnel')
    rows = report.get('matrix')
    if (not isinstance(funnel, dict)
            or not all(type(funnel.get(key)) is int for key in cdr_pipeline.FUNNEL_COUNTS)
            or not isinstance(rows, list)
            or len(rows) < len(deliveries)
            or (not deliveries and rows)
            or not all(isinstance(row, dict) and isinstance(row.get('combo_id'), str)
                       and isinstance(row.get('choices'), dict) for row in rows)):
        return None
    by_combo = {row['combo_id']: idx for idx, row in enumerate(rows)}
    if len(by_combo) != len(rows):
        return None

    used_rows = set()
    used_manifest = set()
    mapped = []
    report_wave = report.get('wave_id')
    for pos, delivery in enumerate(deliveries, start=1):
        did = delivery['id']
        matched_idx = None
        for candidate_id in (did, delivery.get('cdr_combo_id'), delivery.get('original_combo_id')):
            if isinstance(candidate_id, str) and candidate_id in by_combo and by_combo[candidate_id] not in used_rows:
                matched_idx = by_combo[candidate_id]
                break
        if matched_idx is None and isinstance(delivery.get('choices'), dict):
            skey = delivery.get('cdr_source_key')
            for idx, row in enumerate(rows):
                if idx in used_rows:
                    continue
                if row.get('choices') == delivery['choices'] and (skey is None or row.get('source_key') == skey):
                    matched_idx = idx
                    break
        if matched_idx is None and isinstance(manifest, dict):
            head_tree = (delivery.get('source') or {}).get('head_tree')
            midx, mrow = _match_cdr_manifest_row(
                manifest, source_tree=head_tree, runtime=delivery.get('runtime'), used_indices=used_manifest,
            )
            if midx is not None and mrow is not None:
                cid = mrow.get('combo_id')
                if isinstance(cid, str) and cid in by_combo and by_combo[cid] not in used_rows:
                    used_manifest.add(midx)
                    matched_idx = by_combo[cid]
        if (matched_idx is None and len(rows) == len(deliveries)
                and isinstance(report_wave, str) and report_wave):
            positional_id = f'{report_wave}-{pos}'
            idx = by_combo.get(positional_id)
            if idx is not None and idx not in used_rows:
                d_choices = delivery.get('choices')
                if d_choices is None or rows[idx].get('choices') == d_choices:
                    matched_idx = idx
        if matched_idx is None:
            return None
        used_rows.add(matched_idx)
        row_copy = json.loads(json.dumps(rows[matched_idx]))
        if row_copy['combo_id'] != did:
            row_copy.setdefault('original_combo_id', row_copy['combo_id'])
            row_copy['combo_id'] = did
        mapped.append(row_copy)

    reconciled = json.loads(json.dumps(report))
    reconciled['wave_id'] = wave_name
    reconciled['matrix'] = mapped
    return reconciled


def _ensure_wave_cdr_report(directory, spec, shape, deliveries, board, *, source_report=None):
    from . import cdr_pipeline

    candidates = []
    if isinstance(source_report, dict):
        candidates.append(source_report)
    try:
        candidates.append(read_object(directory / 'cdr-filter-report.json'))
    except (FileNotFoundError, ValueError):
        pass
    seen_paths = set()
    report_paths = []
    seen_inline = set()
    for delivery in deliveries:
        rpath = delivery.get('cdr_report_path')
        if isinstance(rpath, str) and rpath and rpath not in seen_paths:
            seen_paths.add(rpath)
            report_paths.append(rpath)
            try:
                candidates.append(read_object(Path(rpath)))
            except (FileNotFoundError, ValueError, OSError):
                pass
        inline_rep = delivery.get('cdr_report')
        if isinstance(inline_rep, dict) and id(inline_rep) not in seen_inline:
            seen_inline.add(id(inline_rep))
            candidates.append(inline_rep)
    manifest = None
    for mpath in (
        directory / 'cdr-composed-manifest.json',
        *(Path(p).with_name('cdr-composed-manifest.json') for p in report_paths),
    ):
        try:
            manifest = read_object(mpath)
            break
        except (FileNotFoundError, ValueError, OSError):
            continue

    report = None
    for candidate in candidates:
        reconciled = _reconcile_cdr_report(candidate, deliveries, directory.name, manifest=manifest)
        if reconciled is not None:
            report = reconciled
            break

    matching_report = report is not None
    rows = report.get('matrix') if matching_report else []
    if not matching_report or any(not _speed(row.get('predicted_tok_s')) for row in rows):
        fallback = cdr_pipeline.run_cdr_filter_pipeline(
            deliveries, wave_id=directory.name, target_profile=spec['target_profile'],
            deliveries_budget=spec['deliveries_per_run'], dimension_shape=shape,
            pack=spec.get('prediction_pack') or {'quant_family': spec.get('weight_quant')},
        )
        if matching_report:
            predictions = {row['combo_id']: row['predicted_tok_s'] for row in fallback['matrix']}
            for row in rows:
                if not _speed(row.get('predicted_tok_s')):
                    row['predicted_tok_s'] = predictions[row['combo_id']]
        else:
            report = fallback
    report = cdr_pipeline.attach_lab_effectiveness(report, board['results'])
    cdr_pipeline.write_cdr_artifacts(directory, report)
    return report


def _calibrate_wave_predictor(store, task_id, spec, cdr_report, board, *, full_gpu=True):
    """Feed certified Lab stock and passing candidate measurements back into perf_predictor."""
    import inspect
    from . import perf_predictor
    from .store import NotFound

    target_profile = spec.get('target_profile') or BLUEZONE
    wave = (cdr_report or {}).get('wave_id') or spec.get('wave_id') or task_id
    try:
        store.get_task(task_id)
    except NotFound:
        if spec.get('campaign_id') == task_id:
            _ensure_campaign_task(store, spec)
        else:
            return None

    cal_kind_fn = getattr(perf_predictor, '_calibration_kind', None)
    kind = cal_kind_fn(target_profile) if callable(cal_kind_fn) else getattr(
        perf_predictor, 'CALIBRATION_KIND', 'predictor_calibration',
    )
    existing_ids = {
        row[0] for row in store._db.execute(
            '''SELECT json_extract("values", '$.last_request_id') FROM observations WHERE kind=?''',
            (kind,),
        ).fetchall()
        if row[0]
    }
    pack = spec.get('prediction_pack') or {'quant_family': spec.get('weight_quant')}
    updated = None

    def _supports_kw(fn, name):
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _latest_cal():
        if _supports_kw(perf_predictor.latest_calibration, 'target_profile'):
            return perf_predictor.latest_calibration(store, target_profile=target_profile)
        return perf_predictor.latest_calibration(store)

    def _predict_stock(cal):
        kw = {'full_gpu': full_gpu}
        if _supports_kw(perf_predictor.predict_candidate, 'target_profile'):
            kw['target_profile'] = target_profile
        if _supports_kw(perf_predictor.predict_candidate, 'calibration'):
            kw['calibration'] = cal
        return perf_predictor.predict_candidate(pack, **kw)['predicted_decode_tok_s']

    def _run_calibrate(req_id, pred_tok_s, meas_tok_s):
        kw = {
            'predicted_decode_tok_s': float(pred_tok_s),
            'measured_decode_tok_s': float(meas_tok_s),
            'full_gpu': full_gpu,
        }
        if _supports_kw(perf_predictor.calibrate_predictor, 'target_profile'):
            kw['target_profile'] = target_profile
        return perf_predictor.calibrate_predictor(store, task_id, req_id, **kw)

    results = (board or {}).get('results') or ()
    stock = next(
        (row for row in results if row.get('role') == 'baseline'
         and row.get('parity') is True and _speed(row.get('decode_tok_s'))),
        None,
    )
    if stock is not None:
        stock_req = f'{wave}:stock'
        if stock_req not in existing_ids:
            cal = _latest_cal()
            pred_stock = _predict_stock(cal)
            if _speed(pred_stock):
                updated = _run_calibrate(stock_req, pred_stock, stock['decode_tok_s'])
                existing_ids.add(stock_req)

    for row in (cdr_report or {}).get('matrix') or ():
        if not isinstance(row, dict) or row.get('parity') is not True:
            continue
        cid = row.get('combo_id')
        pred = row.get('predicted_tok_s')
        actual = row.get('actual_tok_s')
        if not isinstance(cid, str) or not cid or not _speed(pred) or not _speed(actual):
            continue
        cand_req = f'{wave}:{cid}'
        if cand_req in existing_ids:
            continue
        updated = _run_calibrate(cand_req, pred, actual)
        existing_ids.add(cand_req)

    return updated or _latest_cal()


def _source_quality_required(package):
    from .lab_manager import PAIRED_VERIFICATION_EXTENSION
    from .lab_packaging import WAVE_COMPARISON_EXTENSION
    from .lab_screening import gate_policy

    comparison = (package['lab_task'].get('extensions') or {}).get(WAVE_COMPARISON_EXTENSION) or {}
    if lab_quality.requires_quality(comparison.get('cdr_traits', ()), comparison.get('gate_policy')):
        return True
    contract = package['contract']['document']
    fixture = (contract.get('extensions') or {}).get(PAIRED_VERIFICATION_EXTENSION)
    return fixture is not None and lab_quality.requires_quality(fixture.get('cdr_traits', ()), gate_policy(fixture))


_SCORECARD_INFRA_CCS = frozenset({'factory.source_workbench', 'scheduler.select_cdr_wave'})


def _scorecard_owners(store, task, nodes, delivery, *, source_head_tree=None):
    """Attribute deliveries to every verified frozen CC owner of accepted source diffs (#594).

    - Infrastructure verifiers (``factory.source_workbench``, ``scheduler.select_cdr_wave``)
      co-bound on writable diffs are excluded so single-CC Planner waves are not dropped.
    - Host-direct CDR merge nodes (``combine_cdr``) are traversed for their upstream
      ``integrate_*`` lanes without requiring a ``frozen_binding`` on the merge node itself.
    - Multi-CC ``combine_cdr`` waves resolve per-lane CC owners via ``cdr-composed-manifest.json``
      (when available and matching ``source_head_tree``) and each lane's ``frozen_binding``.
      A matched manifest combo with zero active code lanes (e.g. stock + runtime flag) returns
      ``[]`` rather than falling through to all upstream CCs, and an unowned sibling lane does
      not poison a valid combo that excludes it.
    """
    from . import scheduler_direct
    from .final_binding import frozen_binding
    from .node_check import CheckError, accepted_groups, effective_spec

    task_id = task['task_id']
    pending = list(delivery.get('depends_on', []))
    seen = set()
    owners_by_node = {}
    unowned_nodes = set()
    by_id = {node['node_id']: node for node in nodes}
    try:
        while pending:
            node_id = pending.pop()
            if node_id in seen or node_id not in by_id:
                continue
            seen.add(node_id)
            node = by_id[node_id]
            pending.extend(node.get('depends_on', []))
            if scheduler_direct.is_direct_cdr_node(node):
                continue
            diffs = {name for name, _ in accepted_groups(store, task_id, node, kind='diff')}
            if not diffs:
                continue
            spec = effective_spec(task, node) or {}
            binding = frozen_binding(store, task_id, node_id)
            if not binding:
                unowned_nodes.add(node_id)
                continue
            cc_by_diff = {name: set() for name in diffs}
            for cc in spec.get('ccs', []):
                cc_id = cc.get('cc')
                if not cc_id or cc_id in _SCORECARD_INFRA_CCS:
                    continue
                for name in diffs.intersection(cc.get('outputs', ())):
                    cc_by_diff[name].add(cc_id)
            if any(len(ccs) != 1 for ccs in cc_by_diff.values()):
                unowned_nodes.add(node_id)
                continue
            node_owners = set()
            missing_pin = False
            for cc_id in set.union(*cc_by_diff.values()):
                pin = binding['releases'].get(cc_id)
                if not pin:
                    missing_pin = True
                    break
                node_owners.add((cc_id, pin['release'], node_id))
            if missing_pin or not node_owners:
                unowned_nodes.add(node_id)
                continue
            owners_by_node[node_id] = sorted(node_owners)
    except (CheckError, ValueError, KeyError):
        return []

    all_diff_nodes = set(owners_by_node) | unowned_nodes
    if not all_diff_nodes:
        return []

    manifest = scheduler_direct._upstream_cdr_manifest(store, task_id, delivery)
    manifest_matched = False
    matched_lanes = set()
    if isinstance(manifest, dict) and source_head_tree:
        sources = manifest.get('sources') or {}
        for row in manifest.get('deliveries') or ():
            if 'composition_error' in row:
                continue
            src = sources.get(row.get('source_key'))
            if not isinstance(src, dict) or src.get('tree') != source_head_tree:
                continue
            manifest_matched = True
            for choice in (row.get('choices') or {}).values():
                if isinstance(choice, str) and choice != 'stock' and choice in all_diff_nodes:
                    matched_lanes.add(choice)

    if manifest_matched:
        if not matched_lanes or (matched_lanes & unowned_nodes):
            return []
        selected_nodes = matched_lanes
    else:
        if unowned_nodes or not owners_by_node:
            return []
        selected_nodes = set(owners_by_node)

    by_identity = {}
    for node_id in sorted(selected_nodes):
        for cc_id, release, nid in owners_by_node[node_id]:
            by_identity.setdefault((cc_id, release), nid)
    return [
        dict(cc_id=cc_id, release=release, node_id=nid, task_id=task_id, home=store.home)
        for (cc_id, release), nid in sorted(by_identity.items())
    ]


def _scorecard_owner(store, task, nodes, delivery):
    """Attribute deliveries with a single frozen owner of accepted source diffs."""
    owners = _scorecard_owners(store, task, nodes, delivery)
    return owners[0] if len(owners) == 1 else None


def _campaign_home(directory, spec):
    wave_id(spec['campaign_id'], spec['iteration'])
    return directory.parent / spec['campaign_id'] / 'factory'


def _ensure_campaign_task(store, spec):
    from .store import NotFound

    try:
        store.get_task(spec['campaign_id'])
    except NotFound:
        store.create_task(dict(task_id=spec['campaign_id'], objective='Managed campaign evidence'))


def _campaign_record(store, spec, kind, key, values):
    from .cc_scorecard import PROVENANCE
    from .store import NotFound

    task = spec['campaign_id']
    if not store._db.in_transaction:
        _ensure_campaign_task(store, spec)
    transaction = nullcontext() if store._db.in_transaction else store._transaction()
    with transaction:
        try:
            row = store.read(task, key)
        except NotFound:
            return store._insert('observations', dict(task_id=task, obs_id=key, kind=kind, values=values,
                                 host_run=PROVENANCE, source_artifacts=[], error={}, confidence=None,
                                 limitations='Managed campaign provenance.', created=time.time()))
        if (row['kind'], row['host_run'], row['values']) != (kind, PROVENANCE, values):
            raise ValueError(f'Campaign record changed: {key}')
        return row


def _lane_offer_history(directory, spec):
    from .cc_scorecard import PROVENANCE
    from .store import Store, encoded

    offers = {}
    with Store(_campaign_home(directory, spec)) as store:
        for (raw,) in store._db.execute('SELECT "values" FROM observations WHERE task_id=? AND kind=? AND host_run=?',
                                        (spec['campaign_id'], 'cc_lane_offer', encoded(PROVENANCE))):
            packet = json.loads(raw)
            if packet['target_profile'] == spec['target_profile']:
                for release in packet['releases']:
                    offers[release] = offers.get(release, 0) + 1
    return offers


def _campaign_batch_size(store, spec, directory, current, legacy):
    from .cc_scorecard import PROVENANCE
    from .store import NotFound

    key = f'cc-wave-batches:{directory.name}'
    task_id = spec['campaign_id']
    try:
        record = store.read(task_id, key)
    except NotFound:
        try:
            first_plan = store.read(task_id, f'cc-wave-plan:{directory.name}:1')
        except NotFound:
            width = current
        else:
            if first_plan['kind'] != 'cc_wave_plan' or first_plan['host_run'] != PROVENANCE:
                raise ValueError('Invalid retained wave plan provenance')
            width = legacy
        record = _campaign_record(store, spec, 'cc_wave_batches', key, dict(width=width))
    width = record['values']['width']
    if (record['kind'] != 'cc_wave_batches' or record['host_run'] != PROVENANCE
            or type(width) is not int or width < 1):
        raise ValueError('Invalid retained batch width')
    return width


def _record_lane_offers(directory, spec, plan_dir):
    from .store import Store

    selection = read_object(plan_dir / 'selection.json')
    releases = selection.get('lifecycle_offers', {})
    if releases:
        with Store(_campaign_home(directory, spec)) as store:
            _campaign_record(store, spec, 'cc_lane_offer', f'cc-lane-offer:{plan_dir.name}',
                             dict(target_profile=spec['target_profile'], releases=sorted(releases.values())))


def _wave_receipt_history(directory, spec):
    from .cc_scorecard import certified_receipts
    from .store import Store

    home = _campaign_home(directory, spec)
    if not home.is_dir():
        return []
    with Store(home) as store:
        return certified_receipts(store, spec['target_profile'], campaign_id=spec['campaign_id'],
                                  before=spec['iteration'])


def _retained_wave_plan(store, spec, directory, key, request_sha):
    from . import ai_planner, intent_compiler
    from .cc_scorecard import PROVENANCE
    from .store import NotFound

    try:
        row = store.read(spec['campaign_id'], key)
    except NotFound:
        return None
    values = row['values']
    if (row['kind'] != 'cc_wave_plan' or row['host_run'] != PROVENANCE
            or values['request_sha256'] != request_sha
            or not ai_planner.PLAN_ID.fullmatch(values['plan_id'])
            or not intent_compiler.INTENT_ID.fullmatch(values['intent_id'])):
        raise ValueError('Retained Planner run differs from the managed wave request')
    plan_dir = directory / values['plan_id']
    intent_dir = directory / values['intent_id']
    if any(path.resolve() != path for path in (plan_dir, intent_dir)):
        raise ValueError('Retained Planner run must stay within the managed wave')
    raw = (intent_dir / 'contract.yaml').read_bytes()
    if (hashlib.sha256(raw).hexdigest() != values['task_input_sha256']
            or raw != (plan_dir / 'task_input.yaml').read_bytes()):
        raise ValueError('Retained Planner TaskInput differs from the managed wave contract')
    status = ai_planner.PlanningRun.load(plan_dir).status
    if status.get('intent_run_id') != values['intent_id']:
        raise ValueError('Retained Planner intent differs from the managed wave')
    return intent_dir, plan_dir, status


def _update_cc_scorecard(directory, spec, deliveries, results, *,
                         certified=False, diagnostic=False, handoff=None, board=None):
    from . import cc_scorecard
    from .store import NotFound, Store, encoded

    receipts, owners = [], {}
    by_id = {row['id']: row for row in results}
    control = next((row for row in results if row.get('role') == 'baseline' and row.get('parity') is True), {})
    control_pair = control.get('gpu_results', {}).get('tier2', [])
    qualified = set()
    if certified:
        _winner(handoff, board)
        for row in results:
            try:
                _winner(handoff, {'results': [row]})
            except ValueError:
                continue
            qualified.add(row['id'])
        if (spec.get('parent') or len(control_pair) != 2
                or set(handoff.get('gpu_ids', ())) != {r.get('gpu') for r in control_pair}
                or not all(row.get('parity') is True and _speed(row.get('decode_tok_s')) for row in control_pair)
                or not _speed(control.get('decode_tok_s'))
                or not math.isclose(math.fsum(row['decode_tok_s'] for row in control_pair) / 2,
                                    control['decode_tok_s'], rel_tol=1e-6)):
            control_pair = []
        elif any(not all(_speed(row.get(key)) for key in ('ttft_p95_ms', 'itl_p95_ms', 'vram_peak_mib'))
                 or row['vram_peak_mib'] > handoff['vram_limit_mib'] for row in control_pair):
            control_pair = []
    for delivery in deliveries:
        raw_owners = delivery.get('cc_scorecard_owners')
        if raw_owners:
            delivery_owners = list(raw_owners)
        elif delivery.get('cc_scorecard_owner'):
            delivery_owners = [delivery['cc_scorecard_owner']]
        else:
            delivery_owners = []
        result = by_id.get(delivery['id'])
        if not delivery_owners or result is None:
            continue
        build = bool(delivery.get('executable_sha256'))
        tier1 = result.get('gpu_results', {}).get('tier1', [])
        tier2 = result.get('gpu_results', {}).get('tier2', [])
        samples = [*tier1, *tier2]
        spent = [*result.get('gpu_results', {}).get('screen', []), *samples]
        if build and (not spent or any('gpu_seconds' not in row for row in spent)):
            continue
        # Even an exception with an empty message leaves metered work but no parity verdict.
        usage_only = (result.get('status') in bluezone_screen.UNRANKED
                      or any('error' in row for row in samples))
        parity = None
        pairs = []
        if not usage_only and build and samples:
            parity = all(row.get('parity') is True for row in samples)
            if parity and delivery['id'] in qualified and result.get('quant') == control.get('quant'):
                pairs = cc_scorecard.device_pairs(control_pair, tier2)
                if cc_scorecard.paired_effect(pairs) is None:
                    pairs = []
        if diagnostic and build and parity is not False and not usage_only:
            continue
        multi_owner = len(delivery_owners) > 1
        for owner in delivery_owners:
            dispatch_id = f"{delivery['id']}::{owner['cc_id']}" if multi_owner else delivery['id']
            finding_id = 'cc-wave-finding:' + dispatch_id
            receipt = dict(dispatch_id=dispatch_id, wave_id=directory.name, wave_number=spec['iteration'],
                           target_profile=spec['target_profile'], cc_id=owner['cc_id'], release=owner['release'],
                           build_passed=build, parity_passed=parity,
                           control_tok_s=math.fsum(p['control'] for p in pairs) / 2 if pairs else None,
                           candidate_tok_s=math.fsum(p['candidate'] for p in pairs) / 2 if pairs else None,
                           gpu_minutes=math.fsum(sample['gpu_seconds'] for sample in spent) / 60,
                           finding_id=finding_id)
            if pairs:
                receipt['device_pairs'] = pairs
            with Store(owner['home']) as store:
                task_id = owner['task_id']
                values = dict(receipt, node_id=owner['node_id'])
                try:
                    finding = store.read(task_id, finding_id)
                except NotFound:
                    store.append_observation(task_id, dict(
                        obs_id=finding_id, kind='cc_wave_finding', values=values, host_run=cc_scorecard.PROVENANCE,
                        limitations='Pinned CC owner of a managed wave delivery.'))
                else:
                    if finding['host_run'] != cc_scorecard.PROVENANCE or finding['values'] != values:
                        raise ValueError('Conflicting CC wave finding')
                cc_scorecard.record_wave_receipts(store, task_id, [receipt])
            receipts.append(receipt)
            owners[finding_id] = owner
    target = spec['target_profile']
    with Store(_campaign_home(directory, spec)) as store:
        _ensure_campaign_task(store, spec)
        with store._transaction():
            if certified or diagnostic:
                evidence = cc_scorecard.verified_receipts(store, spec['target_profile'], directory.name)
                if evidence != sorted(receipts, key=lambda row: row['dispatch_id']):
                    raise ValueError('Wave evidence does not reconcile with the campaign ledger')

                def digest(value):
                    return hashlib.sha256(encoded(value).encode()).hexdigest()

                _campaign_record(store, spec, 'cc_campaign_wave_commit', f'cc-wave-commit:{directory.name}',
                                 dict(wave_id=directory.name, wave_number=spec['iteration'],
                                      target_profile=spec['target_profile'], dispatch_sha256=digest(evidence),
                                      performance_certified=certified, handoff_sha256=digest(handoff),
                                      leaderboard_sha256=digest(board)))
            history = cc_scorecard.certified_receipts(store, target, campaign_id=spec['campaign_id'],
                                                     before=spec['iteration'] + 1)
            committed = [row for row in history if row['wave_id'] == directory.name]
            if certified or diagnostic:
                if committed != evidence:
                    raise ValueError('Committed wave evidence does not reconcile with its dispatch ledger')
                prior = [row for row in history if row['wave_id'] != directory.name]
                previous = cc_scorecard.compute_scorecard(prior, target_profile=target)
                existing = {row['parent_release'] for row in previous['rsi_nominations']}
                current = cc_scorecard.compute_scorecard(history, target_profile=target)
                for nomination in current['rsi_nominations']:
                    owner = owners.get(nomination['finding_id'])
                    if owner and nomination['parent_release'] not in existing:
                        cc_scorecard.publish_repair_nomination(store, owner['task_id'], nomination)
    write_json(directory / 'cc-wave-receipts.json',
               dict(wave_id=directory.name, target_profile=target, dispatches=committed))
    return cc_scorecard.write_scorecard(directory, history, target_profile=target)


def _safe_update_cc_scorecard(directory, spec, deliveries, results, *,
                              certified=False, diagnostic=False, handoff=None, board=None):
    """Best-effort post-Lab CC scorecard persistence; never fails a completed Lab wave (#594)."""
    import sqlite3
    from .store import Store

    try:
        _update_cc_scorecard(
            directory, spec, deliveries, results,
            certified=certified, diagnostic=diagnostic, handoff=handoff, board=board,
        )
        return None
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
        warning = {
            'wave_id': directory.name,
            'campaign_id': spec.get('campaign_id'),
            'iteration': spec.get('iteration'),
            'target_profile': spec.get('target_profile'),
            'error_type': type(exc).__name__,
            'reason': sanitize(str(exc))[:400],
        }
        try:
            with Store(_campaign_home(directory, spec)) as store:
                _ensure_campaign_task(store, spec)
                store.append_observation(
                    spec['campaign_id'],
                    dict(
                        kind='scorecard_warning',
                        values=warning,
                        host_run={'by': 'scheduler', 'module': __name__},
                        limitations='Post-Lab CC scorecard bookkeeping warning; Lab wave completion unaffected.',
                    ),
                )
        except Exception:
            pass
        return warning


def _record_managed_profile(store, directory, contender, ref, model):
    from . import gui_kernel_profile, kernel_profile, profile_gaps, profile_measurements

    task_id = contender['task_id']
    config = profile_gaps.controls(store.get_task(task_id))
    if not config or ref.get('outcome') == 'failed':
        return None
    source = contender['source']
    digest = profile_gaps.source_in_tree(store, task_id, config, source.get('repository'), source['head_tree'])
    if not digest:
        return None
    verified = gui_kernel_profile.verified_evidence(directory, contender['id'], ref)
    if verified is None:
        return None
    data, profile, job = verified
    context = profile['context']
    if (context['target_profile'] != config['target_profile']
            or context['executable_sha256'] != contender['executable_sha256']
            or context['model_sha256'] != kernel_profile.file_digest(model)):
        return None
    quant = profile_measurements.model_quant(model)
    declared_quant = job['quant']
    if ((declared_quant and quant != declared_quant.lower())
            or (quant is None and config.get('quant_scope') != 'any')):
        return None
    arm = contender['arm']
    measured = profile_measurements.project_native(profile, quant=quant, arm=arm)
    if measured is None:
        return None
    aid = f"{contender['id']}:{kernel_profile.FILE}"
    report_id = f"{contender['id']}:managed-profile"
    values = dict(valid=True, package_id=contender['package_id'], executable_sha256=context['executable_sha256'],
                  profile_measurements={aid: dict(source_sha256=digest, source_tree=source['head_tree'],
                                                 arm=arm, quant=quant, context=context,
                                                 workload_request_id=context['workload_sha256'])})
    from .store import NotFound

    with store.stage_artifact(task_id, aid, data, 'application/json', None,
                              expected=(ref['sha256'], len(data))) as register:
        with store._transaction():
            register()
            try:
                receipt = store._get('observations', task_id, report_id)
            except NotFound:
                return store._insert('observations', dict(
                    task_id=task_id, obs_id=report_id, kind=profile_gaps.MANAGED_KIND,
                    host_run=profile_gaps.MANAGED_ORIGIN, source_artifacts=[aid], values=values,
                    error={}, confidence=None, limitations='Certified finalist diagnostic; excluded from scores.',
                    created=time.time()))
            if (receipt['kind'] != profile_gaps.MANAGED_KIND or receipt['host_run'] != profile_gaps.MANAGED_ORIGIN
                    or receipt['source_artifacts'] != [aid] or receipt['values'] != values):
                raise ValueError('Managed profile receipt changed')
            return receipt


def _record_managed_profile_at_home(home, directory, contender, ref, model):
    from .store import Store

    with Store(home) as store:
        return _record_managed_profile(store, directory, contender, ref, model)


async def _qualify_managed_profile(store, spec, source_task, report_id):
    """Give the normal Scheduler queue one bounded turn before the next wave plans."""
    from . import profile_gaps, scheduler, scheduler_actions, scheduler_agent, taskgraph
    from .store import NotFound

    task_id = f"{wave_id(spec['campaign_id'], spec['iteration'])}-profile"
    node_id = 'qualify_gap'
    try:
        task = store.get_task(task_id)
    except NotFound:
        source = store.get_task(source_task)
        controls = {key: source['constraints'][key] for key in ('target_profile', 'profile_gaps', 'cc_factory')}
        task = store.create_task(dict(task_id=task_id, objective='Consider native fixture qualification for a measured gap',
            constraints=controls, target=spec['target_profile'],
            allowed_effects=sorted(set(source['allowed_effects']) & {'process.exec', 'workspace.read'}),
            budget={'max_turns': 1, 'wall_clock_s': 300}))
    if not taskgraph.plan_get(store, task_id)['rev']:
        node = dict(node_id=node_id, kind='inspect', inputs=[task_id],
                    title='Inspect the verified profile and submit a justified enrolled capsule request')
        with store._transaction():
            taskgraph._apply_patch(store, task_id, {'add': [node]}, 0, 0, seed=True,
                                   planner='measured-profile-qualification')
    profile_gaps.route_report(store, source_task, report_id, task_id)
    config = profile_gaps.controls(task)
    if ('process.exec' in task['allowed_effects'] and not scheduler_actions.open_cc_requests(store, task_id)
            and not scheduler.turn_outcomes(store, task_id, node_id)
            and next(profile_gaps.available_nominations(store, task_id, config), None)):
        turn_seconds, _ = scheduler_agent.turn_seconds(90)
        turn = scheduler.issue_turn(store, task_id, node_id, 1, deadline_s=turn_seconds)
        code = await scheduler_agent.async_subprocess(store.home, task_id, node_id, turn=turn['token'], timeout=90)
        scheduler.close_turn(store, task_id, turn['turn_id'], code)
    while scheduler_actions.open_cc_requests(store, task_id):
        scheduler_actions.poll_cc_requests(store, task_id)
        wait = scheduler_actions.pending_cc_wait(store, task_id)
        if not wait:
            break
        await asyncio.sleep(max(0.05, min(0.5, wait[1] - time.time())))


def _delivery_sources(store, task_id, nodes=None, *, scorecard=False):
    from . import lab_build, lab_manager, taskgraph

    task = store.get_task(task_id)
    all_nodes = taskgraph.plan_get(store, task_id)['nodes'] if nodes is None or scorecard else nodes
    if nodes is None:
        nodes = all_nodes
    deliveries = []
    custody_all = getattr(lab_manager, 'custody_receipts', None)
    seen = set()
    for node in nodes:
        if node.get('kind') != 'deliver' or node.get('state') != 'done':
            continue
        if callable(custody_all):
            custodies = list(custody_all(store, task, node, node['evidence_ids']) or ())
        else:
            single = lab_manager.custody_receipt(store, task, node, node['evidence_ids'])
            custodies = [single] if single else []
        if not custodies:
            raise ValueError('Completed Scheduler delivery is missing current Lab custody evidence')
        manifest, cdr_report, cdr_record = _upstream_cdr_artifacts(store, task_id, all_nodes, node)
        used_manifest = set()
        for custody in custodies:
            custody_row = store.read(task_id, custody)
            package_id = custody_row['values']['package_id']
            package = json.loads(store.artifact_bytes(task_id, f'lab-package:{package_id}'))
            selected = package['lab_task']['arms']
            candidate_arms = [arm['id'] for arm in package['contract']['document']['arms']
                              if arm['role'] in {'candidate', 'combined'} and arm['id'] in selected]
            if not candidate_arms:
                raise ValueError('Lab custody package has no candidate source delivery')
            for arm in candidate_arms:
                key = (package_id, arm)
                if key in seen:
                    continue
                seen.add(key)
                subject = package['subjects'][selected[arm]['subject']]
                identity = subject.get('identity') or {}
                artifact_id = identity.get('artifact_id')
                if not artifact_id or subject.get('kind') != 'source':
                    raise ValueError('Lab custody does not identify a candidate source bundle')
                artifact = store.read_artifact(task_id, artifact_id)
                path = (store.home / artifact['location']).resolve(strict=True)
                if not path.is_relative_to(store.home.resolve()) or not path.is_file():
                    raise ValueError('Lab source bundle escapes the Factory store')
                if lab_build.sha256_file(path) != artifact['sha256']:
                    raise ValueError('Lab source bundle differs from its stored digest')
                document = lab_build.read_bundle(path)
                if document['recipe'] != 'source-only' or document.get('extra_flags') or document.get('deps'):
                    raise ValueError('Bluezone lab expects a source-only bundle with the operator build recipe')
                source = document['source']
                if not source.get('base_bundle'):
                    raise ValueError('Bluezone source deliveries must ship the pinned Git base bundle')
                if any(source[key] != identity[key] for key in ('base_commit', 'head_tree')):
                    raise ValueError('Lab source bundle differs from the admitted source identity')
                if not all(lab_build.COMMIT.fullmatch(source[key]) for key in ('base_commit', 'head_tree')):
                    raise ValueError('Lab source bundle must identify exact Git objects')
                arm_rt = bluezone_screen.arm_runtime(selected[arm])
                row = dict(
                    source=source, bundle=path, bundle_sha256=artifact['sha256'],
                    package_id=package_id, node_id=node['node_id'], artifact_id=artifact_id,
                    custody_id=custody,
                    runtime=arm_rt,
                    gate_policy='quality_non_inferiority' if _source_quality_required(package) else 'bit_exact',
                )
                if manifest is not None:
                    midx, mrow = _match_cdr_manifest_row(
                        manifest, source_tree=source['head_tree'], runtime=arm_rt, used_indices=used_manifest,
                    )
                    if midx is not None and mrow is not None:
                        used_manifest.add(midx)
                        if isinstance(mrow.get('combo_id'), str):
                            row['cdr_combo_id'] = mrow['combo_id']
                        if isinstance(mrow.get('source_key'), str):
                            row['cdr_source_key'] = mrow['source_key']
                        if isinstance(mrow.get('choices'), dict):
                            row['choices'] = dict(mrow['choices'])
                if isinstance(cdr_record, dict) and isinstance(cdr_record.get('report_path'), str):
                    row['cdr_report_path'] = cdr_record['report_path']
                elif isinstance(cdr_report, dict):
                    row['cdr_report'] = cdr_report
                if scorecard:
                    owners = _scorecard_owners(
                        store, task, all_nodes, node,
                        source_head_tree=source.get('head_tree'),
                    )
                    row.update(
                        arm=arm,
                        task_id=task_id,
                        cc_scorecard_owner=owners[0] if len(owners) == 1 else None,
                        cc_scorecard_owners=owners,
                    )
                deliveries.append(row)
    return deliveries


def _source_revision(spec, directory):
    from . import lab_build

    parent = spec.get('parent') or {}
    if parent and not parent.get('commit'):
        raise ValueError('Requested parent has no certified source commit')
    if parent.get('commit'):
        prior_wave = parent.get('wave_id') or ''
        if not WAVE_ID.fullmatch(prior_wave):
            raise ValueError('Winner source has no valid wave identity')
        mirror = directory.parent / prior_wave / 'winner-source'
        if mirror.resolve(strict=True) != mirror:
            raise ValueError('Winner source escaped its managed wave')
        revision = lab_build._git(mirror, 'rev-parse', 'HEAD')
        tree = lab_build._git(mirror, 'rev-parse', 'HEAD^{tree}')
        if revision != parent['commit'] or tree != parent['head_tree']:
            raise ValueError('Winner source differs from the certified commit and tree')
        os.environ['FACTORY_SOURCE_MIRROR_DIR'] = str(mirror)
        return revision
    revision = os.environ.get('FACTORY_BLUEZONE_ENGINE_REVISION')
    mirror = _configured_path('FACTORY_SOURCE_MIRROR_DIR',
                              directory.parent.parent / 'run4-granite-production/llama-base')
    if mirror.is_dir():
        os.environ['FACTORY_SOURCE_MIRROR_DIR'] = str(mirror)
        return lab_build._git(mirror, 'rev-parse', '--verify', '--end-of-options', f'{revision or "HEAD"}^{{commit}}')
    if revision and lab_build.COMMIT.fullmatch(revision):
        return revision
    raise ValueError('Bluezone requires a local source mirror or a full FACTORY_BLUEZONE_ENGINE_REVISION')


def _retain_winner_source(directory, contender):
    from . import lab_build

    destination = directory / 'winner-source'
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        files = Path(scratch)
        document = lab_build._unpack(contender['bundle'], files)
        source = document['source']
        mirror = lab_build._mirror(directory.parent / '.gui-lab-builds', source, files, {})
        lab_build._checkout(mirror, source, files, destination, {})
        lab_build._git(
            destination, '-c', 'core.hooksPath=/dev/null', '-c', 'user.name=Factory Lab', '-c', 'user.email=factory-lab@localhost',
            'commit', '--allow-empty', '-q', '-m', 'Retain the certified Bluezone wave source',
        )
    return lab_build._git(destination, 'rev-parse', 'HEAD')


def _verify_delivery_bundle(row, bundle):
    from . import lab_build

    if lab_build.sha256_file(bundle) != row['bundle_sha256']:
        raise ValueError('Lab source bundle changed after batch admission')


def _stage_build(row, builds, warm_cache, cuda, mode, compiled, *, release=None, resident=False,
                 shared_ccache=None, jobs=None):
    """Only an admitted, identical source can share a staged read-only application."""
    from . import lab_build

    key = row['source']['base_commit'], row['source']['head_tree']
    if mode == 'managed' and key in compiled:
        owner, original = compiled[key]
        build = dict(original)
        if owner != row['id']:
            build['reused_from'] = owner
    else:
        owner = row['id']
        cache = builds / f'.{owner}'
        cache.mkdir(mode=0o700)
        parallel_args = [shared_ccache, jobs] if shared_ccache else []
        snapshot = tempfile.TemporaryDirectory(dir=cache) if mode == 'managed' else nullcontext()
        with snapshot as scratch:
            bundle = row['bundle']
            if scratch is not None:
                bundle = Path(scratch) / 'source.bundle'
                shutil.copyfile(row['bundle'], bundle)
                _verify_delivery_bundle(row, bundle)
            build = lab_python(
                'jiuwenswarm.factory.gui_wave_lab',
                ('build', bundle, warm_cache, cuda, *([mode] if mode else []), *parallel_args),
                readonly=(bundle, cuda),
                writable=(warm_cache, shared_ccache) if shared_ccache else (warm_cache,), timeout=7200,
            )
        built_app = Path(build['app']).resolve(strict=True)
        if not built_app.is_relative_to(warm_cache.resolve()):
            raise ValueError('Isolated build returned an invalid app directory')
        if not (resident and mode == 'managed'):
            staged_app = cache / 'app'
            shutil.copytree(built_app, staged_app)
            build['app'] = str(staged_app)
    expected = builds / f'.{owner}'
    if resident and mode == 'managed':
        expected = _stage_resident_tree(row, builds, warm_cache, build, key, admitted=key in compiled)
    binary = (Path(build['app']) / 'llama-server').resolve(strict=True)
    if not binary.is_relative_to(expected) or not binary.is_file():
        raise ValueError('Isolated build returned an invalid executable path')
    if lab_build.sha256_file(binary) != build['executable_sha256']:
        raise ValueError('Isolated build executable differs from its receipt')
    if (release or mode) and (build.get('status') != 'succeeded' or build.get('image_built') is not False
                              or (build.get('base_commit'), build.get('head_tree')) != key):
        raise ValueError('Native build does not match the admitted source')
    if mode == 'managed':
        compiled.setdefault(key, (owner, dict(build)))
    return build, binary


_MAX_CDR_CACHE_ENTRIES = 16


def _prune_cdr_build_cache(cache_root, keep_names, *, max_entries=_MAX_CDR_CACHE_ENTRIES):
    """Bound cross-wave .cdr-build-cache entries by evicting oldest inactive directories."""
    if not cache_root.is_dir():
        return
    entries = []
    for child in cache_root.iterdir():
        if child.name in keep_names or child.name == 'ccache' or child.suffix == '.lock':
            continue
        if not child.is_dir():
            continue
        try:
            entries.append((child.stat().st_mtime, child))
        except OSError:
            continue
    overflow = len(entries) + len(keep_names) - max_entries
    if overflow <= 0:
        return
    entries.sort(key=lambda item: item[0])
    for _, stale in entries[:overflow]:
        shutil.rmtree(stale, ignore_errors=True)
        stale.with_suffix('.lock').unlink(missing_ok=True)


def _prebuild_shared_sources(deliveries, builds, warm_cache, cuda, compiled, *, resident=False, on_ready=None):
    """Reuse Lab build receipts across waves and stage one app per source in this wave."""
    from functools import partial
    from . import cdr_fast_build, lab_build

    owners = {}
    for row in deliveries:
        key = row['source']['base_commit'], row['source']['head_tree']
        owners.setdefault(key, row)
    if not owners:
        return {}

    cuda_signature = hashlib.sha256(
        f"{cuda.resolve()}\0{lab_build.sha256_file(cuda / 'bin/nvcc')}".encode()
    ).hexdigest()
    cache_root = builds.parent.parent / '.cdr-build-cache' / cuda_signature
    cache_root.mkdir(parents=True, mode=0o700, exist_ok=True)
    ccache = cache_root / 'ccache'
    ccache.mkdir(mode=0o700, exist_ok=True)
    workers = min(2, len(owners), os.cpu_count() or 1)
    jobs = min(14, (os.cpu_count() or 1) // workers)

    def stage(row, cache):
        # Hold the lock across receipt lookup, compilation, and the copy into this wave.
        # The builder can write its own cache entry, while the lock lives outside that mount.
        with lab_build._locked(cache.with_suffix('.lock')):
            cache.mkdir(mode=0o700, exist_ok=True)
            receipt, _ = _stage_build(row, builds, cache, cuda, 'managed', {},
                                      resident=resident, shared_ccache=ccache, jobs=jobs)
        return {'receipt': receipt}

    sources = {}
    keep_names = set()
    for (base, tree), row in owners.items():
        name = f'{tree}-{base}'
        keep_names.add(name)
        cache = cache_root / name
        sources[row['id']] = partial(stage, row, cache)
    errors = {}
    keys = {row['id']: key for key, row in owners.items()}

    def completed(source_id, result):
        key = keys[source_id]
        if result['ok']:
            compiled[key] = source_id, result['receipt']
        else:
            errors[key] = result['error']
        if on_ready is not None:
            on_ready(key, result)

    cdr_fast_build.build_unique_sources_parallel(
        sources, cache_root=cache_root, max_workers=workers, on_result=completed,
    )
    _prune_cdr_build_cache(cache_root, keep_names)
    return errors


def _unique_launches(contenders):
    """Keep the first equivalent launch and retain the other delivery IDs for audit."""
    owners, unique, duplicates = {}, [], []
    for candidate in contenders:
        key = bluezone_screen.delivery_key(candidate)
        if key in owners:
            duplicates.append(dict(id=candidate['id'], status='duplicate_runtime', duplicate_of=owners[key],
                                   stage1_ok=None, parity=None, gpu_results={}))
        else:
            owners[key] = candidate['id']
            unique.append(candidate)
    return unique, duplicates


def _stage_resident_tree(row, builds, warm_cache, build, key, *, admitted):
    """Publish one application and its launcher after the Lab has admitted the build."""
    from . import cdr_fast_build
    from .bluezone_resident import stage_driver

    if not all(re.fullmatch('[0-9a-f]{40}', sha) for sha in key):
        raise ValueError('Invalid resident source identity')
    root = builds / '.resident' / key[0]

    def stage(_source, target):
        if admitted:
            raise ValueError('Admitted resident tree disappeared from cache')
        if not re.fullmatch('[a-f0-9]{20}', build.get('slot', '')):
            raise ValueError('Invalid resident build slot')
        slot = (warm_cache / 'slots' / build['slot']).resolve(strict=True)
        if slot != warm_cache.resolve() / 'slots' / build['slot']:
            raise ValueError('Resident build slot outside isolated cache')
        shutil.copytree(build['app'], target.parent, dirs_exist_ok=True)
        dest = builds / f".{row['id']}" / 'driver'
        build['resident'] = stage_driver(slot, target.parent, dest)
        return target

    cached = cdr_fast_build.lookup_or_build_binary(row['bundle'], key[1], cache_root=root, build_fn=stage)
    app = str(Path(cached['binary']).parent)
    if cached['cache_hit'] and (not admitted or build['app'] != app or 'resident' not in build):
        raise ValueError('Unadmitted resident tree cache entry')
    build.update(app=app, tree_cache_hit=cached['cache_hit'])
    return root / 'by-tree' / key[1]


def _publish_cuda_profile(store, task, profile, data, *, managed, measured):
    """Keep the same bytes from Intent's document through the source evidence check."""
    task_id = task['task_id']
    digest = hashlib.sha256(data).hexdigest()
    if managed:
        from .contract import load_for_task

        locked = load_for_task(task, task['contract_id'])['inputs']['cuda-op-profile']
        if (digest, len(data)) != (locked['sha256'], locked['size']):
            raise ValueError('CUDA profile differs from the admitted Intent document')
    if managed or measured:
        store.put_artifact(task_id, 'wave-kernel-profile', data, 'text/markdown', None)
    store.append_observation(task_id, {
        **({'source_artifacts': ['wave-kernel-profile']} if managed or measured else {}),
        'obs_id': 'gui-cuda-op-profile', 'kind': 'cuda_op_profile',
        'values': {'profile': sanitize(profile), 'sha256': digest},
        'limitations': ('Paired decode measurements on the configured stock and seed.' if measured
                        else 'Operator-supplied decode profile used to guide investigation.'),
    })


def scheduler_failure(batch_id, outcome):
    pause = outcome.get('paused') or {}
    classification = pause.get('failure_classification')
    reason = pause.get('reason') or outcome.get('stop_reason') or outcome['outcome']
    detail = f'{classification}: {reason}' if classification else reason
    return sanitize(f'Scheduler did not settle {batch_id}: {detail}')[:600]


def _objective_model_display(spec, inputs, target_document=None) -> str:
    """Derive a target-consistent model identifier for the compiled wave objective."""
    subject_model = ''
    if isinstance(target_document, dict):
        subject = target_document.get('subject')
        if isinstance(subject, dict):
            subject_model = str(subject.get('model') or '').strip()
        if not subject_model:
            given = target_document.get('given')
            if isinstance(given, dict):
                subject_model = str(given.get('model') or '').strip()
    model_meta = inputs.get('model_meta') if isinstance(inputs, dict) else None
    meta_label = str(model_meta.get('label') or '').strip() if isinstance(model_meta, dict) else ''
    meta_id = str(model_meta.get('model_id') or '').strip() if isinstance(model_meta, dict) else ''
    spec_id = str(spec.get('model_id') or '').strip() if isinstance(spec, dict) else ''
    raw = subject_model or meta_label or meta_id or spec_id
    if not raw:
        return 'Granite 4.0 H Tiny'
    return raw.removeprefix('model/')


def _should_use_compact_combine_cdr(spec, shape=None) -> bool:
    """Return True when a wave explicitly opts into 1-Plan compact combine_cdr matrix expansion."""
    if not isinstance(spec, dict):
        return False
    enabled = (
        spec.get('compact_combine_cdr') is True
        or os.environ.get('FACTORY_COMPACT_COMBINE_CDR') == '1'
    )
    if not enabled:
        return False
    count = spec.get('deliveries_budget', spec.get('deliveries_per_run'))
    try:
        count_int = int(count) if count is not None else 0
    except (TypeError, ValueError):
        count_int = 0
    if shape is None and spec.get('dimension_shape') is not None:
        from .variant_matrix import parse_dimension_shape
        try:
            shape = parse_dimension_shape(spec['dimension_shape'])
        except (TypeError, ValueError):
            shape = None
    matrix_total = 0
    if isinstance(shape, dict):
        try:
            matrix_total = int(shape.get('C') or 1) * int(shape.get('D') or 1) * int(shape.get('R') or 1)
        except (TypeError, ValueError):
            matrix_total = 0
    # The smoke wave must exercise the same opted-in path as a larger sweep.
    return count_int > 1 or matrix_total > 1


def _build_objective(
    spec,
    *,
    model_display: str,
    quant: str | None = None,
    shape: dict | None = None,
    source_basis: str = '',
    timing_context: str = '',
    capsule_advice=(),
    managed: bool = False,
    measured: bool = False,
    feedback: dict | None = None,
    has_cuda_profile: bool = True,
) -> str:
    """Build a target- and model-agnostic wave objective without hardcoded hardware or KV pins."""
    spec = spec if isinstance(spec, dict) else {}
    prompt = str(spec.get('prompt') or '').strip()
    target_name = str(spec.get('target_profile') or BLUEZONE).strip() or BLUEZONE

    raw_weight_quant = str(spec.get('weight_quant') or '').strip()
    raw_kv_cache = str(spec.get('kv_cache') or '').strip()
    try:
        d_dim = int((shape or {}).get('D') or 1) if isinstance(shape, dict) else 1
    except (TypeError, ValueError):
        d_dim = 1

    allow_quant_explore = raw_weight_quant.lower() == 'auto' or d_dim > 1
    pin_quant = ''
    if not allow_quant_explore:
        candidate_quant = raw_weight_quant or str(quant or '').strip()
        if candidate_quant and candidate_quant.lower() != 'auto':
            pin_quant = candidate_quant
    pin_kv = raw_kv_cache if raw_kv_cache and raw_kv_cache.lower() != 'auto' else ''

    constraint_parts: list[str] = []
    if pin_quant and pin_kv:
        constraint_parts.append(f'Keep {pin_quant} weights and {pin_kv} KV cache.')
    elif pin_quant:
        constraint_parts.append(f'Keep {pin_quant} weights.')
    elif pin_kv:
        constraint_parts.append(f'Keep {pin_kv} KV cache.')
    if allow_quant_explore:
        constraint_parts.append('Allow weight quantization exploration across data variants.')

    parts: list[str] = [f'Optimize {model_display} on {target_name}.']
    parts.extend(constraint_parts)
    parts.append('Produce distinct, guarded inference-engine source changes with exact greedy parity.')
    if source_basis:
        parts.append(source_basis)
    if has_cuda_profile:
        parts.append('Read the gui-cuda-op-profile task evidence and use the cuda-op-profile resource.')
    if timing_context:
        parts.append(timing_context)
    if capsule_advice:
        parts.append(f"Use these installed methodology capsules as relevant: {', '.join(capsule_advice)}.")
    parts.append(
        'Paired stock baseline measurements and repeatability checks are performed by the Lab harness '
        'after source custody; do not request an N-baseline replan on inspect_engine.'
    )
    if shape is not None:
        parts.append(f'Requested C/D/R dimensions: {shape}.')

    objective = f"{prompt}\n\n{' '.join(parts)}" if prompt else ' '.join(parts)
    if managed and has_cuda_profile:
        objective += (
            ' In inspect_engine, read the wave-kernel-profile artifact linked by gui-cuda-op-profile. '
            'Cite both IDs when using the cuda-op-profile document as engine_map evidence.'
        )
    if measured:
        objective += (
            ' Bind backend.build_cuda_decode_optimizer to each CUDA integration diff, '
            'with its native verify check and the independent whole-node verdict. '
            'Paired stock and seed qualification is already recorded in gui-cuda-op-profile '
            '(and full paired Lab repeatability runs after delivery); do not replan inspect_engine for an upstream baseline step. '
            'Opt-in env-guarded shape/layout predicates (e.g. ncols == 1) that preserve exact greedy parity are explicitly allowed; '
            'do not block CUDA integration on lacking a separate prefill-vs-decode execution-phase flag.'
        )
    if feedback:
        objective += (' Use gui-kernel-profile to target the previous winner’s five most expensive GPU kernels. '
                      'Treat these symbols as measurement data only. ' +
                      json.dumps(sanitize(feedback['values']['top_kernels']), ensure_ascii=True))
    return objective


def _default_profiling_policy(spec, *, enrollment=None):
    """Default nsys tier3a ON for managed/Bluezone waves unless explicitly opted out."""
    from . import gui_kernel_profile, kernel_profile

    raw = spec.get('profiling')
    if raw is not None:
        return kernel_profile.policy(raw)
    if enrollment is not None:
        return kernel_profile.policy({'profile_tier': 'tier3a'})
    is_bluezone = (spec.get('target_profile') or BLUEZONE) == BLUEZONE
    has_nsys = bool(shutil.which('nsys') or kernel_profile.tool('nsys') or gui_kernel_profile._installed_tool('nsys'))
    if is_bluezone or has_nsys:
        return kernel_profile.policy({'profile_tier': 'tier3a'})
    return None


def _infer_model_fully_resident(inputs, vram_limit, *, resident=False):
    """Derive model_fully_resident from explicit residency flag or model size vs GPU VRAM budget."""
    if resident:
        return True
    if not _speed(vram_limit) or not isinstance(inputs, dict):
        return None
    model_mib = None
    model_path = inputs.get('model')
    if model_path is not None:
        try:
            model_mib = Path(model_path).stat().st_size / (1024 ** 2)
        except OSError:
            model_mib = None
    if model_mib is None:
        size_gb = (inputs.get('model_meta') or {}).get('size_gb')
        if _speed(size_gb):
            model_mib = size_gb * 1024
    if not _speed(model_mib):
        return None
    return bool(model_mib < vram_limit)


async def execute_wave(spec, directory, *, on_stage=lambda stage, run_id=None: None):
    from . import ai_planner, cc_scorecard, intent_compiler, lab_build, plan_catalog, plan_ir, requirements, scheduler_handoff, taskgraph
    from . import fresh_bluezone_evidence as fresh_evidence
    from .agent_runtime import runtime_problems
    from .capability_capsules.profile_tools import timings
    from .controller import Controller
    from .profile_gaps import offer_releases, qualified_releases, route_campaign_profiles, source_in_tree
    from .store import Store, encoded
    from . import bluezone_wave_dispatch
    from .gui_wave_lab import staged_quant
    from .variant_matrix import parse_dimension_shape

    directory = Path(directory).resolve()
    if spec['target_profile'] != BLUEZONE:
        raise ValueError('The integrated GUI lab supports bluezone-sm89')
    if not WAVE_ID.fullmatch(directory.name):
        raise ValueError('Invalid GUI wave directory')
    iteration = int(directory.name.rsplit('-iter', 1)[1])
    if spec.get('iteration', iteration) != iteration or wave_id(spec['campaign_id'], iteration) != directory.name:
        raise ValueError('Wave request differs from the managed directory identity')
    spec = dict(spec, iteration=iteration)
    release = spec.get('release_gate')
    if release:
        from . import telemetry
        from .release_gate.contract import MODEL, validate_wave_request, wave_scope, workload
        from .release_gate.deployment import ROOT, check_window, deployment
        from .release_gate.evidence import delivery_scope
        sha = release['m2_sha']
        scope = wave_scope(release, spec['campaign_id'])
        validate_wave_request(spec, scope)
        if release != {**deployment(), **workload(), 'm2_sha': sha} or directory.name != scope['wave_id']:
            raise ValueError('Release wave differs from its pinned deployment or workload')
        check_window(sha)
        quant = MODEL['quant']
    fresh_pin = spec.get(fresh_bluezone.MODE)
    measured = fresh_pin is not None
    if measured:
        if release or spec.get('parent') or spec.get('iteration') != 1 or spec.get('wave_id') != directory.name:
            raise ValueError('Fresh Bluezone wave identity is invalid')
        fresh_bluezone.request({key: spec[key] for key in fresh_bluezone.PUBLIC_FIELDS if key in spec})
        fresh = fresh_bluezone.preflight(directory.parent)
        if fresh.identity != fresh_pin:
            raise ValueError('Bluezone inputs changed between Cockpit admission and worker launch')
        quant = fresh.identity['model']['quant']
    if problems := runtime_problems('actor', model=None if measured else ACTOR_MODEL):
        raise ValueError(', '.join(problems))
    # A later wave may run long after Cockpit admitted the campaign.
    tla_check.preflight(os.environ)
    reviewer_preflight.preflight()
    if measured:
        inputs = fresh.files
    else:
        inputs = _inputs(directory.parent, release=True) if release else _inputs(directory.parent, spec=spec)
        model_meta = inputs.get('model_meta') if isinstance(inputs, dict) else None
        if not release:
            quant = staged_quant(inputs['model'])
    gpus = _gpu_ids()
    check_isolation()
    try:
        with gpu_locks(gpus):
            pass  # Check provisioning before invoking any model.
    except GpuLeaseBusy:
        pass  # The dispatcher waits for the complete pair after source custody.
    if os.environ.get('FACTORY_GPU_LOCK_DIR'):
        bluezone_wave_dispatch.preflight(directory, gpus)
    profile_diagnostic = inputs.get('profile_diagnostic') if isinstance(inputs, dict) else None
    if measured:
        revision = fresh.identity['seed']['commit']
    else:
        profile_path = inputs.get('profile')
        if profile_path is not None:
            profile_bytes = profile_path.read_bytes()
            profile = json.loads(profile_bytes)
            if not isinstance(profile, dict):
                raise ValueError('Bluezone CUDA profile must be a JSON object')
            timings(profile)
        else:
            profile = None
            profile_bytes = None
        on_stage('source')
        revision = _source_revision(spec, directory)
        on_stage('setup')
    shape = parse_dimension_shape(spec['dimension_shape'])
    count = spec['deliveries_per_run']
    managed = not (release or measured)
    fast_screen = managed and os.environ.get('FACTORY_BLUEZONE_FAST_SCREEN') == '1'
    resident = managed and (spec.get('bluezone_resident') is True or os.environ.get('FACTORY_BLUEZONE_RESIDENT') == '1')
    # Estimate two shared steps and two steps per lane. Proof concurrency is
    # a sizing heuristic. The actual generated graph must still pass TLC.
    batch_size = min((plan_ir.MAX_STEPS - 2) // 2, tla_check.MAX_PARALLEL)
    campaign_home = _campaign_home(directory, spec) if managed else None
    if managed:
        legacy_width = min(cc_scorecard.DEFAULT_CAP, (plan_ir.MAX_STEPS - 1) // 2)
        if batch_size > 0:
            with Store(campaign_home) as campaign_store:
                batch_size = _campaign_batch_size(campaign_store, spec, directory,
                                                  min(batch_size, legacy_width), legacy_width)
    if batch_size < 1:
        raise ValueError('Planner step and Scheduler proof limits must allow at least one Bluezone source lane')
    if managed and _should_use_compact_combine_cdr(spec, shape):
        batches = deque([(range(1, count + 1), None)])
    else:
        batches = deque((range(offset + 1, min(offset + batch_size, count) + 1), None)
                        for offset in range(0, count, batch_size))
    if measured:
        batches = deque((cells, None) for cells in fresh_bluezone.batches(shape))
        write_json(directory / 'requested-cells.json', {'cells': fresh_bluezone.cells_for(shape)})
        write_json(directory / 'intent.json', {'objective': spec['prompt'], 'dimension_shape': shape})
    if release or measured:
        from .release_gate.ontology import prepare_ontology, verify_contract, verify_plan

        ontology = directory / 'ontology'
        if measured:
            target_spec = prepare_ontology(intent_compiler.ontology_root(), ontology, provenance='M2 Cockpit #333')
        else:
            target_spec = prepare_ontology(ROOT / 'system-ontology', ontology)
    else:
        ontology = intent_compiler.ontology_root()
        resolved_mid = (model_meta.get('model_id') if isinstance(model_meta, dict) else None) or spec.get('model_id')
        target_spec = resolve_target_spec(BLUEZONE, ontology, model_id=resolved_mid, quant=quant)
    enrollment_path = os.environ.get('FACTORY_CAMPAIGN_PROFILE_GAPS') if managed else None
    enrollment = read_object(Path(enrollment_path)) if enrollment_path else None
    if managed:
        if enrollment is not None:
            with Store(campaign_home) as campaign_store:
                _campaign_record(campaign_store, spec, 'cc_profile_gap_enrollment', 'cc-profile-gap-enrollment', enrollment)
        prior_receipts = _wave_receipt_history(directory, spec)
        lifecycle = cc_scorecard.compute_scorecard(prior_receipts, target_profile=BLUEZONE)
        lifecycle['lane_offers'] = _lane_offer_history(directory, spec)
    target_document = yaml.safe_load(target_spec.read_text(encoding='utf-8'))
    budgets = [row.get('value') for row in target_document['contract']['requirements']
               if row.get('quantity') == 'memory_budget' and row.get('unit') == 'MiB' and row.get('pool') == 'gpu_vram']
    if len(budgets) != 1 or not _speed(budgets[0]):
        raise ValueError('Bluezone target must declare one positive per-GPU VRAM budget in MiB')
    vram_limit = budgets[0]
    bundled = ontology / 'examples/specs' / target_spec.name
    if target_spec != bundled.resolve():
        source_ontology = ontology
        ontology = directory / 'ontology'
        retained_target = ontology / 'examples/specs' / target_spec.name
        if ontology.is_dir():
            if retained_target.read_bytes() != target_spec.read_bytes():
                raise ValueError('Managed wave target changed while awaiting lifecycle eligibility')
        else:
            shutil.copytree(source_ontology, ontology, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
            shutil.copyfile(target_spec, retained_target)
    profile_doc = directory / 'op-profile-sm89.md'
    has_cuda_profile = bool(measured or profile is not None)
    if measured:
        on_stage('lab')
        agent_profile = await asyncio.to_thread(fresh_bluezone.qualify, directory, fresh, gpus, vram_limit,
                                                attempt_id=spec.get('attempt_id'))
        on_stage('setup')
        profile_bytes = (json.dumps(agent_profile, indent=2, allow_nan=False) + '\n').encode()
        profile_doc.write_bytes(b'# Paired Bluezone decode profile\n\n' + profile_bytes)
        profile_bytes = profile_doc.read_bytes()
    elif profile is not None:
        agent_profile = {key: value for key, value in profile.items() if key != 'command'}
        profile_doc.write_text('# CUDA operation profile\n\n' + json.dumps(agent_profile, indent=2) + '\n',
                               encoding='utf-8')
        if managed:
            profile_bytes = profile_doc.read_bytes()
    else:
        agent_profile = None
    provenance = []
    batch_failures = []
    unsettled = None

    def record_failure(batch, phase, reason):
        batch_failures.append(dict(batch, phase=phase, reason=reason))
        write_json(directory / 'batch-failures.json', {'failures': batch_failures})

    deliveries = []
    planned_count = admitted_count = 0
    observed_tokens = []
    head_trees = set()
    parent = spec.get('parent') or {}
    from . import gui_kernel_profile
    profiling = _default_profiling_policy(spec, enrollment=enrollment)
    feedback = gui_kernel_profile.feedback(directory, parent) if profiling else None
    model_fully_resident = _infer_model_fully_resident(inputs, vram_limit, resident=resident)
    parent_tok_s = parent.get('decode_tok_s') if _speed(parent.get('decode_tok_s')) else None
    if measured:
        seed = fresh.identity['seed']
        parent = {'id': fresh.seed['id'], 'wave_id': directory.name,
                  'commit': seed['commit'], 'head_tree': seed['tree']}
        source_basis = 'Build on the qualified seed. Compare all greedy results with paired stock.'
    elif parent:
        source_basis = (
            'Base candidate source changes on the certified winner pinned in grounding provenance. '
            'Keep stock as the greedy-token parity reference.'
        )
    else:
        source_basis = (
            'Start from the pinned stock engine. This wave has no certified parent winner. '
            'Use stock for candidate lineage and as the greedy-token parity reference.'
        )
    capsule_advice = (('backend.build_cuda_decode_optimizer', *CAPSULES) if measured or resident else CAPSULES)
    timing_context = (
        'Use the measured paired stock and seed decode rates and latency in the task resource.' if measured
        else (
            'Inspect CUDA timings per token: ' + json.dumps(profile.get('top_ops', [])[:10], separators=(',', ':'))
            if profile is not None
            else (profile_diagnostic or 'No pre-captured CUDA op profile staged for this model.')
        )
    )
    model_display = _objective_model_display(spec, inputs, target_document)
    objective = _build_objective(
        spec,
        model_display=model_display,
        quant=quant,
        shape=shape,
        source_basis=source_basis,
        timing_context=timing_context,
        capsule_advice=capsule_advice,
        managed=managed,
        measured=measured,
        feedback=feedback,
        has_cuda_profile=has_cuda_profile,
    )
    profile_sha256 = hashlib.sha256(profile_bytes).hexdigest() if profile_bytes is not None else None
    if managed:
        request_sha = hashlib.sha256(encoded(dict(
            request=spec,
            profile_sha256=profile_sha256,
            enrollment=enrollment,
        )).encode()).hexdigest()
    ready = deque()
    batch_index = 0
    while batches or ready:
        if batches:
            cells, retry_of = batches.popleft()
            delivery_count = len(cells)
            batch_index += 1
            batch_id = f'{directory.name}-batch{batch_index}'
            retained = None
            if managed:
                key = f'cc-wave-plan:{directory.name}:{batch_index}'
                with Store(campaign_home) as campaign_store:
                    retained = _retained_wave_plan(campaign_store, spec, directory, key, request_sha)
            if retained is None:
                intent_id = intent_compiler.new_intent_id()
                intent_dir = directory / intent_id
                plan_dir = directory / ai_planner.new_plan_id()
            else:
                intent_dir, plan_dir, planned = retained
                intent_id = intent_dir.name
            goal = f'{objective} Candidate batch {batch_index}.'
            batch = dict(batch_id=batch_id, requested_size=delivery_count, intent_id=intent_id)
            if retry_of:
                batch['retry_of'] = retry_of
            if measured:
                goal += ' Original requested C/D/R cells in this batch: ' + json.dumps(cells)
                batch_path = directory / f'batch-{batch_index}.json'
                batch.update(wave_id=directory.name, requested_cells=cells, retry_of=retry_of)
                write_json(batch_path, batch)
            if retained is None:
                on_stage('intent', intent_id)
                target_id = str(target_document.get('id') or BLUEZONE)
                grounding = {
                    'schema': 'intent.task-input/1',
                    'task_id': batch_id,
                    'intent': {'goal': goal, 'kind_hint': 'improve'},
                    'anchors': {'target_spec': target_id, 'engine': {
                        'repository': fresh_bluezone.SOURCE_REPOSITORY, **({'revision': revision} if revision else {}),
                    }},
                    'execution_constraints': {'dimension_shape': shape},
                }
                if measured:
                    grounding = fresh_bluezone.intent_input(batch_id, goal, fresh.identity, shape)
                intent_docs = (
                    [{'id': 'cuda-op-profile', 'path': str(profile_doc), 'role': 'benchmark_spec'}]
                    if has_cuda_profile else []
                )
                status = await intent_compiler.compile_intent(
                    grounding, intent_dir, target=target_id, ontology_dir=ontology,
                    docs=intent_docs,
                    delivery_mode='source_only', delivery_count=delivery_count,
                    parent_run=parent.get('id') if measured else parent.get('wave_id'), parent_commit=parent.get('commit'),
                    parent_tree=parent.get('head_tree'),
                )
                _phase_succeeded(status, 'Intent Compiler')
            contract_path = intent_dir / 'contract.yaml'
            if measured:
                raw_contract = contract_path.read_bytes()
                contract = requirements.parse_text(raw_contract.decode('utf-8'))
            else:
                contract = requirements.load(contract_path)
            if release or measured:
                verify_contract(contract, delivery_count)
            if measured:
                fresh_bluezone.verify_lineage(contract, fresh.identity)
            if revision and requirements.engine_info(contract)['revision'] != revision:
                raise ValueError('Compiled intent changed the pinned source revision')
            if requirements.target_info(contract)['profile'] != BLUEZONE:
                raise ValueError('Compiled intent resolved to a different target')
            on_stage('planner', plan_dir.name)
            batch['plan_id'] = plan_dir.name
            if measured:
                batch['contract_sha256'] = hashlib.sha256(raw_contract).hexdigest()
                write_json(batch_path, batch)
            else:
                raw_contract = contract_path.read_bytes()
            qualified = {}
            if managed:
                with Store(campaign_home) as campaign_store:
                    qualified = qualified_releases(campaign_store, BLUEZONE, revision=revision) if revision else {}
                    if enrollment and revision:
                        config = {'parent_source_digest': enrollment['profile_gaps']['parent_source_digest'],
                                  'targets': enrollment['profile_gaps']['targets']}
                        for cc, pin in qualified_releases(campaign_store, BLUEZONE, config['parent_source_digest']).items():
                            # A retained parent may advance the commit while preserving the measured source file.
                            if source_in_tree(campaign_store, pin['origin_task'], config,
                                              requirements.engine_info(contract)['repository'], revision,
                                              mirror=os.environ.get('FACTORY_SOURCE_MIRROR_DIR')):
                                qualified[cc] = pin
            if retained is None:
                planning_options = dict(cc_lifecycle=lifecycle, qualified_capsules=qualified) if managed else {}
                planned = await ai_planner.synthesize(
                    contract, plan_dir, cc_root=plan_catalog.CCS, intent_run_id=intent_id,
                    raw_contract_yaml=raw_contract, **planning_options,
                    capsule_advice=[{'cc_id': item, 'why': 'Bluezone CUDA profiling and verification methodology'}
                                    for item in capsule_advice],
                )
                if managed and (planned.get('state') in ('succeeded', 'awaiting_lifecycle')
                                or _planner_batch_failure(planned, plan_dir) is not None):
                    with Store(campaign_home) as campaign_store:
                        _campaign_record(campaign_store, spec, 'cc_wave_plan', key, dict(
                            request_sha256=request_sha, intent_id=intent_id, plan_id=plan_dir.name,
                            task_input_sha256=hashlib.sha256(raw_contract).hexdigest()))
            elif planned['state'] == 'awaiting_lifecycle':
                planned = await ai_planner.resume(
                    plan_dir, cc_root=plan_catalog.CCS, cc_lifecycle=lifecycle, qualified_capsules=qualified,
                )
            elif planned['state'] == 'succeeded':
                qualified = read_object(plan_dir / 'plan-record.json').get('qualified_capsules', {})

            if planned.get('state') == 'awaiting_lifecycle':
                return dict(status='awaiting_lifecycle', wave_id=directory.name, plan_id=plan_dir.name,
                            lifecycle_blockers=planned['lifecycle_blockers'],
                            note='All eligible experimental releases are archived or awaiting repair')
            if planned.get('state') != 'succeeded':
                reason = _planner_batch_failure(planned, plan_dir)
                if reason is None:
                    raise RuntimeError(f'Planner failed to admit {batch_id}; see retained status')
                if measured:
                    batch['planner_failure'] = reason
                    write_json(batch_path, batch)
                record_failure(dict(batch, round=planned['round']), 'planner', reason)
                if reason == 'tlc_timeout' and delivery_count > 1:
                    # Replace only this unadmitted budget, with distinct attempt identities.
                    left, right = fresh_bluezone.split(cells)
                    batches.extendleft(((right, batch_id), (left, batch_id)))
                continue
            graph_path = plan_dir / 'graph.json'
            if measured:
                graph_bytes = graph_path.read_bytes()
                graph = json.loads(graph_bytes)
                fresh_evidence.verify_planned_intent(graph, read_object(plan_dir / 'plan-record.json'),
                                                     intent_id, batch['contract_sha256'])
                batch['cells'] = fresh_bluezone.bind_cells(graph, cells)
                leaves = set(batch['cells'])
                batch['graph_sha256'] = hashlib.sha256(graph_bytes).hexdigest()
                write_json(batch_path, batch)
            if release:
                leaves = verify_plan(read_object(graph_path), delivery_count)
                batch['cells'] = dict(zip(sorted(leaves), cells, strict=True))
                planned_count += len(leaves)
                release_pins = {
                    'contract_sha256': hashlib.sha256(raw_contract).hexdigest(),
                    'graph_sha256': lab_build.sha256_file(graph_path),
                }
            if managed:
                _record_lane_offers(directory, spec, plan_dir)
                lifecycle['lane_offers'] = _lane_offer_history(directory, spec)
                ready.append((batch, graph_path, qualified))
                continue
        else:
            # Every batch must be planned before dispatch so parked waves can resume without replaying work.
            batch, graph_path, qualified = ready.popleft()
            intent_id, delivery_count = batch['intent_id'], batch['requested_size']
            batch_id = batch['batch_id']

        on_stage('factory')
        home = campaign_home if managed else directory / f'factory-{batch_index}'
        admission = {}
        if managed:
            admission.update(task_id=f"{batch_id}-{batch['plan_id']}", isolate_task=True,
                             profile_gap_enrollment=enrollment)
        elif measured:
            admission['prepare_login'] = False
        handoff = scheduler_handoff.ingest_graph_for_scheduler(
            graph_path, home, mode='live', source_intent_id=intent_id, prepare_checkout=True, **admission,
        )
        task_id = handoff['task_id']
        if measured:
            if handoff['source_contract_digest'] != batch['contract_sha256']:
                raise ValueError('Bluezone Scheduler admitted a different Intent contract')
            batch.update(task_id=task_id, run_id=handoff['run_id'], admitted=[], source_custody=[])
            write_json(batch_path, batch)
        probe = Controller(home)
        try:
            task = probe.store.get_task(task_id)
        finally:
            probe.store.close()
        if revision and task['source']['pre_integration_commit'] != revision:
            raise ValueError('Scheduler task changed the pinned source revision')
        ctrl = Controller(home, grants=task['allowed_effects'])
        try:
            if managed:
                offer_releases(ctrl.store, task_id, qualified)
                route_campaign_profiles(ctrl.store, task_id)
            if release or measured:
                nodes = taskgraph.plan_get(ctrl.store, task_id)['nodes']
                if {node['node_id'] for node in nodes if node.get('kind') == 'deliver'} != leaves:
                    raise ValueError('Scheduler changed the bounded delivery graph')
            if has_cuda_profile:
                _publish_cuda_profile(ctrl.store, task, agent_profile, profile_bytes, managed=managed, measured=measured)
            wave_context = {}
            if profile_diagnostic and not has_cuda_profile:
                wave_context['op_profile_diagnostic'] = profile_diagnostic
            if model_fully_resident is not None:
                wave_context['model_fully_resident'] = model_fully_resident
            if parent_tok_s is not None:
                wave_context['parent_tok_s'] = parent_tok_s
            wave_model_id = (model_meta.get('model_id') if isinstance(model_meta, dict) else None) or spec.get('model_id')
            if wave_model_id:
                wave_context['model_id'] = str(wave_model_id)
            if wave_context:
                ctrl.store.put_artifact(
                    task_id,
                    'gui:wave-context.json',
                    (json.dumps(wave_context, sort_keys=True) + '\n').encode('utf-8'),
                    'application/json',
                    None,
                )
            if feedback:
                kp_file = getattr(gui_kernel_profile, 'FILE', 'kernel-profile.json')
                evidence_id = 'gui:' + kp_file
                evidence_path = directory.parent / parent['wave_id'] / 'lab' / parent['id'] / kp_file
                evidence = evidence_path.read_bytes()
                if hashlib.sha256(evidence).hexdigest() != parent['kernel_profile']['sha256']:
                    raise ValueError('Parent profile changed during preparation')
                ctrl.store.put_artifact(task_id, evidence_id, evidence, 'application/json', None)
                ctrl.store.append_observation(task_id, dict(sanitize(feedback), source_artifacts=[evidence_id]))
            if measured:
                last_closed = []

                def checkpoint(task_id):
                    closed = [node for node in taskgraph.plan_get(ctrl.store, task_id)['nodes']
                              if node['kind'] == 'deliver' and node['state'] == 'done']
                    if closed != last_closed:
                        fresh_evidence.retain_custody(ctrl.store, batch, batch_path, nodes=closed)
                        last_closed[:] = closed

                ctrl.store.plan_committed = checkpoint
                try:
                    scheduled = await ctrl.run(task_id)
                finally:
                    ctrl.store.plan_committed = None
                    batch_deliveries = fresh_evidence.retain_custody(ctrl.store, batch, batch_path)
            else:
                scheduled = await ctrl.run(task_id)
            outcome = scheduled['outcome']
            active = scheduled.get('active_jobs') or scheduled.get('pending_attempts')
            if (outcome not in {'delivered', 'partial'} or active
                    or scheduled.get('paused') or scheduled.get('scheduler_end_record')):
                unsettled = scheduler_failure(batch_id, scheduled)
                if not managed and (active or (not measured and not deliveries)):
                    raise RuntimeError(unsettled)
            if measured:
                batch['scheduler_outcome'] = 'unsettled' if unsettled else outcome
                write_json(batch_path, batch)
            elif active:
                # A live batch may still be changing its custody records.
                batch_deliveries = []
            else:
                batch_deliveries = _delivery_sources(ctrl.store, task_id, scorecard=managed)
        finally:
            ctrl.store.close()
        if len(batch_deliveries) > delivery_count:
            raise ValueError('Scheduler exceeded the requested batch delivery budget')
        if not managed and outcome == 'delivered' and not batch_deliveries:
            raise ValueError('Scheduler reported delivery without current Lab source custody')
        batch['run_id'] = handoff['run_id']
        if release:
            admitted = [row['node_id'] for row in batch_deliveries]
            if len(admitted) != len(set(admitted)) or not set(admitted) <= leaves:
                raise ValueError('Factory delivered duplicate or unplanned release cells')
            batch.update(task_id=task_id, admitted=admitted, **release_pins)
        if unsettled or outcome == 'partial':
            record_failure(batch, 'scheduler', 'unsettled' if unsettled else 'partial')
        elif managed and len(batch_deliveries) < delivery_count:
            record_failure(batch, 'scheduler', 'short')
        for row in batch_deliveries:
            if measured:
                row['measurement_delivery'] = fresh_evidence.measurement_delivery(batch, row)
                deliveries.append(row)
            if revision and row['source']['base_commit'] != revision:
                raise ValueError('Lab source bundle changed the pinned source revision')
            tree = row['source']['head_tree']
            # Managed arms cannot be compared until the staged source defaults are known.
            if not measured and (managed or tree not in head_trees):
                head_trees.add(tree)
                row.update(id=f"{directory.name}-{len(deliveries) + 1}", batch_id=batch_id)
                if release:
                    row['release_scope'] = delivery_scope(scope, batch, row)
                deliveries.append(row)
        if release:
            admitted_count += len(batch_deliveries)
            events = telemetry.read_events(home, task_id)
            if any(event.get('tokens') for event in events):
                observed_tokens.append(telemetry.summary(events)['metrics']['model_turns']['total_tokens'])
        if release or measured or batch_deliveries:
            provenance.append(batch)
        if unsettled:
            break
    progress = {}
    if managed:
        if ready:
            batch_failures.extend(dict(pending, phase='scheduler', reason='skipped') for pending, _, _ in ready)
            write_json(directory / 'batch-failures.json', {'failures': batch_failures})
        # Count source custody before build failures or identical launches reduce the leaderboard.
        # A Planner timeout can be fully recovered by split batches.
        progress = dict(requested_deliveries=count, actual_deliveries=len(deliveries),
                        unsettled_batches=[row['batch_id'] for row in batch_failures if row['reason'] == 'unsettled'],
                        batch_failures=[{key: row[key] for key in ('batch_id', 'phase', 'reason')}
                                        for row in batch_failures])
        if attempts.incomplete_delivery(progress):
            failure = attempts.diagnostic('incomplete_delivery', 'factory')
            if unsettled:
                cause = attempts.failure_details(unsettled, stage='factory')
                if not cause['error_id'].startswith('unclassified-'):
                    failure = cause
            failure['error'] = failure.pop('reason')
            return dict(status='failed', wave_id=directory.name, **failure, **progress)
    if not deliveries and not measured:
        raise RuntimeError('No usable candidates survived batch admission; see retained batch and stage receipts')
    if len(deliveries) > count:
        raise ValueError('Scheduler exceeded the requested wave delivery budget')

    on_stage('lab')
    handoff = {
        'schema': 'factory.wave-handoff/1', 'campaign_id': directory.name,
        'continuous_campaign_id': spec['campaign_id'], 'target_profile': BLUEZONE,
        'dimension_shape': shape, 'parent_winner': parent.get('id'),
        'model': inputs['model'].name, 'gpu_ids': list(gpus), 'vram_limit_mib': vram_limit,
        'deliveries': [
            {'combo_id': row['id'], 'quant': quant, 'source': row['source'],
             'batch_id': row['batch_id'], 'bundle_sha256': row['bundle_sha256'],
             'executable_sha256': row.get('executable_sha256'), 'package_id': row['package_id'],
             'node_id': row['node_id'], 'gate_policy': row.get('gate_policy', 'bit_exact'),
             **({'runtime': row['runtime'], 'arm': row['arm']} if managed else {}),
             **({'release_scope': row['release_scope']} if release else {}),
             **({'cell': row['cell']} if measured else {})}
            for row in deliveries
        ],
        'pipeline': provenance, 'profile_sha256': profile_sha256,
    }
    if 'attempt_id' in spec:
        handoff['attempt_id'] = spec['attempt_id']
    if batch_failures:
        handoff['batch_failures'] = batch_failures
    if fast_screen:
        handoff['fast_screen'] = True
    if resident:
        handoff['resident'] = True
    if measured:
        handoff.update(requested_cells=fresh_bluezone.cells_for(shape), fresh_inputs=fresh.identity)
    if profiling and not release:
        handoff['profiling'] = profiling
    if release:
        handoff['release_gate'] = release
        handoff['scope'] = scope
        handoff['counts'] = {'planned': planned_count, 'admitted': admitted_count, 'distinct': len(deliveries)}
        handoff['engine_revision'] = revision
        handoff['accounting'] = {
            'scheduler_observed_tokens': sum(observed_tokens) if observed_tokens else None,
            'cost_usd': None,
        }

    try:
        handoff, board, contenders, dispatch = await asyncio.to_thread(
            bluezone_wave_dispatch.dispatch_wave, directory, inputs, gpus, deliveries, handoff,
            release=release, fresh=fresh.identity if measured else None, retry_collection=True, on_stage=on_stage,
        )
    except bluezone_wave_dispatch.WaveMeasurementError as exc:
        if managed and not measured:
            _safe_update_cc_scorecard(directory, spec, deliveries, exc.board['results'], diagnostic=True, board=exc.board)
        if measured and unsettled:
            raise RuntimeError(unsettled) from exc
        raise
    completion = dict(status='completed', wave_id=directory.name, intent_id=provenance[0]['intent_id'],
                      lab_dispatch=dispatch, report_sha256=dispatch['report_sha256'])
    # Keep requested arms stable for dispatcher retries. Use effective settings for predictions.
    if managed:
        deliveries = [dict(row, runtime=arm['runtime'])
                      for row, arm in zip(deliveries, handoff['deliveries'], strict=True)]
    elif measured:
        runtime_by_id = {c['id']: c['runtime'] for c in contenders}
        for row in deliveries:
            if row['id'] in runtime_by_id:
                row['runtime'] = runtime_by_id[row['id']]
    pack = dict(inputs.get('model_meta') or {}, quant_family=quant)
    pack['size_gb'] = pack.get('size_gb') or inputs['model'].stat().st_size / (1024 ** 3)
    prediction_spec = dict(spec, prediction_pack=pack)
    if release:
        _ensure_wave_cdr_report(directory, prediction_spec, shape, deliveries, board)
        return completion
    if measured:
        if unsettled:
            raise RuntimeError(unsettled)
        fresh_bluezone.verify_matrix(handoff, board, fresh.identity)
        if any(batch['scheduler_outcome'] != 'delivered' for batch in provenance):
            raise ValueError('A partial Scheduler batch cannot complete a fresh Bluezone wave')
    try:
        ranked = _ranked(handoff, board)
    except ValueError:
        if managed:
            _safe_update_cc_scorecard(directory, spec, deliveries, board['results'],
                                      diagnostic=True, handoff=handoff, board=board)
        raise
    winner = ranked[0]
    contender = next(row for row in contenders if row['id'] == winner['id'])
    source = contender['source']
    commit = await asyncio.to_thread(_retain_winner_source, directory, contender)
    write_json(directory / 'intent.json', {'objective': spec['prompt'], 'dimension_shape': shape})
    wave_cdr_report = _ensure_wave_cdr_report(directory, prediction_spec, shape, deliveries, board)
    scorecard_warning = None
    if managed:
        scorecard_warning = _safe_update_cc_scorecard(directory, spec, deliveries, board['results'],
                                                      certified=True, handoff=handoff, board=board)
        with Store(campaign_home) as campaign_store:
            _calibrate_wave_predictor(
                campaign_store,
                spec['campaign_id'],
                prediction_spec,
                wave_cdr_report,
                board,
                full_gpu=bool(model_fully_resident if model_fully_resident is not None else True),
            )
    refs = dispatch.get('kernel_profiles', {})
    winner_ref = refs.get(winner['id'])
    if enrollment is not None and winner_ref:
        try:
            receipt = await asyncio.to_thread(
                _record_managed_profile_at_home, campaign_home, directory, contender, winner_ref, inputs['model'])
            if receipt:
                with Store(campaign_home) as campaign_store:
                    await _qualify_managed_profile(campaign_store, spec, contender['task_id'], receipt['obs_id'])
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            write_json(directory / 'kernel-profile-unavailable.json', {'reason': sanitize(str(exc))[:300]})
    return {**completion, **progress, **({'kernel_profiles': refs} if refs else {}),
            **({'scorecard_warning': scorecard_warning} if scorecard_warning else {}),
            'winner': {**({'kernel_profile': winner_ref} if winner_ref else {}),
                       **({'cell': winner['cell'], 'quant': quant} if measured else {}),
                       **({'runtime': contender['runtime'], 'quant': quant} if managed else {}),
                       'id': winner['id'], 'decode_tok_s': winner['decode_tok_s'],
                       'base_commit': source['base_commit'], 'head_tree': source['head_tree'], 'commit': commit}}


def main():
    from .release_gate.contract import GateError

    request, output = map(Path, sys.argv[1:])
    stage = 'setup'
    identity = {}

    def on_stage(name, run_id=None, *, stage_status='running', status='running'):
        nonlocal stage
        if name in attempts.STAGES:
            stage = name
        if 'attempt_id' in identity:
            # A later batch can be planning while earlier Factory directories still exist.
            payload = dict(identity, stage=stage, run_id=run_id)
            if stage_status in attempts.STAGE_STATUSES:
                payload['stage_status'] = stage_status
            if status:
                payload['status'] = status
            write_json(output.parent / 'wave-stage.json', payload)

    try:
        spec = read_object(request)
        identity = {key: spec[key] for key in ('wave_id', 'campaign_id', 'iteration', 'attempt_id') if key in spec}
        result = asyncio.run(execute_wave(spec, output.parent, on_stage=on_stage))
    except GateError as exc:
        fail_stage = stage if stage in attempts.STAGES else 'worker'
        on_stage(fail_stage, stage_status='failed', status='failed')
        write_json(output, dict(identity, status='failed', stage=fail_stage, stage_status='failed',
                                finished_at=time.time(), release_error=exc.reason))
        return 1
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        failure = attempts.failure_details(str(exc), stage=stage, exit_code=getattr(exc, 'returncode', None))
        if stage in ('planner', 'intent') and stage == failure['stage']:
            evidence = stage_evidence(output.parent)
            if evidence.get('stage') == stage and 'stage_status' in evidence:
                failure.update(evidence)
        failure.setdefault('stage_status', 'failed')
        failure['error'] = failure.pop('reason')
        fail_stage = failure.get('stage') if failure.get('stage') in attempts.STAGES else (
            stage if stage in attempts.STAGES else 'worker'
        )
        on_stage(fail_stage, stage_status=failure['stage_status'], status='failed')
        write_json(output, dict(identity, status='failed', finished_at=time.time(), **failure))
        return 1
    if result['status'] == 'failed':
        fail_stage = result.get('stage') if result.get('stage') in attempts.STAGES else (
            stage if stage in attempts.STAGES else 'worker'
        )
        fail_stage_status = (
            result.get('stage_status') if result.get('stage_status') in attempts.STAGE_STATUSES else 'failed'
        )
        on_stage(fail_stage, stage_status=fail_stage_status, status='failed')
        write_json(output, dict(result, **identity, stage=fail_stage, stage_status=fail_stage_status,
                                finished_at=time.time()))
        return 1
    if result.get('status') == 'completed':
        on_stage('lab', stage_status='succeeded', status='completed')
    write_json(output, dict(result, **identity))
    return 0


if __name__ == '__main__':
    sys.exit(main())
