"""Managed execution of Cockpit waves through the Factory and Bluezone lab."""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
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

    paths = {
        'profile': _configured_path('FACTORY_BLUEZONE_OP_PROFILE', root / 'op_profile_sm89.json'),
        'stock': _configured_path('FACTORY_BLUEZONE_STOCK_BINARY',
                                  root.parent / 'run4-granite-production/build-cuda-sm89/bin/llama-server'),
        'model': model_path,
        'cuda': _configured_path('FACTORY_BLUEZONE_CUDA_ROOT', Path.home() / 'cuda-13.2'),
    }
    if resolved_model_meta is not None:
        paths['model_meta'] = resolved_model_meta
    missing = [name for name in ('profile', 'model', 'stock') if not paths[name].is_file()]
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


PINNABLE_PROVIDERS: frozenset[str] = frozenset({'agy', 'codex', 'gemini'})
_KNOWN_AGY_MODELS: frozenset[str] = frozenset({
    'gemini-helium-low', 'gemini-helium-medium', 'gemini-helium-high',
    'gemini-4-neon-low', 'gemini-4-neon-medium', 'gemini-4-neon-high',
    'gemini-4-carbon-low', 'gemini-4-carbon-medium', 'gemini-4-carbon-high',
    'gemini-4-hydrogen-low', 'gemini-4-hydrogen-medium', 'gemini-4-hydrogen-high',
})
_AGY_SUFFIX_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z', re.ASCII)
_ROUTING_ROLE_ENV: tuple[tuple[str, str], ...] = (
    ('intent', 'FACTORY_INTENT_MODEL'),
    ('planner', 'FACTORY_PLANNER_MODEL'),
    ('scheduler', 'FACTORY_SCHEDULER_MODEL'),
    ('actor', 'FACTORY_ACTOR_MODEL'),
    ('reviewer', 'FACTORY_REVIEW_MODEL'),
)
_ALL_MODEL_ENV_KEYS: tuple[str, ...] = (
    'FACTORY_AGENT_MODEL',
    'FACTORY_ACTOR_MODEL',
    'FACTORY_INTENT_MODEL',
    'FACTORY_PLANNER_MODEL',
    'FACTORY_SCHEDULER_MODEL',
    'FACTORY_REVIEW_MODEL',
)
_ALL_URL_ENV_KEYS: tuple[str, ...] = (
    'FACTORY_AGENT_OPENAI_BASE_URL',
    'FACTORY_REVIEW_OPENAI_BASE_URL',
    'FACTORY_INTENT_OPENAI_BASE_URL',
    'FACTORY_PLANNER_OPENAI_BASE_URL',
    'FACTORY_SCHEDULER_OPENAI_BASE_URL',
    'FACTORY_ACTOR_OPENAI_BASE_URL',
)
_URL_ROLE_KEY_PAIRS: tuple[tuple[str, str, str], ...] = (
    ('FACTORY_AGENT_OPENAI_BASE_URL', 'FACTORY_AGENT_API_KEY', 'FACTORY_AGENT_API_KEY_FILE'),
    ('FACTORY_REVIEW_OPENAI_BASE_URL', 'FACTORY_REVIEW_API_KEY', 'FACTORY_REVIEW_API_KEY_FILE'),
    ('FACTORY_INTENT_OPENAI_BASE_URL', 'FACTORY_INTENT_API_KEY', 'FACTORY_INTENT_API_KEY_FILE'),
    ('FACTORY_PLANNER_OPENAI_BASE_URL', 'FACTORY_PLANNER_API_KEY', 'FACTORY_PLANNER_API_KEY_FILE'),
    ('FACTORY_SCHEDULER_OPENAI_BASE_URL', 'FACTORY_SCHEDULER_API_KEY', 'FACTORY_SCHEDULER_API_KEY_FILE'),
    ('FACTORY_ACTOR_OPENAI_BASE_URL', 'FACTORY_ACTOR_API_KEY', 'FACTORY_ACTOR_API_KEY_FILE'),
)


def _endpoint_origin(url: str | None) -> str | None:
    if not url:
        return None
    from urllib.parse import urlsplit
    parts = urlsplit(str(url).strip())
    if parts.scheme not in {'http', 'https'} or not parts.hostname:
        return None
    scheme = parts.scheme.lower()
    host = parts.hostname.lower()
    default_port = 443 if scheme == 'https' else 80
    host_fmt = f'[{host}]' if ':' in host else host
    return f'{scheme}://{host_fmt}:{parts.port}' if parts.port is not None and parts.port != default_port else f'{scheme}://{host_fmt}'


def _bind_role_endpoints_atomically(
    env: dict[str, str],
    target_url: str,
    *,
    key_file: str | None = None,
    api_key: str | None = None,
    force_all_urls: bool = False,
) -> None:
    """Rewrite role endpoint URLs together with their credentials so unrelated secrets never cross origins."""
    normalized_url = target_url.rstrip('/')
    target_origin = _endpoint_origin(normalized_url)
    if target_origin is None:
        raise ValueError('Target model endpoint URL is invalid')
    for url_key, key_env, key_file_env in _URL_ROLE_KEY_PAIRS:
        should_write = (
            force_all_urls
            or url_key in ('FACTORY_AGENT_OPENAI_BASE_URL', 'FACTORY_REVIEW_OPENAI_BASE_URL')
            or bool(env.get(url_key))
        )
        if not should_write:
            continue
        old_origin = _endpoint_origin(env.get(url_key))
        origin_changed = old_origin != target_origin
        env[url_key] = normalized_url
        if origin_changed or key_file is not None or api_key is not None:
            env.pop(key_env, None)
            env.pop(key_file_env, None)
            if key_file:
                env[key_file_env] = key_file
            elif api_key:
                env[key_env] = api_key
        if url_key == 'FACTORY_REVIEW_OPENAI_BASE_URL':
            if env.get('FACTORY_REVIEW_API_KEY') or env.get('FACTORY_REVIEW_API_KEY_FILE'):
                env['FACTORY_REVIEW_AUTH_ORIGIN'] = target_origin
            else:
                env.pop('FACTORY_REVIEW_AUTH_ORIGIN', None)


@contextmanager
def _scoped_env(updates: dict[str, str | None]):
    previous = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, old_val in previous.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def _infer_routing_provider(model: str, *, pinned_provider: str | None = None) -> str | None:
    """Map a configured model string to its owning provider, validating `agy/` suffixes."""
    raw = (model or '').strip()
    low = raw.lower()
    if not low or low in {'pool/auto', 'auto'}:
        return None
    if low.startswith('agy/'):
        suffix = raw.split('/', 1)[1]
        if not suffix or not _AGY_SUFFIX_RE.fullmatch(suffix):
            raise ValueError('Invalid agy model identifier')
        return 'agy'
    if pinned_provider == 'agy' and low in _KNOWN_AGY_MODELS:
        return 'agy'
    if low.startswith(('gemini-', 'gemini/', 'models/gemini', 'auto-gemini')):
        return 'gemini'
    if low in {'codex'} or low.startswith(('gpt-', 'o1', 'o3', 'o4', 'codex/')):
        return 'codex'
    return 'external'


def _is_pool_managed_model(model: str) -> bool:
    low = (model or '').strip().lower()
    if not low:
        return False
    return low in {'pool/auto', 'auto'} or low.startswith((
        'agy/',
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


def _sanitize_bridge_url(url: str | None) -> str | None:
    """Return scheme://host[:port][path] with userinfo, query, and fragment stripped."""
    if not url:
        return None
    from urllib.parse import urlsplit
    parts = urlsplit(str(url).strip())
    if parts.scheme not in {'http', 'https'} or not parts.hostname:
        return None
    host = f'[{parts.hostname}]' if ':' in parts.hostname else parts.hostname
    netloc = f'{host}:{parts.port}' if parts.port is not None else host
    return f'{parts.scheme}://{netloc}{parts.path}'


def _health_url_for_base(base_url: str) -> str | None:
    from urllib.parse import urlsplit
    parts = urlsplit(base_url.strip())
    if parts.scheme not in {'http', 'https'} or not parts.hostname:
        return None
    host = f'[{parts.hostname}]' if ':' in parts.hostname else parts.hostname
    netloc = f'{host}:{parts.port}' if parts.port is not None else host
    path = parts.path.rstrip('/')
    if path.endswith('/v1'):
        path = path[:-3]
    return f'{parts.scheme}://{netloc}{path}/healthz'


def _probe_bridge_health(base_url: str, *, timeout_s: float = 0.6) -> dict | None:
    health_url = _health_url_for_base(base_url)
    if not health_url:
        return None
    try:
        with urllib.request.urlopen(health_url, timeout=timeout_s) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode('utf-8'))
                if isinstance(payload, dict):
                    return payload
    except Exception:
        return None
    return None


def _discover_model_pool_bridge_with_health(
    env: dict[str, str],
    *,
    required_provider: str | None = None,
) -> tuple[str, str | None, dict | None] | None:
    """Locate a local Model Pool bridge advertising `required_provider` (or `gemini` when unpinned)."""
    explicit_url = (env.get('FACTORY_MODEL_POOL_OPENAI_BASE_URL') or '').strip()
    explicit_key_file = (env.get('FACTORY_MODEL_POOL_API_KEY_FILE') or '').strip() or None
    if explicit_url:
        normalized = explicit_url.rstrip('/')
        if required_provider == 'agy':
            payload = _probe_bridge_health(normalized)
            if payload is None or required_provider not in (payload.get('providers') or ()):
                return None
            return normalized, explicit_key_file, payload
        return normalized, explicit_key_file, None

    default_url = 'http://127.0.0.1:18768/v1'
    default_token_file = Path.home() / '.local' / 'share' / 'rsidemo' / 'operations' / 'studio-model' / 'bridge.token'
    payload = _probe_bridge_health(default_url)
    if payload is None:
        return None
    providers = payload.get('providers') or ()
    needed = required_provider or 'gemini'
    if needed in providers:
        token_path = str(default_token_file) if default_token_file.is_file() else None
        return default_url, token_path, payload
    return None


def _discover_model_pool_bridge(env: dict[str, str]) -> tuple[str, str | None] | None:
    """Locate the local multi-provider Model Pool bridge URL + token file when running."""
    found = _discover_model_pool_bridge_with_health(env)
    if found is None:
        return None
    return found[0], found[1]


def _apply_model_pool_bridge_route(
    env: dict[str, str],
    *,
    required_provider: str | None = None,
    force_all_urls: bool = False,
) -> bool:
    """Route pool-managed role endpoints to a verified pool bridge without silent substitution."""
    selected = (env.get('FACTORY_AGENT_MODEL') or env.get('FACTORY_ACTOR_MODEL') or '').strip()
    if not required_provider and not _is_pool_managed_model(selected):
        return False
    bridge = _discover_model_pool_bridge_with_health(env, required_provider=required_provider)
    if bridge is None:
        return False
    bridge_url, token_file, _payload = bridge
    _bind_role_endpoints_atomically(
        env,
        bridge_url,
        key_file=token_file,
        force_all_urls=force_all_urls,
    )
    return True


def _load_pool_routing_data() -> dict:
    try:
        from jiuwenswarm.server.runtime.model_pool import default_pool_root
        routing_path = default_pool_root() / 'routing.json'
        if not routing_path.is_file():
            return {}
        data = json.loads(routing_path.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _pool_routing_model_overrides(data: dict | None = None) -> dict[str, str]:
    """Read user-selected active model routing from Cockpit Settings (routing.json) when present."""
    routing = _load_pool_routing_data() if data is None else data
    if not isinstance(routing, dict):
        return {}
    default_model = str(routing.get('default_model') or '').strip()
    role_models = routing.get('role_models') if isinstance(routing.get('role_models'), dict) else {}
    overrides: dict[str, str] = {}
    if default_model:
        for env_key in _ALL_MODEL_ENV_KEYS:
            overrides[env_key] = default_model
    for role_key, env_key in _ROUTING_ROLE_ENV:
        val = str(role_models.get(role_key) or '').strip()
        if val:
            overrides[env_key] = val
    return overrides


def _resolve_pinned_provider(env: dict[str, str], spec, model_snapshot, routing_data: dict) -> str | None:
    sources = (
        ('env', env.get('FACTORY_PINNED_PROVIDER')),
        ('spec', spec.get('pinned_provider') if isinstance(spec, dict) else None),
        ('model_snapshot', model_snapshot.get('pinned_provider') if isinstance(model_snapshot, dict) else None),
        ('routing.json', routing_data.get('pinned_provider') if isinstance(routing_data, dict) else None),
    )
    resolved: list[tuple[str, str]] = []
    for label, raw in sources:
        val = str(raw or '').strip().lower()
        if not val:
            continue
        if val not in PINNABLE_PROVIDERS:
            raise ValueError(f'Unsupported pinned provider from {label}')
        resolved.append((label, val))
    distinct = {val for _, val in resolved}
    if len(distinct) > 1:
        raise ValueError('Conflicting pinned_provider settings across campaign sources')
    return next(iter(distinct), None)


def _apply_campaign_model_routing(
    env: dict[str, str],
    *,
    fresh=False,
    release=False,
    spec=None,
    model_snapshot=None,
    routing_data: dict | None = None,
) -> dict:
    """Resolve and freeze one credential-free routing record, mutating `env` in place."""
    routing = _load_pool_routing_data() if routing_data is None else routing_data
    pinned = _resolve_pinned_provider(env, spec, model_snapshot, routing)

    applied_pool_routing = False
    snapshot_default = None
    snapshot_env: dict[str, str] = {}
    if isinstance(model_snapshot, dict):
        raw_default = str(model_snapshot.get('default_model') or '').strip()
        snapshot_default = raw_default or None
        if isinstance(model_snapshot.get('env'), dict):
            snapshot_env = {
                str(k): str(v).strip()
                for k, v in model_snapshot['env'].items()
                if str(k).startswith('FACTORY_') and str(k).endswith('_MODEL') and str(v or '').strip()
            }

    if not (fresh or release):
        if snapshot_env:
            env.update(snapshot_env)
            applied_pool_routing = True
        else:
            pool_overrides = _pool_routing_model_overrides(routing)
            if pool_overrides:
                env.update(pool_overrides)
                applied_pool_routing = True
    elif pinned is not None and snapshot_env:
        env.update(snapshot_env)
        applied_pool_routing = True

    # Validate explicit `agy/` identifiers and detect implicit `agy` pinning before legacy defaults.
    for key in _ALL_MODEL_ENV_KEYS:
        val = env.get(key, '').strip()
        if not val:
            continue
        inferred = _infer_routing_provider(val, pinned_provider=pinned)
        if pinned is None and inferred == 'agy':
            pinned = 'agy'
    if snapshot_default:
        inferred = _infer_routing_provider(snapshot_default, pinned_provider=pinned)
        if pinned is None and inferred == 'agy':
            pinned = 'agy'

    bridge_applied = False
    if pinned is not None:
        env['FACTORY_PINNED_PROVIDER'] = pinned
        env['FACTORY_BRIDGE_FAILOVER'] = '0'
        if snapshot_default and _infer_routing_provider(snapshot_default, pinned_provider=pinned) != pinned:
            raise ValueError(f'Pinned provider {pinned!r} conflicts with saved snapshot default_model')
        for key in _ALL_MODEL_ENV_KEYS:
            val = env.get(key, '').strip()
            if val and _infer_routing_provider(val, pinned_provider=pinned) != pinned:
                raise ValueError(f'Pinned provider {pinned!r} conflicts with {key}')
        cc_factory_override = env.get('FACTORY_CC_FACTORY_MODEL', '').strip()
        if cc_factory_override and _infer_routing_provider(cc_factory_override, pinned_provider=pinned) != pinned:
            raise ValueError(f'Pinned provider {pinned!r} conflicts with FACTORY_CC_FACTORY_MODEL')
        if env.get('FACTORY_REVIEW_CMD', '').strip():
            raise ValueError(f'Pinned provider {pinned!r} conflicts with inherited FACTORY_REVIEW_CMD')
        default_model = (
            snapshot_default
            or env.get('FACTORY_AGENT_MODEL', '').strip()
            or env.get('FACTORY_ACTOR_MODEL', '').strip()
            or (
                str(routing.get('default_model') or '').strip()
                if isinstance(routing, dict) and str(routing.get('default_model') or '').strip()
                and _infer_routing_provider(str(routing.get('default_model')), pinned_provider=pinned) == pinned
                else ''
            )
            or None
        )
        if pinned == 'agy' and not default_model:
            raise ValueError("Pinned provider 'agy' requires an explicit model identifier")
        if default_model:
            for key in _ALL_MODEL_ENV_KEYS:
                if not env.get(key, '').strip():
                    env[key] = default_model
        if pinned == 'agy':
            bridge_applied = _apply_model_pool_bridge_route(env, required_provider='agy', force_all_urls=True)
            if not bridge_applied:
                explicit_agent = env.get('FACTORY_AGENT_OPENAI_BASE_URL', '').strip()
                health = _probe_bridge_health(explicit_agent) if explicit_agent else None
                if health is not None and 'agy' in (health.get('providers') or ()):
                    agent_key_file = env.get('FACTORY_AGENT_API_KEY_FILE', '').strip() or None
                    agent_key = None if agent_key_file else (env.get('FACTORY_AGENT_API_KEY', '').strip() or None)
                    _bind_role_endpoints_atomically(
                        env,
                        explicit_agent,
                        key_file=agent_key_file,
                        api_key=agent_key,
                        force_all_urls=True,
                    )
                    bridge_applied = True
                else:
                    raise ValueError("Pinned provider 'agy' is unavailable on the configured model bridge")
        elif applied_pool_routing:
            bridge_applied = _apply_model_pool_bridge_route(env, required_provider=pinned, force_all_urls=True)
            if not bridge_applied and pinned in {'codex', 'gemini'}:
                raise ValueError(f'Pinned provider {pinned!r} is unavailable on the configured model bridge')
    else:
        # Unpinned legacy behavior: managed waves keep ACTOR_MODEL defaults; release waves pin ACTOR_MODEL.
        if not fresh and (release or not env.get('FACTORY_ACTOR_MODEL', '').strip()):
            env['FACTORY_ACTOR_MODEL'] = ACTOR_MODEL
        env.setdefault('FACTORY_PLANNER_MODEL', ACTOR_MODEL)
        env.setdefault('FACTORY_SCHEDULER_MODEL', ACTOR_MODEL)
        if not (fresh or release) and applied_pool_routing:
            bridge_applied = _apply_model_pool_bridge_route(env)

    effective_model = (env.get('FACTORY_AGENT_MODEL') or env.get('FACTORY_ACTOR_MODEL') or '').strip() or None
    effective_provider = pinned or (
        _infer_routing_provider(effective_model) if effective_model else None
    )
    bridge_url = _sanitize_bridge_url(env.get('FACTORY_AGENT_OPENAI_BASE_URL'))
    failover_enabled = (
        False
        if pinned is not None
        else (
            env.get('FACTORY_BRIDGE_FAILOVER', '').strip().lower() in {'1', 'true', 'yes'}
            or bool(routing.get('failover_enabled'))
        )
    )
    roles_env = {key: env[key].strip() for key in _ALL_MODEL_ENV_KEYS if env.get(key, '').strip()}
    role_models = {role: env[key].strip() for role, key in _ROUTING_ROLE_ENV if env.get(key, '').strip()}
    transport = (
        'agy-stream-json-stdin' if effective_provider == 'agy'
        else 'model-pool-bridge' if bridge_applied
        else 'configured-openai-endpoint'
    )
    return {
        'schema': 'factory.model-routing/1',
        'pinned_provider': pinned,
        'effective_provider': effective_provider,
        'default_model': effective_model,
        'role_models': role_models,
        'roles_env': roles_env,
        'transport': transport,
        'bridge_url': bridge_url,
        'failover_enabled': failover_enabled,
    }


def resolve_campaign_model_routing(
    env=None,
    *,
    fresh=False,
    release=False,
    spec=None,
    model_snapshot=None,
    routing_data: dict | None = None,
) -> dict:
    """Return a frozen, credential-free model-routing record without mutating the caller env."""
    working = dict(os.environ if env is None else env)
    return _apply_campaign_model_routing(
        working,
        fresh=fresh,
        release=release,
        spec=spec,
        model_snapshot=model_snapshot,
        routing_data=routing_data,
    )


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


def _worker_environment(*, fresh=False, release=False, model_snapshot=None, spec=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.pop('COCKPIT_OPERATOR_TOKEN', None)
    env.pop('COCKPIT_OPERATOR_TOKEN_FILE', None)
    env.pop('COCKPIT_RELEASE_TOKEN', None)
    _apply_campaign_model_routing(
        env,
        fresh=fresh,
        release=release,
        spec=spec,
        model_snapshot=model_snapshot,
    )
    return env


class WaveExecutor:
    def __init__(self, root=None):
        self.root = Path(root).expanduser().resolve() if root else _configured_path(
            'FACTORY_CONTINUOUS_RUN_ROOT', DEFAULT_ROOT,
        )
        self._process_lock = threading.Lock()
        self._processes: set[subprocess.Popen] = set()
        self._closed = False

    @staticmethod
    def _terminate(process):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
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

    def close(self):
        with self._process_lock:
            self._closed = True
            for proc in list(self._processes):
                self._terminate(proc)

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
                spec=spec,
            )
            # A worker in its own session may outlive Cockpit. Keep both the lab and
            # the specific attempt leased until the last owner exits.
            launch = {'pass_fds': (lock.fileno(), owner.fileno())}
            if release:
                from .release_gate.deployment import ROOT
                env['PYTHONPATH'] = str(ROOT)
                launch['cwd'] = ROOT
            timeout = int(os.environ.get('FACTORY_CONTINUOUS_WAVE_TIMEOUT_S', '28800'))
            with tempfile.TemporaryFile() as log:
                with self._process_lock:
                    if self._closed:
                        raise RuntimeError('Cockpit is shutting down')
                    child = subprocess.Popen(
                        [*command, str(request), str(outcome)], env=env, start_new_session=True,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **launch,
                    )
                    self._processes.add(child)
                timed_out = False
                try:
                    code = child.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self._terminate(child)
                    code = child.wait()
                finally:
                    self._terminate(child)
                    with self._process_lock:
                        self._processes.discard(child)
                    if timed_out or child.returncode:
                        try:
                            # A normal error exit can leave a published report awaiting collection.
                            self._abandon_dispatch(directory, identity.get('attempt_id'),
                                                   cancelled=timed_out or self._closed or child.returncode < 0)
                        except (OSError, sqlite3.Error, ValueError) as exc:
                            # Preserve the worker's own diagnostic even when storage is unavailable.
                            log.write(f'\nLab queue cleanup failed ({type(exc).__name__})\n'.encode())
                    log.seek(0, os.SEEK_END)
                    log.seek(max(0, log.tell() - 65536))
                    (directory / 'worker.log').write_text(
                        sanitize(log.read().decode(errors='replace')), encoding='utf-8',
                    )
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


def _ensure_wave_cdr_report(directory, spec, shape, deliveries, board):
    from . import cdr_pipeline

    try:
        report = read_object(directory / 'cdr-filter-report.json')
    except (FileNotFoundError, ValueError):
        report = {}
    rows = report.get('matrix')
    funnel = report.get('funnel')
    matching_report = (
        report.get('schema') == cdr_pipeline.CDR_REPORT_SCHEMA
        and report.get('wave_id') == directory.name
        and isinstance(funnel, dict)
        and all(type(funnel.get(key)) is int for key in cdr_pipeline.FUNNEL_COUNTS)
        and isinstance(rows, list)
        and len(rows) == len(deliveries)
        and all(isinstance(row, dict) and isinstance(row.get('combo_id'), str)
                and isinstance(row.get('choices'), dict) for row in rows)
        and {row['combo_id'] for row in rows} == {row['id'] for row in deliveries}
    )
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


def _scorecard_owner(store, task, nodes, delivery):
    """Attribute only deliveries with a single frozen owner of accepted source diffs."""
    from .final_binding import frozen_binding
    from .node_check import CheckError, accepted_groups, effective_spec

    task_id = task['task_id']
    pending = list(delivery.get('depends_on', []))
    seen, owners = set(), set()
    by_id = {node['node_id']: node for node in nodes}
    try:
        while pending:
            node_id = pending.pop()
            if node_id in seen:
                continue
            seen.add(node_id)
            node = by_id[node_id]
            pending.extend(node['depends_on'])
            diffs = {name for name, _ in accepted_groups(store, task_id, node, kind='diff')}
            if not diffs:
                continue
            spec = effective_spec(task, node) or {}
            binding = frozen_binding(store, task_id, node_id)
            if not binding:
                return None
            cc_by_diff = {name: set() for name in diffs}
            for cc in spec.get('ccs', []):
                for name in diffs.intersection(cc['outputs']):
                    cc_by_diff[name].add(cc['cc'])
            if any(len(ccs) != 1 for ccs in cc_by_diff.values()):
                return None
            for cc in set.union(*cc_by_diff.values()):
                pin = binding['releases'].get(cc)
                if not pin:
                    return None
                owners.add((cc, pin['release'], node_id))
    except (CheckError, ValueError):
        return None
    identities = {(cc, release) for cc, release, _ in owners}
    if len(identities) == 1:
        cc, release, node_id = min(owners)
        return dict(cc_id=cc, release=release, node_id=node_id, task_id=task_id, home=store.home)
    return None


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
        owner = delivery.get('cc_scorecard_owner')
        result = by_id.get(delivery['id'])
        if not owner or result is None:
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
        finding_id = 'cc-wave-finding:' + delivery['id']
        receipt = dict(dispatch_id=delivery['id'], wave_id=directory.name, wave_number=spec['iteration'],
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
                    limitations='Single pinned CC owner of a managed wave delivery.'))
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
    for node in nodes:
        if node.get('kind') != 'deliver' or node.get('state') != 'done':
            continue
        custody = lab_manager.custody_receipt(store, task, node, node['evidence_ids'])
        if not custody:
            raise ValueError('Completed Scheduler delivery is missing current Lab custody evidence')
        custody_row = store.read(task_id, custody)
        package_id = custody_row['values']['package_id']
        package = json.loads(store.artifact_bytes(task_id, f'lab-package:{package_id}'))
        selected = package['lab_task']['arms']
        candidate_arms = [arm['id'] for arm in package['contract']['document']['arms']
                          if arm['role'] in {'candidate', 'combined'} and arm['id'] in selected]
        if not candidate_arms:
            raise ValueError('Lab custody package has no candidate source delivery')
        for arm in candidate_arms:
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
            row = dict(
                source=source, bundle=path, bundle_sha256=artifact['sha256'],
                package_id=package_id, node_id=node['node_id'], artifact_id=artifact_id,
                custody_id=custody,
                runtime=bluezone_screen.arm_runtime(selected[arm]),
                gate_policy='quality_non_inferiority' if _source_quality_required(package) else 'bit_exact',
            )
            if scorecard:
                row.update(arm=arm, task_id=task_id,
                           cc_scorecard_owner=_scorecard_owner(store, task, all_nodes, node))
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


def _materialize_private_attempt_snapshots(resolved_attachments: list[dict], snapshot_dir: Path) -> list[dict]:
    """Copy verified attachment bytes into private, exclusive, read-only (0o444) per-attempt snapshot files."""
    import stat as _stat
    from . import attachments

    if not resolved_attachments:
        return []
    parent = snapshot_dir.parent
    if attachments.is_link(parent) or attachments.is_link(snapshot_dir):
        raise ValueError('Attempt attachment snapshot directory must not be a symlink or junction')
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    snapshot_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    resolved_dir = snapshot_dir.resolve()
    if not resolved_dir.is_relative_to(parent.resolve()):
        raise ValueError('Attempt attachment snapshot directory escapes wave root')

    snapshots: list[dict] = []
    for row in resolved_attachments:
        entry = row['entry']
        did, fmt, sha, size_bytes = entry['id'], entry['format'], entry['sha256'], entry['size_bytes']
        raw_bytes = row.get('bytes')
        if raw_bytes is None:
            src_path = Path(row['path'])
            raw_bytes = attachments._verify_file_bytes(
                src_path,
                src_path.parent,
                expected_sha256=sha,
                expected_size=size_bytes,
                label=f'Campaign attachment {did}',
            )
        elif not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) != size_bytes or hashlib.sha256(raw_bytes).hexdigest() != sha:
            raise ValueError(f'Campaign attachment {did} failed digest or size verification before snapshotting')
        data = bytes(raw_bytes)
        dest = resolved_dir / f'{did}.{fmt}'
        if attachments.is_link(dest):
            raise ValueError(f'Attempt attachment snapshot {did} must not be a symlink or junction')
        try:
            with dest.open('xb') as handle:
                handle.write(data)
            attachments._set_readonly(dest)
        except FileExistsError:
            st_existing = os.lstat(dest)
            if not _stat.S_ISREG(st_existing.st_mode) or st_existing.st_nlink != 1:
                raise ValueError(f'Attempt attachment snapshot {did} must be a private immutable regular file (not a hardlink)') from None
            existing_bytes = attachments._verify_file_bytes(
                dest,
                resolved_dir,
                expected_sha256=sha,
                expected_size=size_bytes,
                label=f'Attempt attachment snapshot {did}',
            )
            if existing_bytes != data:
                raise ValueError(f'Attempt attachment snapshot {did} changed across resume')
            if st_existing.st_mode & 0o222:
                attachments._set_readonly(dest)
        st_final = os.lstat(dest)
        if not _stat.S_ISREG(st_final.st_mode) or st_final.st_nlink != 1:
            raise ValueError(f'Attempt attachment snapshot {did} must not share a hardlink inode')
        snapshots.append({**row, 'path': dest, 'bytes': data})
    return snapshots


def _bind_batch_contract_digests(
    batch: dict,
    handoff: dict,
    task: dict,
    raw_contract: bytes,
    *,
    release: bool = False,
    measured: bool = False,
) -> None:
    """Bind distinct Intent/wave and Planner/Scheduler contract digests onto an admitted batch."""
    source_contract_digest = handoff.get('source_contract_digest')
    if measured and source_contract_digest != batch['contract_sha256']:
        raise ValueError('Bluezone Scheduler admitted a different Intent contract')
    handoff_contract_sha = handoff.get('contract_sha256')
    task_contract_sha = (task.get('constraints') or {}).get('contract_sha256')
    if handoff_contract_sha and task_contract_sha and handoff_contract_sha != task_contract_sha:
        raise ValueError('Bluezone Scheduler handoff contract_sha256 differs from task constraints')
    wave_contract_sha256 = hashlib.sha256(raw_contract).hexdigest()
    sched_contract_sha256 = handoff_contract_sha or task_contract_sha
    batch['task_id'] = handoff['task_id']
    batch['run_id'] = handoff['run_id']
    batch['wave_contract_sha256'] = wave_contract_sha256
    if source_contract_digest:
        batch['source_contract_digest'] = source_contract_digest
    batch['scheduler_contract_sha256'] = sched_contract_sha256
    if not release and not measured and sched_contract_sha256:
        batch['contract_sha256'] = sched_contract_sha256


def _persist_scheduler_dispatch_receipts(
    scheduler_stores: list[tuple[Path, str, dict]],
    wave_directory: Path,
    dispatch: dict,
    *,
    attempt_id: str | None = None,
    release_digest: str | None = None,
) -> None:
    """Persist verified wave dispatch receipts into every admitted Scheduler-owned Store without host paths."""
    from .store import NotFound, Store

    if not isinstance(dispatch, dict):
        return
    wave_tid = str(dispatch.get('wave_task_id') or '').strip()
    package_id = str(dispatch.get('package_id') or '').strip()
    request_id = str(dispatch.get('request_id') or '').strip()
    report_sha = str(dispatch.get('report_sha256') or '').strip()
    if not (wave_tid and package_id and request_id and report_sha):
        raise ValueError('Dispatch receipt is missing required identity or digest fields')
    wave_name = wave_directory.name
    if not wave_name or '/' in wave_name or '\\' in wave_name or '..' in wave_name:
        raise ValueError('Invalid wave directory name for dispatch receipt')
    eff_attempt = dispatch.get('attempt_id') or attempt_id
    all_sched_ids = list(dict.fromkeys(
        str(tid).strip() for (_, tid, _b) in scheduler_stores if str(tid).strip()
    ))
    raw_links = dispatch.get('scheduler_task_links')
    links_by_tid: dict[str, list[dict]] = {}
    if isinstance(raw_links, list):
        for item in raw_links:
            if not isinstance(item, dict):
                continue
            stid = str(item.get('scheduler_task_id') or '').strip()
            if stid:
                links_by_tid.setdefault(stid, []).append(item)

    for home, sched_tid, batch_rec in scheduler_stores:
        wave_contract_sha = dispatch.get('wave_contract_sha256') or batch_rec.get('wave_contract_sha256')
        sched_contract_sha = batch_rec.get('scheduler_contract_sha256')
        entry_links = []
        for raw_link in links_by_tid.get(sched_tid, ()):
            entry_links.append({
                'wave_task_id': wave_tid,
                'wave_id': wave_name,
                'scheduler_task_id': sched_tid,
                'scheduler_run_id': raw_link.get('scheduler_run_id') or batch_rec.get('run_id'),
                'batch_id': raw_link.get('batch_id') or batch_rec.get('batch_id'),
                'attempt_id': raw_link.get('attempt_id') or eff_attempt,
                'plan_id': raw_link.get('plan_id') or batch_rec.get('plan_id'),
                'intent_id': raw_link.get('intent_id') or batch_rec.get('intent_id'),
                'wave_contract_sha256': raw_link.get('wave_contract_sha256') or wave_contract_sha,
                'scheduler_contract_sha256': raw_link.get('scheduler_contract_sha256') or sched_contract_sha,
                'contract_sha256': raw_link.get('scheduler_contract_sha256') or sched_contract_sha,
            })
        if not entry_links:
            entry_links.append({
                'wave_task_id': wave_tid,
                'wave_id': wave_name,
                'scheduler_task_id': sched_tid,
                'scheduler_run_id': batch_rec.get('run_id'),
                'batch_id': batch_rec.get('batch_id'),
                'attempt_id': eff_attempt,
                'plan_id': batch_rec.get('plan_id'),
                'intent_id': batch_rec.get('intent_id'),
                'wave_contract_sha256': wave_contract_sha,
                'scheduler_contract_sha256': sched_contract_sha,
                'contract_sha256': sched_contract_sha,
            })
        receipt_values = {
            'schema': 'factory.scheduler-dispatch-receipt/1',
            'wave_task_id': wave_tid,
            'wave_id': wave_name,
            'scheduler_task_id': sched_tid,
            'scheduler_run_id': batch_rec.get('run_id'),
            'batch_id': batch_rec.get('batch_id'),
            'intent_id': batch_rec.get('intent_id'),
            'plan_id': batch_rec.get('plan_id'),
            'attempt_id': eff_attempt,
            'package_id': package_id,
            'request_id': request_id,
            'evidence_id': dispatch.get('evidence_id') or f'{request_id}:report',
            'wave_contract_sha256': wave_contract_sha,
            'scheduler_contract_sha256': sched_contract_sha,
            'contract_sha256': sched_contract_sha,
            'manager_report_sha256': dispatch.get('manager_report_sha256'),
            'report_sha256': report_sha,
            'outcome': dispatch.get('outcome'),
            'job_id': dispatch.get('job_id'),
            'scheduler_task_ids': all_sched_ids or [sched_tid],
            'scheduler_task_links': entry_links,
        }
        if release_digest:
            receipt_values['release_digest'] = release_digest
        obs_id = f'lab-dispatch-{wave_tid}-{request_id}'
        with Store(home) as sched_store:
            try:
                existing = sched_store.read(sched_tid, obs_id)
            except NotFound:
                sched_store.append_observation(sched_tid, {
                    'obs_id': obs_id,
                    'kind': 'lab_dispatch',
                    'values': receipt_values,
                    'limitations': 'Verified Bluezone wave dispatch receipt linking Scheduler task to wave-lab report.',
                })
            else:
                if existing.get('values') != receipt_values:
                    raise ValueError('Conflicting Scheduler dispatch receipt already persisted')


def _verify_contract_attachments(contract: dict, manifest: list[dict]) -> None:
    """Fail closed if any admitted campaign attachment was dropped or mutated in contract.yaml."""
    ws_res = contract.get('workspace_resources') if isinstance(contract, dict) else None
    docs = (ws_res.get('documents') or []) if isinstance(ws_res, dict) else []
    by_id: dict[str, dict] = {}
    for entry in docs:
        if not isinstance(entry, dict):
            continue
        did = entry.get('id')
        if did in by_id:
            raise ValueError(f'Compiled contract contains duplicate attachment document ID {did!r}')
        if isinstance(did, str) and did:
            by_id[did] = entry
    for item in manifest:
        did = item['id']
        got = by_id.get(did)
        if got is None:
            raise ValueError(f'Compiled contract dropped campaign attachment {did!r}')
        for key in ('role', 'format', 'sha256', 'size_bytes'):
            if got.get(key) != item.get(key):
                raise ValueError(
                    f'Compiled contract mutated campaign attachment {did!r} field {key!r}'
                )


def _publish_campaign_attachments(store, task_id: str, resolved_attachments: list[dict]) -> list[dict]:
    """Re-verify staged attachment files and retain immutable ``attachment:<id>`` artifacts in Store."""
    from . import attachments

    records: list[dict] = []
    artifact_ids: list[str] = []
    for row in resolved_attachments:
        entry = row['entry']
        path = Path(row['path'])
        data = attachments._verify_file_bytes(
            path,
            path.parent,
            expected_sha256=entry['sha256'],
            expected_size=entry['size_bytes'],
            label=f"Campaign attachment {entry['id']}",
        )
        artifact_id = f"attachment:{entry['id']}"
        media_type = row['media_type']
        store.put_artifact(
            task_id,
            artifact_id,
            data,
            media_type,
            None,
            expected=(entry['sha256'], entry['size_bytes']),
        )
        artifact_ids.append(artifact_id)
        records.append({
            'id': entry['id'],
            'role': entry['role'],
            'format': entry['format'],
            'sha256': entry['sha256'],
            'size_bytes': entry['size_bytes'],
            'media_type': media_type,
            'artifact_id': artifact_id,
        })
    if records:
        store.append_observation(task_id, {
            'obs_id': f'gui-campaign-attachments-{task_id}',
            'kind': 'campaign_attachments',
            'source_artifacts': artifact_ids,
            'values': {'attachments': records},
            'limitations': 'Operator-supplied immutable campaign attachments.',
        })
    return records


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
    if managed:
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
    if resident is not None and type(resident) is not bool:
        raise ValueError('Residency flag must be a bool or None')
    if resident is True:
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
        raw_meta = inputs.get('model_meta')
        size_gb = raw_meta.get('size_gb') if isinstance(raw_meta, dict) else None
        if _speed(size_gb):
            model_mib = size_gb * 1024
    if not _speed(model_mib):
        return None
    return bool(model_mib < vram_limit)


def _resolve_wave_model_meta(inputs, *, spec=None, fresh_identity=None) -> tuple[dict | None, str | None]:
    """Initialize optional `model_meta` consistently and derive `model_id` from pinned inputs."""
    raw_meta = inputs.get('model_meta') if isinstance(inputs, dict) else None
    model_meta = raw_meta if isinstance(raw_meta, dict) else None
    candidates: list[object] = []
    if model_meta is not None:
        candidates.append(model_meta.get('model_id'))
    if isinstance(spec, dict):
        candidates.append(spec.get('model_id'))
    if isinstance(fresh_identity, dict) and isinstance(fresh_identity.get('model'), dict):
        pinned_model = fresh_identity['model']
        candidates.extend((pinned_model.get('id'), pinned_model.get('model_id'), pinned_model.get('name')))
    for item in candidates:
        if isinstance(item, str) and item.strip():
            return model_meta, item.strip()
    return model_meta, None


async def execute_wave(spec, directory, *, on_stage=lambda stage, run_id=None: None):
    from . import ai_planner, attachments, cc_scorecard, intent_compiler, lab_build, plan_catalog, plan_ir, requirements, scheduler_handoff, taskgraph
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
        if not release:
            quant = staged_quant(inputs['model'])
    model_meta, wave_model_id = _resolve_wave_model_meta(
        inputs,
        spec=spec,
        fresh_identity=fresh.identity if measured else None,
    )
    routing_env = dict(os.environ)
    frozen_routing = _apply_campaign_model_routing(
        routing_env,
        spec=spec,
        model_snapshot=spec.get('model_snapshot'),
        fresh=measured,
        release=bool(release),
    )
    _scoped_routing_keys = (
        'FACTORY_PINNED_PROVIDER',
        'FACTORY_BRIDGE_FAILOVER',
        *_ALL_MODEL_ENV_KEYS,
        *_ALL_URL_ENV_KEYS,
        *(k for _u, k, kf in _URL_ROLE_KEY_PAIRS for k in (k, kf)),
        'FACTORY_REVIEW_AUTH_ORIGIN',
    )
    routing_env_updates = {
        key: routing_env.get(key)
        for key in _scoped_routing_keys
        if key in routing_env or key in os.environ
    }
    write_json(directory / 'model-routing.json', frozen_routing)
    gpus = _gpu_ids()
    check_isolation()
    try:
        with gpu_locks(gpus):
            pass  # Check provisioning before invoking any model.
    except GpuLeaseBusy:
        pass  # The dispatcher waits for the complete pair after source custody.
    if os.environ.get('FACTORY_GPU_LOCK_DIR'):
        bluezone_wave_dispatch.preflight(directory, gpus)
    if measured:
        revision = fresh.identity['seed']['commit']
    else:
        profile_bytes = inputs['profile'].read_bytes()
        profile = json.loads(profile_bytes)
        if not isinstance(profile, dict):
            raise ValueError('Bluezone CUDA profile must be a JSON object')
        timings(profile)
        on_stage('source')
        revision = _source_revision(spec, directory)
        on_stage('setup')
    shape = parse_dimension_shape(spec['dimension_shape'])
    count = spec['deliveries_per_run']
    managed = not (release or measured)
    attachment_manifest = attachments.validate_manifest(spec.get('attachments')) if spec.get('attachments') else []
    if attachment_manifest and not managed:
        raise ValueError('Campaign attachments are supported on managed Bluezone waves only')
    resolved_attachments = (
        attachments.resolve_campaign_attachment_files(directory.parent, spec['campaign_id'], attachment_manifest)
        if attachment_manifest else []
    )
    if resolved_attachments:
        import uuid as _uuid
        raw_attempt = str(spec.get('attempt_id') or '').strip()
        snap_key = re.sub(r'[^A-Za-z0-9_.-]', '_', raw_attempt)[:80] if raw_attempt else _uuid.uuid4().hex
        resolved_attachments = _materialize_private_attempt_snapshots(
            resolved_attachments,
            directory / '.attempt-attachments' / snap_key,
        )
    published_attachments: list[dict] = []
    doc_citations: list[dict] = []
    fast_screen = managed and os.environ.get('FACTORY_BLUEZONE_FAST_SCREEN') == '1'
    if spec.get('bluezone_resident') is not None and type(spec.get('bluezone_resident')) is not bool:
        raise ValueError('bluezone_resident must be a bool')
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
        target_spec = resolve_target_spec(BLUEZONE, ontology, model_id=wave_model_id, quant=quant)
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
    if measured:
        on_stage('lab')
        agent_profile = await asyncio.to_thread(fresh_bluezone.qualify, directory, fresh, gpus, vram_limit,
                                                attempt_id=spec.get('attempt_id'))
        on_stage('setup')
        profile_bytes = (json.dumps(agent_profile, indent=2, allow_nan=False) + '\n').encode()
        profile_doc.write_bytes(b'# Paired Bluezone decode profile\n\n' + profile_bytes)
        profile_bytes = profile_doc.read_bytes()
    else:
        agent_profile = {key: value for key, value in profile.items() if key != 'command'}
        profile_doc.write_text('# CUDA operation profile\n\n' + json.dumps(agent_profile, indent=2) + '\n',
                               encoding='utf-8')
        if managed:
            profile_bytes = profile_doc.read_bytes()
    provenance = []
    scheduler_stores: list[tuple[Path, str, dict]] = []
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
        else 'Inspect CUDA timings per token: ' + json.dumps(profile.get('top_ops', [])[:10], separators=(',', ':'))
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
    )
    if managed:
        request_sha = hashlib.sha256(encoded(dict(
            request=spec, profile_sha256=hashlib.sha256(profile_bytes).hexdigest(), enrollment=enrollment,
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
                doc_specs = [{'id': 'cuda-op-profile', 'path': str(profile_doc), 'role': 'benchmark_spec'}]
                for row in resolved_attachments:
                    att = row['entry']
                    doc_spec = {'id': att['id'], 'path': str(row['path']), 'role': att['role']}
                    if att.get('note'):
                        doc_spec['note'] = att['note']
                    doc_specs.append(doc_spec)
                with _scoped_env(routing_env_updates):
                    status = await intent_compiler.compile_intent(
                        grounding, intent_dir, target=target_id, ontology_dir=ontology,
                        docs=doc_specs,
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
            if attachment_manifest:
                _verify_contract_attachments(contract, attachment_manifest)
            for cite in requirements.document_citations_info(contract):
                if cite not in doc_citations:
                    doc_citations.append(cite)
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
        if measured and handoff.get('source_contract_digest') != batch['contract_sha256']:
            raise ValueError('Bluezone Scheduler admitted a different Intent contract')
        probe = Controller(home)
        try:
            task = probe.store.get_task(task_id)
        finally:
            probe.store.close()
        _bind_batch_contract_digests(batch, handoff, task, raw_contract, release=bool(release), measured=bool(measured))
        if measured:
            batch.update(task_id=task_id, run_id=handoff['run_id'], admitted=[], source_custody=[])
            write_json(batch_path, batch)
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
            _publish_cuda_profile(ctrl.store, task, agent_profile, profile_bytes, managed=managed, measured=measured)
            if resolved_attachments:
                published_attachments = _publish_campaign_attachments(ctrl.store, task_id, resolved_attachments)
            wave_context = {}
            if model_fully_resident is not None:
                wave_context['model_fully_resident'] = model_fully_resident
            if parent_tok_s is not None:
                wave_context['parent_tok_s'] = parent_tok_s
            if wave_model_id:
                wave_context['model_id'] = wave_model_id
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
            scheduler_stores.append((home, task_id, dict(batch)))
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
        'pipeline': provenance, 'profile_sha256': hashlib.sha256(profile_bytes).hexdigest(),
    }
    if 'attempt_id' in spec:
        handoff['attempt_id'] = spec['attempt_id']
    if published_attachments:
        handoff['attachments'] = published_attachments
    if doc_citations:
        handoff['doc_citations'] = doc_citations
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

    release_digest = scope.get('release_digest') if release and isinstance(scope, dict) else None
    try:
        handoff, board, contenders, dispatch = await asyncio.to_thread(
            bluezone_wave_dispatch.dispatch_wave, directory, inputs, gpus, deliveries, handoff,
            release=release, fresh=fresh.identity if measured else None, retry_collection=True, on_stage=on_stage,
        )
    except bluezone_wave_dispatch.WaveMeasurementError as exc:
        if getattr(exc, 'receipt', None) and scheduler_stores:
            _persist_scheduler_dispatch_receipts(
                scheduler_stores, directory, exc.receipt,
                attempt_id=spec.get('attempt_id'), release_digest=release_digest,
            )
        if managed and not measured:
            _update_cc_scorecard(directory, spec, deliveries, exc.board['results'], diagnostic=True, board=exc.board)
        if measured and unsettled:
            raise RuntimeError(unsettled) from exc
        raise
    if scheduler_stores:
        _persist_scheduler_dispatch_receipts(
            scheduler_stores, directory, dispatch,
            attempt_id=spec.get('attempt_id'), release_digest=release_digest,
        )
    completion = dict(status='completed', wave_id=directory.name, intent_id=provenance[0]['intent_id'],
                      lab_dispatch=dispatch, report_sha256=dispatch['report_sha256'])
    if published_attachments:
        completion['attachments'] = published_attachments
    if doc_citations:
        completion['doc_citations'] = doc_citations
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
            _update_cc_scorecard(directory, spec, deliveries, board['results'],
                                 diagnostic=True, handoff=handoff, board=board)
        raise
    winner = ranked[0]
    contender = next(row for row in contenders if row['id'] == winner['id'])
    source = contender['source']
    commit = await asyncio.to_thread(_retain_winner_source, directory, contender)
    write_json(directory / 'intent.json', {'objective': spec['prompt'], 'dimension_shape': shape})
    _ensure_wave_cdr_report(directory, prediction_spec, shape, deliveries, board)
    if managed:
        _update_cc_scorecard(directory, spec, deliveries, board['results'],
                             certified=True, handoff=handoff, board=board)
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

    def on_stage(name, run_id=None):
        nonlocal stage
        stage = name
        if 'attempt_id' in identity:
            # A later batch can be planning while earlier Factory directories still exist.
            write_json(output.parent / 'wave-stage.json', dict(identity, stage=stage, run_id=run_id))

    try:
        spec = read_object(request)
        identity = {key: spec[key] for key in ('wave_id', 'campaign_id', 'iteration', 'attempt_id') if key in spec}
        result = asyncio.run(execute_wave(spec, output.parent, on_stage=on_stage))
    except GateError as exc:
        write_json(output, dict(identity, status='failed', finished_at=time.time(), release_error=exc.reason))
        return 1
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        failure = attempts.failure_details(str(exc), stage=stage, exit_code=getattr(exc, 'returncode', None))
        if stage in ('planner', 'intent') and stage == failure['stage']:
            evidence = stage_evidence(output.parent)
            if evidence.get('stage') == stage and 'stage_status' in evidence:
                failure.update(evidence)
        failure['error'] = failure.pop('reason')
        write_json(output, dict(identity, status='failed', finished_at=time.time(), **failure))
        return 1
    if result['status'] == 'failed':
        write_json(output, dict(result, **identity, finished_at=time.time()))
        return 1
    write_json(output, dict(result, **identity))
    return 0


if __name__ == '__main__':
    sys.exit(main())
