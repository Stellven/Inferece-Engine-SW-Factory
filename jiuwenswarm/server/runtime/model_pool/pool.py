"""Multi-provider CLI model pool combining Codex CLI and Gemini CLI under one control plane.

Codex CLI remains intact and first-class; Gemini CLI is added alongside it in the
same pool so operators can authenticate either or both providers from Cockpit Settings,
route requests by model family (``gpt-*`` -> Codex, ``gemini-*`` -> Gemini, ``pool/auto`` ->
active default), and optionally fail over on quota exhaustion.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from jiuwenswarm.factory import redact
from jiuwenswarm.server.runtime.codex_subscription.service import SubscriptionService as CodexSubscriptionService
from jiuwenswarm.server.runtime.codex_subscription.transport import CodexError
from jiuwenswarm.server.runtime.gemini_subscription import (
    DEFAULT_GEMINI_MODELS,
    GEMINI_AUTH_HOSTS,
    GeminiCliError,
    GeminiSubscriptionService,
    safe_gemini_auth_url,
    safe_oauth_url,
    validate_model_id,
    write_private_file_atomic,
)
from .agy_tunnel import (
    AGY_MODEL_IDS,
    AgyErrorCode,
    AgyTunnelConfig,
    AgyTunnelError,
    AgyTunnelService,
    is_agy_model,
)

CODEX_AUTH_HOSTS: frozenset[str] = frozenset({'auth.openai.com', 'auth0.openai.com', 'auth.chatgpt.com'})
ALLOWED_OAUTH_HOSTS: frozenset[str] = CODEX_AUTH_HOSTS | GEMINI_AUTH_HOSTS
SUPPORTED_PROVIDERS: tuple[str, ...] = ('codex', 'gemini')
ALL_SUPPORTED_PROVIDERS: tuple[str, ...] = ('codex', 'gemini', 'agy')
DEFAULT_CODEX_MODELS: tuple[str, ...] = ('gpt-6.2-sol', 'gpt-5.4', 'gpt-5.3-codex')

DEFAULT_ROUTING: dict[str, Any] = {
    'default_provider': 'codex',
    'default_model': 'gpt-6.2-sol',
    'failover_enabled': False,
    'role_models': {},
    'gemini_models': list(DEFAULT_GEMINI_MODELS),
    'codex_models': list(DEFAULT_CODEX_MODELS),
}

_ROLE_KEYS: frozenset[str] = frozenset({'intent', 'planner', 'scheduler', 'actor', 'reviewer'})


def safe_provider_auth_url(provider: str, url: object) -> str | None:
    if provider == 'gemini':
        return safe_gemini_auth_url(url)
    if provider == 'codex':
        return safe_oauth_url(url, CODEX_AUTH_HOSTS)
    return safe_oauth_url(
        url,
        ALLOWED_OAUTH_HOSTS,
        path_prefixes={'accounts.google.com': '/o/oauth2/'},
    )


def default_pool_root() -> Path:
    explicit = (os.environ.get('FACTORY_MODEL_POOL_ROOT') or '').strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    return (Path.home() / '.jiuwenswarm' / 'model-pool').resolve()


def _default_codex_profile_dir(pool_root: Path) -> Path:
    for env_key in ('FACTORY_CODEX_PROFILE_DIR', 'JIUWENSWARM_CODEX_PROFILE_DIR'):
        raw = (os.environ.get(env_key) or '').strip()
        if raw:
            return Path(raw).expanduser().resolve()
    # Reuse Bluezone production studio-model profile if present on disk.
    bluezone_profile = Path.home() / '.local' / 'share' / 'rsidemo' / 'operations' / 'studio-model' / 'profile'
    if bluezone_profile.is_dir():
        return bluezone_profile.resolve()
    return (pool_root / 'codex-profile').resolve()


def _find_codex_binary() -> str | None:
    for raw in (os.environ.get('FACTORY_CODEX_BIN'), shutil.which('codex')):
        if raw and Path(raw).expanduser().is_file():
            return str(Path(raw).expanduser())
    candidate = Path.home() / '.local' / 'bin' / 'codex'
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    try:
        from importlib.metadata import distribution
        distribution('openai-codex-cli-bin')
        return 'openai-codex-cli-bin'
    except Exception:
        return None


def _probe_codex_version(binary: str | None) -> str | None:
    if not binary:
        return None
    if binary == 'openai-codex-cli-bin':
        try:
            from importlib.metadata import version
            return version('openai-codex-cli-bin')
        except Exception:
            return None
    try:
        proc = subprocess.run([binary, '--version'], capture_output=True, text=True, timeout=3, check=False)
        lines = (proc.stdout or proc.stderr or '').strip().splitlines()
        return lines[0].strip()[:64] if lines else None
    except (OSError, subprocess.SubprocessError):
        return None


def infer_provider_for_model(model: str, *, default_provider: str = 'codex', agy_enabled: bool = False) -> str:
    """Route a requested model ID to its owning CLI provider."""
    low = (model or '').strip().lower()
    if not low or low in {'pool/auto', 'auto'}:
        return default_provider if default_provider in ALL_SUPPORTED_PROVIDERS else 'codex'
    if low.startswith('agy/'):
        return 'agy'
    if agy_enabled and low in AGY_MODEL_IDS:
        return 'agy'
    if low.startswith(('gemini/', 'gemini-', 'models/gemini', 'auto-gemini')):
        return 'gemini'
    if low.startswith('codex/'):
        return 'codex'
    if low.startswith(('gpt-', 'o1', 'o3', 'o4', 'codex')):
        return 'codex'
    return default_provider if default_provider in ALL_SUPPORTED_PROVIDERS else 'codex'


def is_known_pool_model(model: str) -> bool:
    """Return True only when ``model`` belongs to the Codex/Gemini/Agy model pool."""
    low = (model or '').strip().lower()
    if not low:
        return False
    if low in {'pool/auto', 'auto'}:
        return True
    return low.startswith((
        'agy/',
        'gemini/',
        'gemini-',
        'models/gemini',
        'auto-gemini',
        'codex/',
        'codex',
        'gpt-',
        'o1',
        'o3',
        'o4',
    ))


def _validate_routing_consistency(
    default_provider: str,
    default_model: str,
    *,
    agy_enabled: bool,
) -> str:
    """Reject contradictory ``default_provider`` vs explicit/family-owned ``default_model`` before prefix stripping."""
    prov = (default_provider or '').strip().lower()
    if prov not in ALL_SUPPORTED_PROVIDERS:
        raise ValueError(f'Unsupported default_provider {default_provider!r}; expected one of {ALL_SUPPORTED_PROVIDERS}.')
    raw_model = (default_model or '').strip()
    if not raw_model:
        raise ValueError('default_model must be a non-empty model identifier.')
    low = raw_model.lower()
    if low.startswith('agy/'):
        inferred = 'agy'
    elif low.startswith(('gemini/', 'models/gemini', 'auto-gemini')):
        inferred = 'gemini'
    elif low.startswith('codex/'):
        inferred = 'codex'
    elif low in AGY_MODEL_IDS and (agy_enabled or prov == 'agy'):
        inferred = 'agy'
    else:
        inferred = infer_provider_for_model(raw_model, default_provider=prov, agy_enabled=agy_enabled)
    if inferred != prov:
        raise ValueError(
            f'Contradictory routing configuration: default_provider={prov!r} conflicts with default_model={raw_model!r} (provider {inferred!r}).'
        )
    return inferred


def strip_provider_prefix(model: str) -> str:
    raw = (model or '').strip()
    for prefix in ('agy/', 'gemini/', 'codex/', 'models/'):
        if raw.lower().startswith(prefix):
            return raw[len(prefix):]
    return raw


def _build_env_agy_service() -> AgyTunnelService | None:
    relay_url = (os.environ.get('FACTORY_AGY_RELAY_URL') or '').strip()
    token_file = (os.environ.get('FACTORY_AGY_RELAY_TOKEN_FILE') or '').strip()
    if not relay_url or not token_file:
        return None
    return AgyTunnelService(AgyTunnelConfig(base_url=relay_url, token_file=Path(token_file).expanduser()))


class ModelPoolService:
    """Coordinates Codex CLI, Gemini CLI, and optional local Agy relay providers."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        codex_service: Any = None,
        gemini_service: GeminiSubscriptionService | None = None,
        agy_service: AgyTunnelService | None = None,
        codex_profile_dir: Path | None = None,
        gemini_profile_dir: Path | None = None,
        bridge_health_url: str | None = None,
    ):
        self.root = (root or default_pool_root()).resolve()
        self.routing_path = self.root / 'routing.json'
        self.codex_profile_dir = (codex_profile_dir or _default_codex_profile_dir(self.root)).resolve()
        self.gemini_profile_dir = (gemini_profile_dir or (self.root / 'gemini-profile')).resolve()
        self._codex_service = codex_service
        self._gemini_service = gemini_service or GeminiSubscriptionService(self.gemini_profile_dir)
        self._agy_service = agy_service if agy_service is not None else _build_env_agy_service()
        self._active_providers: tuple[str, ...] = ALL_SUPPORTED_PROVIDERS if self._agy_service is not None else SUPPORTED_PROVIDERS
        self._bridge_health_url = (
            bridge_health_url
            or self._derive_bridge_health_url()
        )
        self._codex_quota_status: str = 'unknown'
        self._codex_last_error: str | None = None
        self._provider_cooldown_until: dict[str, float] = {'codex': 0.0, 'gemini': 0.0, 'agy': 0.0}

    @staticmethod
    def _quota_cooldown_s() -> float:
        raw = (os.environ.get('FACTORY_POOL_QUOTA_COOLDOWN_S') or '').strip()
        if raw:
            try:
                return max(0.0, float(raw))
            except ValueError:
                pass
        return 300.0

    def _cooldown_remaining_s(self, provider: str) -> int:
        until = self._provider_cooldown_until.get(provider, 0.0)
        rem = until - time.monotonic()
        return max(0, int(round(rem))) if rem > 0 else 0

    def _mark_cooldown(self, provider: str) -> None:
        cd = self._quota_cooldown_s()
        if cd > 0:
            self._provider_cooldown_until[provider] = time.monotonic() + cd

    def _clear_cooldown(self, provider: str) -> None:
        self._provider_cooldown_until[provider] = 0.0

    @staticmethod
    def _derive_bridge_health_url() -> str | None:
        raw = (
            os.environ.get('FACTORY_MODEL_POOL_OPENAI_BASE_URL')
            or os.environ.get('FACTORY_AGENT_OPENAI_BASE_URL')
            or os.environ.get('FACTORY_REVIEW_OPENAI_BASE_URL')
            or ''
        ).strip()
        if not raw:
            return None
        parsed = urlsplit(raw)
        if parsed.scheme in {'http', 'https'} and parsed.netloc:
            return f'{parsed.scheme}://{parsed.netloc}/healthz'
        return None

    def _get_codex_service(self) -> Any:
        if self._codex_service is None:
            self._codex_service = CodexSubscriptionService(self.codex_profile_dir)
        return self._codex_service

    def load_routing(self) -> dict[str, Any]:
        data = dict(DEFAULT_ROUTING)
        if (os.environ.get('FACTORY_BRIDGE_FAILOVER') or '').strip().lower() in {'1', 'true', 'yes'}:
            data['failover_enabled'] = True
        data['role_models'] = {}
        data['gemini_models'] = list(self._gemini_service.models_list())
        data['gemini_models'] = [m['id'] for m in data['gemini_models']]
        data['codex_models'] = list(DEFAULT_CODEX_MODELS)
        if self._agy_service is not None:
            data['agy_models'] = [str(m['id']) for m in self._agy_service.models_list()]
        env_pin = (os.environ.get('FACTORY_PINNED_PROVIDER') or '').strip().lower()
        if env_pin:
            if env_pin not in ALL_SUPPORTED_PROVIDERS:
                raise ValueError(f'Unsupported FACTORY_PINNED_PROVIDER: {env_pin!r}')
            data['pinned_provider'] = env_pin
        env_model = (
            os.environ.get('FACTORY_AGENT_MODEL')
            or os.environ.get('FACTORY_PLANNER_MODEL')
            or os.environ.get('FACTORY_REVIEW_MODEL')
            or ''
        ).strip()
        if env_model and is_known_pool_model(env_model):
            data['default_model'] = env_model
            data['default_provider'] = infer_provider_for_model(
                env_model,
                default_provider='codex',
                agy_enabled=(self._agy_service is not None),
            )
            if data['default_provider'] == 'codex' and env_model not in data['codex_models']:
                data['codex_models'].insert(0, env_model)
            elif data['default_provider'] == 'gemini' and env_model not in data['gemini_models']:
                data['gemini_models'].insert(0, env_model)
            elif data['default_provider'] == 'agy' and 'agy_models' in data and env_model not in data['agy_models']:
                data['agy_models'].insert(0, env_model)

        saved: dict[str, Any] | None = None
        if self.routing_path.is_file() and not self.routing_path.is_symlink():
            try:
                loaded = json.loads(self.routing_path.read_text(encoding='utf-8'))
                if isinstance(loaded, dict):
                    saved = loaded
            except (OSError, ValueError):
                saved = None
        if isinstance(saved, dict):
            if 'default_provider' in saved and saved.get('default_provider') is not None:
                raw_prov = str(saved.get('default_provider') or '').strip().lower()
                if raw_prov not in ALL_SUPPORTED_PROVIDERS:
                    raise ValueError(f'Unsupported default_provider in routing.json: {raw_prov!r}')
                data['default_provider'] = raw_prov
            if 'pinned_provider' in saved and saved.get('pinned_provider') is not None:
                raw_pin = str(saved.get('pinned_provider') or '').strip().lower()
                if raw_pin:
                    if raw_pin not in ALL_SUPPORTED_PROVIDERS:
                        raise ValueError(f'Unsupported pinned_provider in routing.json: {raw_pin!r}')
                    if env_pin and raw_pin != env_pin:
                        raise ValueError('Conflicting pinned_provider between environment and routing.json')
                    data['pinned_provider'] = raw_pin
            raw_default = saved.get('default_model')
            if isinstance(raw_default, str):
                try:
                    data['default_model'] = validate_model_id(raw_default)
                except ValueError:
                    pass
            if isinstance(saved.get('failover_enabled'), bool):
                data['failover_enabled'] = saved['failover_enabled']
            if isinstance(saved.get('role_models'), dict):
                valid_roles: dict[str, str] = {}
                for k, v in saved['role_models'].items():
                    if str(k) not in _ROLE_KEYS or not isinstance(v, str):
                        continue
                    try:
                        valid_roles[str(k)] = validate_model_id(v)
                    except ValueError:
                        continue
                data['role_models'] = valid_roles
            for key in ('gemini_models', 'codex_models', 'agy_models'):
                raw_list = saved.get(key)
                if isinstance(raw_list, list):
                    cleaned: list[str] = []
                    for x in raw_list:
                        if not isinstance(x, str):
                            continue
                        try:
                            cleaned.append(validate_model_id(x))
                        except ValueError:
                            continue
                    if cleaned:
                        data[key] = list(dict.fromkeys(cleaned))
        _validate_routing_consistency(
            data['default_provider'],
            data['default_model'],
            agy_enabled=(self._agy_service is not None),
        )
        return data

    def save_routing(self, payload: dict[str, Any]) -> dict[str, Any]:
        current = self.load_routing()
        if not isinstance(payload, dict):
            raise ValueError('Routing payload must be a JSON object.')
        if 'default_provider' in payload:
            prov = str(payload.get('default_provider') or '').strip().lower()
            if prov not in ALL_SUPPORTED_PROVIDERS:
                raise ValueError(f'Unsupported default_provider {prov!r}; expected one of {ALL_SUPPORTED_PROVIDERS}.')
            current['default_provider'] = prov
        if 'pinned_provider' in payload:
            raw_pin = payload.get('pinned_provider')
            if raw_pin is None or (isinstance(raw_pin, str) and not raw_pin.strip()):
                current.pop('pinned_provider', None)
            else:
                pin = str(raw_pin).strip().lower()
                if pin not in ALL_SUPPORTED_PROVIDERS:
                    raise ValueError(f'Unsupported pinned_provider {pin!r}; expected one of {ALL_SUPPORTED_PROVIDERS}.')
                current['pinned_provider'] = pin
        if 'default_model' in payload:
            raw_model = payload.get('default_model')
            if not isinstance(raw_model, str):
                raise ValueError('default_model must be a non-empty model identifier without whitespace.')
            model = validate_model_id(raw_model)
            current['default_model'] = model
            if 'default_provider' not in payload:
                current['default_provider'] = infer_provider_for_model(
                    model,
                    default_provider=current['default_provider'],
                    agy_enabled=(self._agy_service is not None),
                )
        if 'failover_enabled' in payload:
            current['failover_enabled'] = bool(payload.get('failover_enabled'))
        if 'role_models' in payload:
            rm = payload.get('role_models')
            if not isinstance(rm, dict):
                raise ValueError('role_models must be an object mapping role -> model id.')
            cleaned_roles: dict[str, str] = {}
            for role, model_id in rm.items():
                rkey = str(role).strip().lower()
                if rkey not in _ROLE_KEYS:
                    raise ValueError(f'Unsupported role {role!r}; expected one of {sorted(_ROLE_KEYS)}.')
                if model_id is None or (isinstance(model_id, str) and model_id == ''):
                    continue
                if not isinstance(model_id, str):
                    raise ValueError(f'Invalid model identifier for role {rkey}.')
                try:
                    mval = validate_model_id(model_id)
                except ValueError as exc:
                    raise ValueError(f'Invalid model identifier for role {rkey}.') from exc
                cleaned_roles[rkey] = mval
            current['role_models'] = cleaned_roles
        for key in ('gemini_models', 'codex_models', 'agy_models'):
            if key in payload:
                raw_list = payload.get(key)
                if not isinstance(raw_list, list) or not raw_list:
                    raise ValueError(f'{key} must be a non-empty list of model identifiers.')
                cleaned: list[str] = []
                for item in raw_list:
                    cleaned.append(validate_model_id(item))
                if not cleaned:
                    raise ValueError(f'{key} must contain at least one valid model identifier.')
                current[key] = list(dict.fromkeys(cleaned))

        _validate_routing_consistency(
            current['default_provider'],
            current['default_model'],
            agy_enabled=(self._agy_service is not None),
        )
        if self.root.is_symlink() or self.routing_path.is_symlink():
            raise ValueError('Unsafe routing path.')
        existing_saved: dict[str, Any] = {}
        if self.routing_path.is_file() and not self.routing_path.is_symlink():
            try:
                raw_saved = json.loads(self.routing_path.read_text(encoding='utf-8'))
                if isinstance(raw_saved, dict):
                    existing_saved = raw_saved
            except (OSError, ValueError):
                existing_saved = {}
        to_persist: dict[str, Any] = {
            'default_provider': current['default_provider'],
            'default_model': current['default_model'],
            'failover_enabled': current['failover_enabled'],
            'role_models': current['role_models'],
        }
        if 'pinned_provider' in payload:
            if 'pinned_provider' in current:
                to_persist['pinned_provider'] = current['pinned_provider']
        elif existing_saved.get('pinned_provider') in ALL_SUPPORTED_PROVIDERS:
            to_persist['pinned_provider'] = existing_saved['pinned_provider']
        for key in ('gemini_models', 'codex_models', 'agy_models'):
            if key in payload or key in existing_saved:
                if key in current:
                    to_persist[key] = current[key]
        write_private_file_atomic(
            self.routing_path,
            json.dumps(to_persist, indent=2),
            file_mode=0o600,
            dir_mode=0o700,
        )
        return current

    async def _probe_bridge_health(self) -> dict[str, Any] | None:
        if not self._bridge_health_url:
            return None
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                resp = await client.get(self._bridge_health_url)
                if resp.status_code == 200:
                    body = resp.json()
                    if isinstance(body, dict):
                        return body
        except Exception:
            return None
        return None

    async def _codex_status(self, routing: dict[str, Any]) -> dict[str, Any]:
        binary = await asyncio.to_thread(_find_codex_binary)
        version_str = await asyncio.to_thread(_probe_codex_version, binary)
        models = list(routing.get('codex_models') or DEFAULT_CODEX_MODELS)

        if self._codex_service is not None:
            try:
                raw = await self._codex_service.status()
                state = str(raw.get('state') or 'signed_out')
                logged_in = state == 'ready'
                plan = raw.get('plan')
                return {
                    'provider': 'codex',
                    'display_name': 'Codex CLI (OpenAI / ChatGPT)',
                    'enabled': bool(raw.get('enabled', True)),
                    'installed': True,
                    'cli_version': version_str,
                    'state': state,
                    'auth_mode': 'oauth' if logged_in else 'none',
                    'auth_source': 'codex_subscription' if logged_in else 'none',
                    'logged_in': logged_in,
                    'account_hint': f'ChatGPT ({plan})' if logged_in and plan else ('ChatGPT Subscription' if logged_in else None),
                    'key_hint': None,
                    'login_attempt_id': raw.get('login_attempt_id'),
                    'auth_url': safe_provider_auth_url('codex', raw.get('auth_url')),
                    'user_code': raw.get('user_code'),
                    'error': raw.get('error') or self._codex_last_error,
                    'quota_status': self._codex_quota_status,
                    'cooldown_remaining_s': self._cooldown_remaining_s('codex'),
                    'models': models,
                    'owned_by_bridge': False,
                }
            except CodexError as exc:
                if str(exc) != 'PROFILE_IN_USE':
                    return {
                        'provider': 'codex',
                        'display_name': 'Codex CLI (OpenAI / ChatGPT)',
                        'enabled': True,
                        'installed': binary is not None,
                        'cli_version': version_str,
                        'state': 'unavailable',
                        'auth_mode': 'none',
                        'auth_source': 'none',
                        'logged_in': False,
                        'account_hint': None,
                        'key_hint': None,
                        'login_attempt_id': None,
                        'auth_url': None,
                        'user_code': None,
                        'error': str(exc),
                        'quota_status': self._codex_quota_status,
                        'models': models,
                        'owned_by_bridge': False,
                    }

        # Non-intrusive inspection when no injected service is bound (avoids taking app-server.lock
        # away from a live factory-studio-model.service holding the profile).
        bridge_health = await self._probe_bridge_health()
        auth_files = (
            self.codex_profile_dir / 'codex-home' / 'auth.json',
            Path.home() / '.codex' / 'auth.json',
        )
        has_auth = any(p.is_file() for p in auth_files)
        bridge_ready = bool(bridge_health and bridge_health.get('status') in {'ready', 'ok'})
        installed = binary is not None or bridge_ready
        logged_in = has_auth or bridge_ready
        state = 'cli_missing' if not installed else ('ready' if logged_in else 'signed_out')
        bridge_model = str(bridge_health.get('model') or '').strip() if bridge_health else ''
        if bridge_model and is_known_pool_model(bridge_model) and infer_provider_for_model(bridge_model) == 'codex' and bridge_model not in models:
            models.insert(0, bridge_model)

        return {
            'provider': 'codex',
            'display_name': 'Codex CLI (OpenAI / ChatGPT)',
            'enabled': True,
            'installed': installed,
            'cli_version': version_str,
            'state': state,
            'auth_mode': 'oauth' if logged_in else 'none',
            'auth_source': 'bridge_profile' if bridge_ready else ('codex_auth_file' if has_auth else 'none'),
            'logged_in': logged_in,
            'account_hint': 'ChatGPT Subscription (Active Bridge)' if bridge_ready else ('ChatGPT Subscription' if has_auth else None),
            'key_hint': None,
            'login_attempt_id': None,
            'auth_url': None,
            'user_code': None,
            'error': self._codex_last_error,
            'quota_status': self._codex_quota_status,
            'cooldown_remaining_s': self._cooldown_remaining_s('codex'),
            'models': models,
            'owned_by_bridge': bridge_ready,
        }

    async def snapshot(self) -> dict[str, Any]:
        routing = self.load_routing()
        if self._agy_service is not None:
            codex_st, gemini_st, agy_st = await asyncio.gather(
                self._codex_status(routing),
                self._gemini_service.status(),
                self._agy_service.status(),
            )
            agy_models = list(routing.get('agy_models') or agy_st.get('models') or sorted(AGY_MODEL_IDS))
            agy_st['models'] = agy_models
            agy_st['cooldown_remaining_s'] = self._cooldown_remaining_s('agy')
        else:
            codex_st, gemini_st = await asyncio.gather(
                self._codex_status(routing),
                self._gemini_service.status(),
            )
            agy_st = None
        gemini_models = list(routing.get('gemini_models') or gemini_st.get('models') or DEFAULT_GEMINI_MODELS)
        gemini_st['models'] = gemini_models
        gemini_st['cooldown_remaining_s'] = self._cooldown_remaining_s('gemini')

        provider_rows: list[tuple[str, dict[str, Any]]] = [('codex', codex_st), ('gemini', gemini_st)]
        if agy_st is not None:
            provider_rows.append(('agy', agy_st))

        merged_models: list[dict[str, Any]] = []
        seen: set[str] = set()
        for provider_id, st in provider_rows:
            for mid in st.get('models') or []:
                if mid in seen:
                    continue
                seen.add(mid)
                merged_models.append({
                    'id': mid,
                    'provider': provider_id,
                    'ready': st['state'] == 'ready',
                    'state': st['state'],
                })

        ready_count = sum(1 for _, st in provider_rows if st['state'] == 'ready')
        return {
            'schema': 'factory.model-pool/1',
            'providers': dict(provider_rows),
            'models': merged_models,
            'routing': routing,
            'summary': {
                'ready_count': ready_count,
                'total_count': len(provider_rows),
                'active_default_provider': routing['default_provider'],
                'active_default_model': routing['default_model'],
                'failover_enabled': bool(routing['failover_enabled']),
            },
        }

    def _validate_provider(self, provider: str) -> str:
        key = (provider or '').strip().lower()
        if key not in self._active_providers:
            raise ValueError(f'Unknown model provider {provider!r}; expected one of {self._active_providers}.')
        return key

    async def login(self, provider: str) -> dict[str, Any]:
        key = self._validate_provider(provider)
        if key == 'agy':
            raise ValueError('Local agy authentication is managed on Windows via agy.exe login; never store Google OAuth credentials on Bluezone.')
        if key == 'gemini':
            st = await self._gemini_service.login()
            return {'ok': True, 'provider': 'gemini', 'status': st}
        svc = self._get_codex_service()
        raw = await svc.login()
        return {
            'ok': True,
            'provider': 'codex',
            'status': {
                'provider': 'codex',
                'state': raw.get('state', 'signing_in'),
                'login_attempt_id': raw.get('login_attempt_id'),
                'auth_url': safe_provider_auth_url('codex', raw.get('auth_url')),
                'user_code': raw.get('user_code'),
                'error': raw.get('error'),
            },
        }

    async def complete_login(self, provider: str, code_or_url: str, login_attempt_id: str | None = None) -> dict[str, Any]:
        key = self._validate_provider(provider)
        if key != 'gemini':
            raise ValueError('Manual authorization-code completion is only required for headless Gemini OAuth.')
        st = await self._gemini_service.complete_login(code_or_url, login_attempt_id=login_attempt_id)
        return {'ok': True, 'provider': 'gemini', 'status': st}

    async def cancel_login(self, provider: str, login_attempt_id: str | None = None) -> dict[str, Any]:
        key = self._validate_provider(provider)
        if key == 'agy':
            raise ValueError('Local agy authentication is managed on Windows via agy.exe login; never store Google OAuth credentials on Bluezone.')
        if key == 'gemini':
            st = await self._gemini_service.cancel_login(login_attempt_id=login_attempt_id)
            return {'ok': True, 'provider': 'gemini', 'status': st}
        svc = self._get_codex_service()
        raw = await svc.cancel_login(login_attempt_id)
        return {'ok': True, 'provider': 'codex', 'status': raw}

    async def logout(self, provider: str) -> dict[str, Any]:
        key = self._validate_provider(provider)
        if key == 'agy':
            raise ValueError('Local agy authentication is managed on Windows via agy.exe login; never store Google OAuth credentials on Bluezone.')
        if key == 'gemini':
            st = await self._gemini_service.logout()
            return {'ok': True, 'provider': 'gemini', 'status': st}
        svc = self._get_codex_service()
        raw = await svc.logout()
        return {'ok': True, 'provider': 'codex', 'status': raw}

    async def set_api_key(self, provider: str, api_key: str) -> dict[str, Any]:
        key = self._validate_provider(provider)
        if key != 'gemini':
            raise ValueError('API key authentication is supported for the Gemini CLI provider; Codex and local agy use OAuth sign-in.')
        st = await self._gemini_service.set_api_key(api_key)
        return {'ok': True, 'provider': 'gemini', 'status': st}

    async def test_provider(self, provider: str, model: str | None = None) -> dict[str, Any]:
        key = self._validate_provider(provider)
        routing = self.load_routing()
        if key == 'agy':
            assert self._agy_service is not None
            raw_chosen = (routing.get('agy_models') or sorted(AGY_MODEL_IDS))[0] if model is None else model
            chosen = validate_model_id(raw_chosen)
            res = await self._agy_service.test_connection(model=chosen)
            if res.get('ok'):
                self._clear_cooldown('agy')
            return res
        if key == 'gemini':
            raw_chosen = (routing.get('gemini_models') or list(DEFAULT_GEMINI_MODELS))[0] if model is None else model
            chosen = validate_model_id(raw_chosen)
            res = await self._gemini_service.test_connection(model=chosen)
            if res.get('ok'):
                self._clear_cooldown('gemini')
            return res

        started = time.monotonic()
        raw_chosen = (routing.get('codex_models') or list(DEFAULT_CODEX_MODELS))[0] if model is None else model
        chosen = validate_model_id(raw_chosen)
        codex_st = await self._codex_status(routing)
        if not codex_st['installed']:
            return {
                'ok': False,
                'provider': 'codex',
                'model': chosen,
                'latency_ms': round((time.monotonic() - started) * 1000),
                'auth_mode': codex_st['auth_mode'],
                'error_code': 'CLI_NOT_INSTALLED',
                'detail': 'Codex CLI is not installed on this host.',
                'remediation': 'Install Codex CLI or configure Gemini CLI in Cockpit Settings.',
            }
        if not codex_st['logged_in']:
            return {
                'ok': False,
                'provider': 'codex',
                'model': chosen,
                'latency_ms': round((time.monotonic() - started) * 1000),
                'auth_mode': codex_st['auth_mode'],
                'error_code': 'AUTH_REQUIRED',
                'detail': 'Codex CLI is installed but not signed in.',
                'remediation': 'Click Sign In on the Codex CLI card in Cockpit Settings.',
            }
        if codex_st.get('owned_by_bridge'):
            return {
                'ok': True,
                'provider': 'codex',
                'model': chosen,
                'latency_ms': round((time.monotonic() - started) * 1000),
                'auth_mode': 'oauth',
                'error_code': None,
                'detail': 'Codex CLI is active and serving through the loopback model bridge.',
                'remediation': None,
            }
        try:
            svc = self._get_codex_service()
            reply = await svc.invoke_governed(
                'Reply with the single word OK.',
                model=chosen,
                system='Respond with only the word OK.',
                timeout_s=15.0,
            )
            self._codex_quota_status = 'ok'
            self._codex_last_error = None
            self._clear_cooldown('codex')
            return {
                'ok': True,
                'provider': 'codex',
                'model': chosen,
                'latency_ms': round((time.monotonic() - started) * 1000),
                'auth_mode': 'oauth',
                'reply_preview': str(redact.sanitize(str(reply.get('text') or '')))[:40],
                'error_code': None,
                'detail': 'Codex CLI probe succeeded.',
                'remediation': None,
            }
        except CodexError as exc:
            return {
                'ok': False,
                'provider': 'codex',
                'model': chosen,
                'latency_ms': round((time.monotonic() - started) * 1000),
                'auth_mode': codex_st['auth_mode'],
                'error_code': str(exc),
                'detail': f'Codex CLI probe failed ({exc}).',
                'remediation': 'Re-authenticate Codex CLI or switch default model to Gemini CLI.',
            }

    def resolve_route(self, requested_model: str, *, routing: dict[str, Any] | None = None) -> tuple[str, str]:
        """Resolve ``(provider, effective_model)``, enforcing provider compatibility before prefix stripping."""
        active = self.load_routing() if routing is None else routing
        raw = (requested_model or '').strip()
        if not raw or raw.lower() in {'pool/auto', 'auto'}:
            raw_target = str(active.get('default_model') or '').strip()
            provider = _validate_routing_consistency(
                str(active.get('default_provider') or ''),
                raw_target,
                agy_enabled=(self._agy_service is not None),
            )
            return provider, strip_provider_prefix(raw_target)
        provider = infer_provider_for_model(
            raw,
            default_provider=active['default_provider'],
            agy_enabled=(self._agy_service is not None),
        )
        return provider, strip_provider_prefix(raw)

    def accepted_models(self) -> list[str]:
        routing = self.load_routing()
        models = [
            *routing.get('codex_models', []),
            *routing.get('gemini_models', []),
            *routing.get('agy_models', []),
            routing.get('default_model', ''),
            'pool/auto',
        ]
        valid: list[str] = []
        for m in models:
            if not isinstance(m, str):
                continue
            try:
                valid.append(validate_model_id(m))
            except ValueError:
                continue
        return list(dict.fromkeys(valid))

    async def invoke_governed(
        self,
        prompt: str,
        *,
        model: str,
        system: str = '',
        timeout_s: float = 180.0,
        deny_native_tools: bool = True,
        wire_id: str | None = None,
    ) -> dict[str, Any]:
        """Invoke the routed provider, failing closed when pinned or targeting local ``agy``."""
        routing = self.load_routing()
        raw_model = (model or '').strip()
        raw_effective = str(routing.get('default_model') or '').strip() if (not raw_model or raw_model.lower() in {'pool/auto', 'auto'}) else raw_model
        provider, effective_model = self.resolve_route(model, routing=routing)
        pinned_provider = routing.get('pinned_provider')
        explicit_agy_prefix = raw_effective.lower().startswith('agy/')
        effective_pin = pinned_provider or ('agy' if explicit_agy_prefix else None)

        if effective_pin is not None and provider != effective_pin:
            raise AgyTunnelError(
                AgyErrorCode.MODEL_UNAVAILABLE,
                diagnostic_class='route_pin_mismatch',
                http_status=502,
            )
        if provider == 'agy' and self._agy_service is None:
            raise AgyTunnelError(
                AgyErrorCode.PROVIDER_UNAVAILABLE,
                diagnostic_class='agy_not_configured',
                http_status=503,
            )

        is_pinned = effective_pin is not None or provider == 'agy'
        failover = bool(routing.get('failover_enabled')) and not is_pinned

        async def _call(target_provider: str, target_model: str) -> dict[str, Any]:
            if target_provider == 'agy':
                assert self._agy_service is not None
                options: dict[str, Any] = {
                    'model': target_model,
                    'system': system,
                    'timeout_s': timeout_s,
                    'deny_native_tools': deny_native_tools,
                }
                if wire_id is not None and 'wire_id' in inspect.signature(self._agy_service.invoke_governed).parameters:
                    options['wire_id'] = wire_id
                try:
                    reply = await self._agy_service.invoke_governed(prompt, **options)
                    identity = dict(reply.get('identity') or {})
                    cli_confirmed = identity.get('cli_confirmed_model')
                    if cli_confirmed is not None and cli_confirmed != target_model:
                        raise AgyTunnelError(
                            AgyErrorCode.INVALID_OUTPUT,
                            diagnostic_class='model_identity_mismatch',
                            http_status=502,
                        )
                    self._clear_cooldown('agy')
                    return reply
                except AgyTunnelError as exc:
                    if exc.code == AgyErrorCode.QUOTA_DEPLETED.value:
                        self._mark_cooldown('agy')
                    raise
            if target_provider == 'gemini':
                try:
                    reply = await self._gemini_service.invoke_governed(
                        prompt,
                        model=target_model,
                        system=system,
                        timeout_s=timeout_s,
                        deny_native_tools=deny_native_tools,
                    )
                    self._clear_cooldown('gemini')
                    return reply
                except GeminiCliError as exc:
                    if exc.code == 'QUOTA_DEPLETED':
                        self._mark_cooldown('gemini')
                    raise
            svc = self._get_codex_service()
            try:
                # The built-in Codex governed service enforces tool isolation internally.
                # Match factory_api for adapters declaring the extra switch. Never retry a
                # TypeError after dispatch: the provider may already have accepted the turn.
                options = dict(model=target_model, system=system, timeout_s=timeout_s)
                if 'deny_native_tools' in inspect.signature(svc.invoke_governed).parameters:
                    options['deny_native_tools'] = deny_native_tools
                reply = await svc.invoke_governed(prompt, **options)
                self._codex_quota_status = 'ok'
                self._codex_last_error = None
                self._clear_cooldown('codex')
                return reply
            except CodexError as exc:
                self._codex_last_error = str(exc)
                if str(exc) in {'TURN_FAILED', 'QUOTA_DEPLETED'}:
                    self._codex_quota_status = 'depleted'
                    self._mark_cooldown('codex')
                raise

        backup_provider: str | None = None
        backup_models: Any = None
        if not is_pinned and provider in {'codex', 'gemini'}:
            backup_provider = 'gemini' if provider == 'codex' else 'codex'
            backup_models = routing.get('gemini_models') if backup_provider == 'gemini' else routing.get('codex_models')

        # If failover is enabled and primary is currently in quota cooldown, bypass hammering
        # the depleted backend when the backup provider is healthy and ready.
        if (
            failover
            and backup_provider is not None
            and backup_models
            and self._cooldown_remaining_s(provider) > 0
            and self._cooldown_remaining_s(backup_provider) == 0
        ):
            backup_model = backup_models[0]
            try:
                reply = await _call(backup_provider, backup_model)
                identity = dict(reply.get('identity') or {})
                identity['effective'] = backup_model
                identity['provider'] = backup_provider
                identity['requested'] = model
                identity['failover_from'] = provider
                identity['failover_reason'] = 'cooldown'
                return {**reply, 'identity': identity}
            except (CodexError, GeminiCliError):
                pass  # Fall through to primary attempt if backup is unavailable.

        try:
            reply = await _call(provider, effective_model)
            identity = dict(reply.get('identity') or {})
            identity.setdefault('effective', effective_model)
            identity.setdefault('provider', provider)
            identity['requested'] = model
            return {**reply, 'identity': identity}
        except (CodexError, GeminiCliError) as primary_exc:
            if not failover or backup_provider is None or not backup_models:
                raise
            backup_model = backup_models[0]
            try:
                reply = await _call(backup_provider, backup_model)
            except (CodexError, GeminiCliError):
                raise primary_exc
            identity = dict(reply.get('identity') or {})
            identity['effective'] = backup_model
            identity['provider'] = backup_provider
            identity['requested'] = model
            identity['failover_from'] = provider
            return {**reply, 'identity': identity}


_POOL_SINGLETON: ModelPoolService | None = None


def get_model_pool_service(root: Path | None = None) -> ModelPoolService:
    global _POOL_SINGLETON
    if root is not None:
        return ModelPoolService(root)
    if _POOL_SINGLETON is None:
        _POOL_SINGLETON = ModelPoolService(default_pool_root())
    return _POOL_SINGLETON
