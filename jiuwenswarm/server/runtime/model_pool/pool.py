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

CODEX_AUTH_HOSTS: frozenset[str] = frozenset({'auth.openai.com', 'auth0.openai.com', 'auth.chatgpt.com'})
ALLOWED_OAUTH_HOSTS: frozenset[str] = CODEX_AUTH_HOSTS | GEMINI_AUTH_HOSTS
SUPPORTED_PROVIDERS: tuple[str, ...] = ('codex', 'gemini')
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
    # Reuse local production studio-model profile if present on disk.
    bluezone_profile = Path.home() / '.jiuwenswarm' / 'studio-model' / 'profile'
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


def infer_provider_for_model(model: str, *, default_provider: str = 'codex') -> str:
    """Route a requested model ID to its owning CLI provider."""
    low = (model or '').strip().lower()
    if not low or low in {'pool/auto', 'auto'}:
        return default_provider if default_provider in SUPPORTED_PROVIDERS else 'codex'
    if low.startswith(('gemini/', 'gemini-', 'models/gemini', 'auto-gemini')):
        return 'gemini'
    if low.startswith('codex/'):
        return 'codex'
    if low.startswith(('gpt-', 'o1', 'o3', 'o4', 'codex')):
        return 'codex'
    return default_provider if default_provider in SUPPORTED_PROVIDERS else 'codex'


def is_known_pool_model(model: str) -> bool:
    """Return True only when ``model`` belongs to the Codex/Gemini CLI model pool."""
    low = (model or '').strip().lower()
    if not low:
        return False
    if low in {'pool/auto', 'auto'}:
        return True
    return low.startswith((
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


def strip_provider_prefix(model: str) -> str:
    raw = (model or '').strip()
    for prefix in ('gemini/', 'codex/', 'models/'):
        if raw.lower().startswith(prefix):
            return raw[len(prefix):]
    return raw


class ModelPoolService:
    """Coordinates Codex CLI and Gemini CLI providers, routing config, and governed turns."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        codex_service: Any = None,
        gemini_service: GeminiSubscriptionService | None = None,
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
        self._bridge_health_url = (
            bridge_health_url
            or self._derive_bridge_health_url()
        )
        self._codex_quota_status: str = 'unknown'
        self._codex_last_error: str | None = None
        self._provider_cooldown_until: dict[str, float] = {'codex': 0.0, 'gemini': 0.0}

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
        env_model = (
            os.environ.get('FACTORY_AGENT_MODEL')
            or os.environ.get('FACTORY_PLANNER_MODEL')
            or os.environ.get('FACTORY_REVIEW_MODEL')
            or ''
        ).strip()
        if env_model and is_known_pool_model(env_model):
            data['default_model'] = env_model
            data['default_provider'] = infer_provider_for_model(env_model, default_provider='codex')
            if data['default_provider'] == 'codex' and env_model not in data['codex_models']:
                data['codex_models'].insert(0, env_model)
            elif data['default_provider'] == 'gemini' and env_model not in data['gemini_models']:
                data['gemini_models'].insert(0, env_model)

        if self.routing_path.is_file() and not self.routing_path.is_symlink():
            try:
                saved = json.loads(self.routing_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                saved = None
            if isinstance(saved, dict):
                if saved.get('default_provider') in SUPPORTED_PROVIDERS:
                    data['default_provider'] = saved['default_provider']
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
                for key in ('gemini_models', 'codex_models'):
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
        return data

    def save_routing(self, payload: dict[str, Any]) -> dict[str, Any]:
        current = self.load_routing()
        if not isinstance(payload, dict):
            raise ValueError('Routing payload must be a JSON object.')
        if 'default_provider' in payload:
            prov = str(payload.get('default_provider') or '').strip().lower()
            if prov not in SUPPORTED_PROVIDERS:
                raise ValueError(f'Unsupported default_provider {prov!r}; expected one of {SUPPORTED_PROVIDERS}.')
            current['default_provider'] = prov
        if 'default_model' in payload:
            raw_model = payload.get('default_model')
            if not isinstance(raw_model, str):
                raise ValueError('default_model must be a non-empty model identifier without whitespace.')
            model = validate_model_id(raw_model)
            current['default_model'] = model
            if 'default_provider' not in payload:
                current['default_provider'] = infer_provider_for_model(model, default_provider=current['default_provider'])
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
        for key in ('gemini_models', 'codex_models'):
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
        for key in ('gemini_models', 'codex_models'):
            if key in payload or key in existing_saved:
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
        codex_st, gemini_st = await asyncio.gather(
            self._codex_status(routing),
            self._gemini_service.status(),
        )
        gemini_models = list(routing.get('gemini_models') or gemini_st.get('models') or DEFAULT_GEMINI_MODELS)
        gemini_st['models'] = gemini_models
        gemini_st['cooldown_remaining_s'] = self._cooldown_remaining_s('gemini')

        merged_models: list[dict[str, Any]] = []
        seen: set[str] = set()
        for provider_id, st in (('codex', codex_st), ('gemini', gemini_st)):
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

        ready_count = sum(1 for st in (codex_st, gemini_st) if st['state'] == 'ready')
        return {
            'schema': 'factory.model-pool/1',
            'providers': {
                'codex': codex_st,
                'gemini': gemini_st,
            },
            'models': merged_models,
            'routing': routing,
            'summary': {
                'ready_count': ready_count,
                'total_count': 2,
                'active_default_provider': routing['default_provider'],
                'active_default_model': routing['default_model'],
                'failover_enabled': bool(routing['failover_enabled']),
            },
        }

    def _validate_provider(self, provider: str) -> str:
        key = (provider or '').strip().lower()
        if key not in SUPPORTED_PROVIDERS:
            raise ValueError(f'Unknown model provider {provider!r}; expected one of {SUPPORTED_PROVIDERS}.')
        return key

    async def login(self, provider: str) -> dict[str, Any]:
        key = self._validate_provider(provider)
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
        if key == 'gemini':
            st = await self._gemini_service.cancel_login(login_attempt_id=login_attempt_id)
            return {'ok': True, 'provider': 'gemini', 'status': st}
        svc = self._get_codex_service()
        raw = await svc.cancel_login(login_attempt_id)
        return {'ok': True, 'provider': 'codex', 'status': raw}

    async def logout(self, provider: str) -> dict[str, Any]:
        key = self._validate_provider(provider)
        if key == 'gemini':
            st = await self._gemini_service.logout()
            return {'ok': True, 'provider': 'gemini', 'status': st}
        svc = self._get_codex_service()
        raw = await svc.logout()
        return {'ok': True, 'provider': 'codex', 'status': raw}

    async def set_api_key(self, provider: str, api_key: str) -> dict[str, Any]:
        key = self._validate_provider(provider)
        if key != 'gemini':
            raise ValueError('API key authentication is supported for the Gemini CLI provider; Codex uses OAuth sign-in.')
        st = await self._gemini_service.set_api_key(api_key)
        return {'ok': True, 'provider': 'gemini', 'status': st}

    async def test_provider(self, provider: str, model: str | None = None) -> dict[str, Any]:
        key = self._validate_provider(provider)
        routing = self.load_routing()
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

    def resolve_route(self, requested_model: str) -> tuple[str, str]:
        """Resolve ``(provider, effective_model)`` for a completion request."""
        routing = self.load_routing()
        raw = (requested_model or '').strip()
        if not raw or raw.lower() in {'pool/auto', 'auto'}:
            return routing['default_provider'], routing['default_model']
        provider = infer_provider_for_model(raw, default_provider=routing['default_provider'])
        return provider, strip_provider_prefix(raw)

    def accepted_models(self) -> list[str]:
        routing = self.load_routing()
        models = [
            *routing.get('codex_models', []),
            *routing.get('gemini_models', []),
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
    ) -> dict[str, Any]:
        """Invoke the routed provider, with optional quota/auth failover to the backup provider."""
        routing = self.load_routing()
        provider, effective_model = self.resolve_route(model)
        failover = bool(routing.get('failover_enabled'))

        async def _call(target_provider: str, target_model: str) -> dict[str, Any]:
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

        backup_provider = 'gemini' if provider == 'codex' else 'codex'
        backup_models = routing.get('gemini_models') if backup_provider == 'gemini' else routing.get('codex_models')

        # If failover is enabled and primary is currently in quota cooldown, bypass hammering
        # the depleted backend when the backup provider is healthy and ready.
        if (
            failover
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
            if not failover or not backup_models:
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
