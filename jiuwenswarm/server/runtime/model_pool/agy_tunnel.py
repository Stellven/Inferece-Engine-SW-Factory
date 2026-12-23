"""HTTP client and ModelPool-compatible adapter for the local Windows `agy_relay.py` tunnel.

Invariant #1: Zero personal Google OAuth credentials ever reside on Bluezone. Only an
ephemeral CSPRNG bearer token read from ``token_file`` crosses the loopback SSH reverse
tunnel; the token is never logged, embedded in URLs, or returned in exceptions/status.

Invariant #4: Fail-closed error semantics. Errors inherit from ``RuntimeError`` (not
``GeminiCliError``) with stable ``.code``, ``.diagnostic_class``, and ``.http_status``.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path
import re
import stat
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

PROTOCOL_VERSION = 'agy-relay/1'
TRANSPORT_NAME = 'agy-stream-json-stdin'
_MODEL_SUFFIX_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$', re.ASCII)
_WIRE_ID_RE = re.compile(r'^[A-Za-z0-9._-]{1,80}$', re.ASCII)
_LOOPBACK_HOSTS: frozenset[str] = frozenset({'127.0.0.1', '::1', 'localhost'})
_MAX_TOKEN_FILE_BYTES = 4096
_MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x0400)

AGY_MODEL_IDS: frozenset[str] = frozenset({
    'gemini-helium-low',
    'gemini-helium-medium',
    'gemini-helium-high',
    'gemini-4-neon-low',
    'gemini-4-neon-medium',
    'gemini-4-neon-high',
    'gemini-4-carbon-low',
    'gemini-4-carbon-medium',
    'gemini-4-carbon-high',
    'gemini-4-hydrogen-low',
    'gemini-4-hydrogen-medium',
    'gemini-4-hydrogen-high',
})


class AgyErrorCode(str, Enum):
    STREAMING_UNSUPPORTED = 'STREAMING_UNSUPPORTED'
    INVALID_MESSAGES = 'INVALID_MESSAGES'
    INVALID_TOOLS = 'INVALID_TOOLS'
    INVALID_MODEL = 'INVALID_MODEL'
    PAYLOAD_TOO_LARGE = 'PAYLOAD_TOO_LARGE'
    MODEL_UNAVAILABLE = 'MODEL_UNAVAILABLE'
    AUTH_REQUIRED = 'AUTH_REQUIRED'
    BRIDGE_AUTH_REQUIRED = 'BRIDGE_AUTH_REQUIRED'
    QUOTA_DEPLETED = 'QUOTA_DEPLETED'
    PROVIDER_OVERLOADED = 'PROVIDER_OVERLOADED'
    RUNTIME_TIMEOUT = 'RUNTIME_TIMEOUT'
    INVALID_OUTPUT = 'INVALID_OUTPUT'
    PROVIDER_UNAVAILABLE = 'PROVIDER_UNAVAILABLE'
    TOOLS_UNAVAILABLE = 'TOOLS_UNAVAILABLE'
    TURN_FAILED = 'TURN_FAILED'


_KNOWN_ERROR_CODES: frozenset[str] = frozenset(item.value for item in AgyErrorCode)


class AgyTunnelError(RuntimeError):
    """Stable, secret-free error emitted by the local agy relay tunnel client."""

    code: str
    diagnostic_class: str
    http_status: int | None

    def __init__(
        self,
        code: AgyErrorCode | str,
        *,
        diagnostic_class: str = '',
        http_status: int | None = None,
    ):
        code_str = code.value if isinstance(code, AgyErrorCode) else str(code)
        super().__init__(code_str)
        self.code = code_str
        self.diagnostic_class = diagnostic_class
        self.http_status = http_status


def is_agy_model(model: str) -> bool:
    """Return True for valid ``agy/<id>`` prefixed models or known ``AGY_MODEL_IDS`` members."""
    raw = (model or '').strip()
    if not raw:
        return False
    low = raw.lower()
    if low.startswith('agy/'):
        return bool(_MODEL_SUFFIX_RE.fullmatch(raw[4:]))
    return low in AGY_MODEL_IDS


def validate_agy_model(model: object) -> str:
    """Normalize optional ``agy/`` prefix and validate ASCII CLI-safe model identifier."""
    if not isinstance(model, str):
        raise AgyTunnelError(AgyErrorCode.INVALID_MODEL, diagnostic_class='invalid_model', http_status=400)
    text = model.strip()
    if text.lower().startswith('agy/'):
        text = text[4:]
    if not _MODEL_SUFFIX_RE.fullmatch(text):
        raise AgyTunnelError(AgyErrorCode.INVALID_MODEL, diagnostic_class='invalid_model', http_status=400)
    return text


def _validate_base_url(raw: str) -> str:
    text = (raw or '').strip().rstrip('/')
    if not text:
        raise ValueError('Agy relay base_url must be non-empty.')
    parsed = urlsplit(text)
    if parsed.scheme not in {'http', 'https'}:
        raise ValueError('Agy relay base_url must use http or https.')
    if parsed.username is not None or parsed.password is not None:
        raise ValueError('Agy relay base_url must not contain userinfo.')
    if parsed.query or parsed.fragment:
        raise ValueError('Agy relay base_url must not contain query or fragment.')
    if not parsed.hostname:
        raise ValueError('Agy relay base_url must include a host.')
    if parsed.hostname.lower() not in _LOOPBACK_HOSTS:
        raise ValueError('Agy relay base_url must target loopback only.')
    if parsed.path not in {'', '/'}:
        raise ValueError('Agy relay base_url must be the origin root without a path prefix.')
    return text


def _nonneg_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _sanitize_usage(raw_usage: object) -> tuple[dict[str, int], bool]:
    if not isinstance(raw_usage, dict):
        return {}, False
    usage: dict[str, int] = {}
    for key in ('input_tokens', 'output_tokens', 'cached_input_tokens', 'thinking_tokens', 'total_tokens'):
        val = _nonneg_int(raw_usage.get(key))
        if val is not None:
            usage[key] = val
    usage_known = 'input_tokens' in usage and 'output_tokens' in usage
    return usage, usage_known


@dataclass(frozen=True)
class AgyTunnelConfig:
    base_url: str
    token_file: Path
    timeout_margin_s: float = 5.0
    max_models: tuple[str, ...] = tuple(sorted(AGY_MODEL_IDS))

    def __post_init__(self) -> None:
        cleaned = _validate_base_url(self.base_url)
        object.__setattr__(self, 'base_url', cleaned)
        object.__setattr__(self, 'token_file', Path(self.token_file))


class AgyTunnelTransport:
    """Async HTTP client talking strictly to ``agy_relay.py`` (``/healthz``, ``/v1/models``, ``/v1/invoke``)."""

    def __init__(self, config: AgyTunnelConfig, *, http_client: httpx.AsyncClient | None = None):
        self.config = config
        self._http_client = http_client

    @staticmethod
    def _is_reparse_or_symlink(st: os.stat_result) -> bool:
        if stat.S_ISLNK(st.st_mode):
            return True
        attrs = int(getattr(st, 'st_file_attributes', 0) or 0)
        return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)

    def _read_token(self) -> str:
        path = self.config.token_file
        try:
            # Reject symlinks/reparse points on every existing ancestor component as well as the target.
            cur = Path(os.path.abspath(str(path)))
            for component in (cur, *cur.parents):
                lst_c = os.lstat(component)
                if self._is_reparse_or_symlink(lst_c):
                    raise AgyTunnelError(
                        AgyErrorCode.BRIDGE_AUTH_REQUIRED,
                        diagnostic_class='token_unavailable',
                        http_status=401,
                    )
            if hasattr(os, 'O_NOFOLLOW'):
                flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0)
                fd = os.open(path, flags)
                with os.fdopen(fd, 'rb') as fh:
                    st = os.fstat(fh.fileno())
                    if (
                        not stat.S_ISREG(st.st_mode)
                        or st.st_uid != os.getuid()
                        or (st.st_mode & 0o077) != 0
                        or st.st_size > _MAX_TOKEN_FILE_BYTES
                    ):
                        raise AgyTunnelError(
                            AgyErrorCode.BRIDGE_AUTH_REQUIRED,
                            diagnostic_class='token_unavailable',
                            http_status=401,
                        )
                    raw = fh.read(_MAX_TOKEN_FILE_BYTES + 1)
            else:
                lst = os.lstat(path)
                if self._is_reparse_or_symlink(lst) or not stat.S_ISREG(lst.st_mode):
                    raise AgyTunnelError(
                        AgyErrorCode.BRIDGE_AUTH_REQUIRED,
                        diagnostic_class='token_unavailable',
                        http_status=401,
                    )
                flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0)
                fd = os.open(path, flags)
                with os.fdopen(fd, 'rb') as fh:
                    st = os.fstat(fh.fileno())
                    if (
                        not stat.S_ISREG(st.st_mode)
                        or not os.path.samestat(lst, st)
                        or st.st_size > _MAX_TOKEN_FILE_BYTES
                    ):
                        raise AgyTunnelError(
                            AgyErrorCode.BRIDGE_AUTH_REQUIRED,
                            diagnostic_class='token_unavailable',
                            http_status=401,
                        )
                    raw = fh.read(_MAX_TOKEN_FILE_BYTES + 1)
            if len(raw) > _MAX_TOKEN_FILE_BYTES:
                raise AgyTunnelError(
                    AgyErrorCode.BRIDGE_AUTH_REQUIRED,
                    diagnostic_class='token_invalid',
                    http_status=401,
                )
            token = raw.decode('utf-8').strip()
        except AgyTunnelError:
            raise
        except (OSError, UnicodeError) as exc:
            raise AgyTunnelError(
                AgyErrorCode.BRIDGE_AUTH_REQUIRED,
                diagnostic_class='token_unavailable',
                http_status=401,
            ) from exc
        if len(token) < 16:
            raise AgyTunnelError(
                AgyErrorCode.BRIDGE_AUTH_REQUIRED,
                diagnostic_class='token_invalid',
                http_status=401,
            )
        return token

    def _headers(self) -> dict[str, str]:
        return {'Authorization': f'Bearer {self._read_token()}'}

    async def _request(
        self,
        method: str,
        path: str,
        *,
        timeout_s: float,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        headers = self._headers()
        url = f'{self.config.base_url}{path}'
        try:
            if self._http_client is not None:
                return await self._http_client.request(
                    method,
                    url,
                    headers=headers,
                    json=json_body,
                    timeout=timeout_s,
                    follow_redirects=False,
                )
            async with httpx.AsyncClient(timeout=timeout_s, trust_env=False, follow_redirects=False) as client:
                return await client.request(method, url, headers=headers, json=json_body)
        except httpx.TimeoutException as exc:
            raise AgyTunnelError(
                AgyErrorCode.RUNTIME_TIMEOUT,
                diagnostic_class='http_timeout',
                http_status=504,
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError, httpx.RemoteProtocolError, httpx.HTTPError) as exc:
            raise AgyTunnelError(
                AgyErrorCode.PROVIDER_UNAVAILABLE,
                diagnostic_class='tunnel_unreachable',
                http_status=503,
            ) from exc

    @staticmethod
    def _raise_for_relay_error(resp: httpx.Response) -> None:
        code = ''
        try:
            payload = resp.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get('error'), dict):
            raw_code = payload['error'].get('code')
            if isinstance(raw_code, str) and raw_code in _KNOWN_ERROR_CODES:
                code = raw_code
        if resp.status_code == 413:
            code = AgyErrorCode.PAYLOAD_TOO_LARGE.value
        elif not code:
            if resp.status_code == 401:
                code = AgyErrorCode.BRIDGE_AUTH_REQUIRED.value
            elif resp.status_code == 404:
                code = AgyErrorCode.MODEL_UNAVAILABLE.value
            elif resp.status_code == 408:
                code = AgyErrorCode.RUNTIME_TIMEOUT.value
            elif resp.status_code == 429:
                code = AgyErrorCode.PROVIDER_OVERLOADED.value
            elif resp.status_code == 504:
                code = AgyErrorCode.RUNTIME_TIMEOUT.value
            elif resp.status_code == 503:
                code = AgyErrorCode.PROVIDER_UNAVAILABLE.value
            elif 400 <= resp.status_code < 500:
                code = AgyErrorCode.INVALID_MESSAGES.value
            else:
                code = AgyErrorCode.TURN_FAILED.value
        raise AgyTunnelError(code, diagnostic_class='relay_error', http_status=resp.status_code)

    async def health(self, *, timeout_s: float = 3.0) -> dict[str, Any]:
        resp = await self._request('GET', '/healthz', timeout_s=max(0.5, float(timeout_s)))
        if resp.status_code != 200:
            self._raise_for_relay_error(resp)
        try:
            body = resp.json()
        except ValueError as exc:
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_health_payload',
                http_status=502,
            ) from exc
        if not isinstance(body, dict) or body.get('ok') is not True or body.get('protocol') != PROTOCOL_VERSION:
            raise AgyTunnelError(
                AgyErrorCode.PROVIDER_UNAVAILABLE,
                diagnostic_class='protocol_mismatch',
                http_status=502,
            )
        cli_version = body.get('cli_version')
        bridge_sha = body.get('bridge_sha256')
        return {
            'ok': True,
            'protocol': PROTOCOL_VERSION,
            'mode': str(body.get('mode') or TRANSPORT_NAME),
            'signed_in': body.get('signed_in') is True,
            'cli_version': cli_version if isinstance(cli_version, str) else None,
            'bridge_sha256': bridge_sha if isinstance(bridge_sha, str) else '',
            'active_turns': _nonneg_int(body.get('active_turns')),
            'queued_turns': _nonneg_int(body.get('queued_turns')),
            'max_concurrency': _nonneg_int(body.get('max_concurrency')),
            'delta_sessions': body.get('delta_sessions') is True,
        }

    async def list_models(self, *, timeout_s: float = 3.0) -> list[str]:
        resp = await self._request('GET', '/v1/models', timeout_s=max(0.5, float(timeout_s)))
        if resp.status_code != 200:
            self._raise_for_relay_error(resp)
        try:
            body = resp.json()
        except ValueError as exc:
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_models_payload',
                http_status=502,
            ) from exc
        rows = body.get('data') if isinstance(body, dict) else None
        if not isinstance(rows, list):
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_models_payload',
                http_status=502,
            )
        models: list[str] = []
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get('id'), str) and _MODEL_SUFFIX_RE.fullmatch(row['id']):
                models.append(row['id'])
        return list(dict.fromkeys(models))

    async def invoke_text(
        self,
        prompt: str,
        *,
        model: str,
        system: str = '',
        timeout_s: float = 180.0,
        wire_id: str | None = None,
        deny_native_tools: bool = True,
        session: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_model = validate_agy_model(model)
        remaining_s = float(timeout_s)
        if remaining_s <= 1.0:
            raise AgyTunnelError(
                AgyErrorCode.RUNTIME_TIMEOUT,
                diagnostic_class='deadline_exhausted',
                http_status=504,
            )
        margin_s = max(0.0, float(self.config.timeout_margin_s))
        if remaining_s > margin_s + 1.0:
            relay_timeout_s = remaining_s - margin_s
        else:
            relay_timeout_s = max(1.0, remaining_s - 0.5)

        # NOTE (H5, agy.exe 1.6.2): CLI offers no pre-exec built-in tool disable flag;
        # `deny_native_tools` is relayed as intent while enforcement relies on isolated env/cwd
        # and post-hoc tool-event/num_turns rejection inside agy_relay.py.
        req_body: dict[str, Any] = {
            'model': clean_model,
            'system': str(system or ''),
            'prompt': str(prompt or ''),
            'timeout_s': relay_timeout_s,
            'deny_native_tools': bool(deny_native_tools),
            'stream': False,
        }
        if wire_id:
            req_body['request_id'] = str(wire_id)
        if session is not None:
            req_body['session'] = session

        encoded_body = json.dumps(req_body, ensure_ascii=False).encode('utf-8')
        if len(encoded_body) > _MAX_REQUEST_BODY_BYTES:
            raise AgyTunnelError(
                AgyErrorCode.PAYLOAD_TOO_LARGE,
                diagnostic_class='payload_too_large',
                http_status=413,
            )

        resp = await self._request('POST', '/v1/invoke', timeout_s=remaining_s, json_body=req_body)
        if resp.status_code != 200:
            self._raise_for_relay_error(resp)
        try:
            body = resp.json()
        except ValueError as exc:
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_invoke_payload',
                http_status=502,
            ) from exc
        if not isinstance(body, dict):
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_invoke_payload',
                http_status=502,
            )
        text = body.get('text')
        if not isinstance(text, str) or not text.strip():
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='empty_model_reply',
                http_status=502,
            )
        usage, usage_known = _sanitize_usage(body.get('usage'))
        raw_id = body.get('identity')
        if not isinstance(raw_id, dict):
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_identity',
                http_status=502,
            )
        if wire_id is not None:
            wire_clean = str(wire_id).strip()
            if _WIRE_ID_RE.fullmatch(wire_clean) and body.get('request_id') != wire_clean:
                raise AgyTunnelError(
                    AgyErrorCode.INVALID_OUTPUT,
                    diagnostic_class='request_id_mismatch',
                    http_status=502,
                )
        if raw_id.get('provider') != 'agy':
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='provider_identity_mismatch',
                http_status=502,
            )
        if raw_id.get('transport') != TRANSPORT_NAME:
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='transport_identity_mismatch',
                http_status=502,
            )
        if raw_id.get('requested') != clean_model:
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='requested_model_mismatch',
                http_status=502,
            )
        if 'cli_reported_model' not in raw_id:
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_identity',
                http_status=502,
            )
        raw_reported = raw_id.get('cli_reported_model')
        if raw_reported is None:
            cli_reported_model: str | None = None
        elif isinstance(raw_reported, str) and _MODEL_SUFFIX_RE.fullmatch(raw_reported):
            cli_reported_model = raw_reported
        else:
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_reported_model',
                http_status=502,
            )
        expected_source = 'cli_reported' if cli_reported_model is not None else 'cli_unreported'
        if raw_id.get('effective_source') != expected_source:
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='identity_source_mismatch',
                http_status=502,
            )
        transport_ver = raw_id.get('transport_version')
        if transport_ver is not None and (not isinstance(transport_ver, str) or not transport_ver):
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_identity',
                http_status=502,
            )
        bridge_sha = raw_id.get('bridge_sha256')
        if bridge_sha is not None and not isinstance(bridge_sha, str):
            raise AgyTunnelError(
                AgyErrorCode.INVALID_OUTPUT,
                diagnostic_class='invalid_identity',
                http_status=502,
            )
        identity: dict[str, Any] = {
            'provider': 'agy',
            'transport': TRANSPORT_NAME,
            'transport_version': transport_ver,
            'bridge_sha256': bridge_sha if bridge_sha is not None else '',
            'requested': clean_model,
            'effective': cli_reported_model if cli_reported_model is not None else clean_model,
            'cli_reported_model': cli_reported_model,
            'cli_confirmed_model': cli_reported_model,
            'effective_source': expected_source,
            'failover_from': None,
        }
        return {
            'text': text,
            'usage': usage,
            'usage_known': usage_known,
            'identity': identity,
        }


class AgyTunnelService:
    """Pool-compatible adapter mirroring GeminiSubscriptionService/CodexSubscriptionService."""

    def __init__(self, config: AgyTunnelConfig, *, transport: AgyTunnelTransport | None = None):
        self.config = config
        self._transport = transport or AgyTunnelTransport(config)

    def models_list(self) -> list[dict[str, object]]:
        return [{'id': m, 'provider': 'agy'} for m in self.config.max_models]

    async def status(self) -> dict[str, object]:
        base_models = list(self.config.max_models)
        try:
            health = await self._transport.health()
        except AgyTunnelError as exc:
            return {
                'provider': 'agy',
                'display_name': 'Local Agy Relay (Windows Tunnel)',
                'enabled': True,
                'installed': exc.code == AgyErrorCode.AUTH_REQUIRED.value,
                'cli_version': None,
                'state': 'signed_out' if exc.code == AgyErrorCode.AUTH_REQUIRED.value else 'unavailable',
                'auth_mode': 'none',
                'auth_source': 'none',
                'logged_in': False,
                'account_hint': None,
                'key_hint': None,
                'login_attempt_id': None,
                'auth_url': None,
                'user_code': None,
                'error': exc.code,
                'quota_status': 'unknown',
                'models': base_models,
                'owned_by_bridge': True,
            }
        signed_in = health['signed_in'] is True
        return {
            'provider': 'agy',
            'display_name': 'Local Agy Relay (Windows Tunnel)',
            'enabled': True,
            'installed': True,
            'cli_version': health['cli_version'],
            'state': 'ready' if signed_in else 'signed_out',
            'auth_mode': 'local_relay_oauth' if signed_in else 'none',
            'auth_source': 'windows_credential_manager' if signed_in else 'none',
            'logged_in': signed_in,
            'account_hint': 'Local Windows agy' if signed_in else None,
            'key_hint': None,
            'login_attempt_id': None,
            'auth_url': None,
            'user_code': None,
            'error': None if signed_in else AgyErrorCode.AUTH_REQUIRED.value,
            'quota_status': 'unknown',
            'models': base_models,
            'owned_by_bridge': True,
            'protocol': health['protocol'],
            'bridge_sha256': health['bridge_sha256'],
            'active_turns': health['active_turns'],
            'queued_turns': health['queued_turns'],
            'max_concurrency': health['max_concurrency'],
        }

    async def invoke_governed(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str = '',
        timeout_s: float = 180.0,
        wire_id: str | None = None,
        deny_native_tools: bool = True,
        session: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        chosen = model if model is not None else self.config.max_models[0]
        return await self._transport.invoke_text(
            prompt,
            model=chosen,
            system=system,
            timeout_s=timeout_s,
            wire_id=wire_id,
            deny_native_tools=deny_native_tools,
            session=session,
        )

    async def test_connection(self, model: str | None = None, *, timeout_s: float = 15.0) -> dict[str, object]:
        started = time.monotonic()
        chosen = validate_agy_model(model if model is not None else self.config.max_models[0])
        try:
            reply = await self.invoke_governed(
                'Reply with the single word OK.',
                model=chosen,
                system='Respond with only the word OK.',
                timeout_s=timeout_s,
            )
            return {
                'ok': True,
                'provider': 'agy',
                'model': chosen,
                'latency_ms': round((time.monotonic() - started) * 1000),
                'auth_mode': 'local_relay_oauth',
                'reply_preview': str(reply.get('text') or '')[:40],
                'error_code': None,
                'detail': 'Local agy relay probe succeeded.',
                'remediation': None,
            }
        except AgyTunnelError as exc:
            return {
                'ok': False,
                'provider': 'agy',
                'model': chosen,
                'latency_ms': round((time.monotonic() - started) * 1000),
                'auth_mode': 'none',
                'error_code': exc.code,
                'detail': f'Local agy relay probe failed ({exc.code}).',
                'remediation': 'Verify local Windows agy relay tunnel and `agy.exe login --status`.',
            }
