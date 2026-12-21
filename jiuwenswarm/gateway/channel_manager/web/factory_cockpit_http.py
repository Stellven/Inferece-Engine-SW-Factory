"""Unified 3-Loop Software Factory Cockpit BFF HTTP routes (``/api/factory/cockpit/*``).

Aggregates Loop 1 (Factory), Loop 2 (Lab), Loop 3 (Software Factory RSI), and reserved
future extension slots behind the Studio FastAPI server without weakening process
isolation or exposing server-side Bearer / Operator tokens to browser clients.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request as UrlRequest, urlopen

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from jiuwenswarm.factory.contract import atomic_json
from jiuwenswarm.factory.reviewer_preflight import ReviewerPreflightError
from jiuwenswarm.factory import lab_mailbox, tla_check
from jiuwenswarm.factory.cc_catalog import (
    build_cc_factory_catalog,
    ingest_external_repo_recipe,
)
from jiuwenswarm.factory.model_catalog import (
    build_model_catalog,
    default_registry_path,
    register_model_entry,
)
from jiuwenswarm.factory.cockpit_adapters import (
    BridgeHttpError,
    CockpitAggregator,
    ContinuousRunController,
    FactoryLoopAdapter,
    LabBridgeAdapter,
    RsiBridgeAdapter,
    RSI_READ_HOP_HEADER,
    RSI_STATUS_PATH,
    public_cockpit_value,
)
from jiuwenswarm.factory.cockpit_slots import (
    SlotNotFoundError,
    SlotNotReadyError,
    SlotRegistry,
    default_slot_registry,
)
from jiuwenswarm.gateway.channel_manager.web.factory_planner_http import (
    MAX_BODY,
    check_origin,
    require_operator_auth,
)

PREFIX = '/api/factory/cockpit'
FRESH_BLUEZONE_ROUTE = PREFIX + '/continuous-runs/fresh-bluezone'


def _check_fresh_operator(request: Request):
    if not getattr(request.state, 'cockpit_operator_authenticated', False):
        raise HTTPException(403, 'Fresh Bluezone launch requires an authenticated writable operator Cockpit')
    check_origin(request)
    origin = request.headers.get('origin')
    if origin:
        try:
            parsed = urlsplit(origin)
            same = (parsed.scheme == request.url.scheme and parsed.hostname == request.url.hostname
                    and (parsed.port or (443 if parsed.scheme == 'https' else 80))
                    == (request.url.port or (443 if request.url.scheme == 'https' else 80))
                    and not (parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password))
        except ValueError:
            same = False
        if not same:
            raise HTTPException(403, 'Fresh Bluezone launch requires the Cockpit origin')


_INPUT_CTRL_RE = re.compile(r'[\x00-\x1f\x7f]')
_MAX_API_KEY_LENGTH = 2048
_MAX_AUTH_CODE_LENGTH = 4096
_MAX_LOGIN_ATTEMPT_ID_LENGTH = 128


def _safe_error_detail(exc: BaseException, *, extra_secrets: tuple[str, ...] = ()) -> str:
    return str(public_cockpit_value(str(exc) or type(exc).__name__, extra_secrets=extra_secrets))[:400]


async def _read_optional_json(request: Request, *, max_bytes: int = MAX_BODY) -> dict[str, Any]:
    raw = await request.body()
    if len(raw) > max_bytes:
        raise HTTPException(413, 'Request body is too large')
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        raise HTTPException(400, 'Expected a JSON object') from None
    if not isinstance(parsed, dict):
        raise HTTPException(400, 'Expected a JSON object')
    return parsed


class FactoryCockpitService:
    """Service facade backing ``/api/factory/cockpit/*`` endpoints."""

    def __init__(
        self,
        *,
        intent_service: Any = None,
        planner_service: Any = None,
        scheduler_service: Any = None,
        factory_service: Any = None,
        lab_adapter: LabBridgeAdapter | None = None,
        rsi_adapter: RsiBridgeAdapter | None = None,
        slot_registry: SlotRegistry | None = None,
        wave_executor: Any = None,
        model_pool: Any = None,
    ):
        self.factory_adapter = FactoryLoopAdapter(
            intent_service=intent_service,
            planner_service=planner_service,
            scheduler_service=scheduler_service,
            factory_service=factory_service,
            extra_store_dirs=[wave_executor.root] if wave_executor is not None else None,
        )
        self.lab_adapter = lab_adapter or LabBridgeAdapter()
        self.rsi_adapter = rsi_adapter or RsiBridgeAdapter()
        self.slot_registry = slot_registry or default_slot_registry()
        self.continuous_controller = ContinuousRunController(
            factory_adapter=self.factory_adapter, wave_executor=wave_executor,
        )
        self.aggregator = CockpitAggregator(
            factory_adapter=self.factory_adapter,
            lab_adapter=self.lab_adapter,
            rsi_adapter=self.rsi_adapter,
            slot_registry=self.slot_registry,
            continuous_controller=self.continuous_controller,
        )
        self._model_pool = model_pool

    def _get_model_pool(self):
        if self._model_pool is None:
            from jiuwenswarm.server.runtime.model_pool import get_model_pool_service
            self._model_pool = get_model_pool_service()
        return self._model_pool

    def _sanitize_provider_payload(self, payload: dict[str, Any], *, extra_secrets: tuple[str, ...] = ()) -> dict[str, Any]:
        from jiuwenswarm.server.runtime.model_pool import safe_provider_auth_url

        preserved_urls: dict[str, str] = {}

        def _capture_providers(container: Any, prefix: str) -> None:
            if isinstance(container, dict):
                for prov, row in container.items():
                    if isinstance(row, dict):
                        safe_url = safe_provider_auth_url(str(prov), row.get('auth_url'))
                        if safe_url:
                            preserved_urls[f'{prefix}.{prov}'] = safe_url

        _capture_providers(payload.get('providers'), 'providers')
        if isinstance(payload.get('snapshot'), dict):
            _capture_providers(payload['snapshot'].get('providers'), 'snapshot.providers')
        if isinstance(payload.get('status'), dict):
            prov = str(payload.get('provider') or payload['status'].get('provider') or '')
            safe_url = safe_provider_auth_url(prov, payload['status'].get('auth_url'))
            if safe_url:
                preserved_urls['status'] = safe_url

        cleaned = public_cockpit_value(payload, extra_secrets=(*self._secrets(), *extra_secrets))
        if isinstance(cleaned, dict):
            for container, prefix in (
                (cleaned.get('providers'), 'providers'),
                (cleaned['snapshot'].get('providers') if isinstance(cleaned.get('snapshot'), dict) else None, 'snapshot.providers'),
            ):
                if isinstance(container, dict):
                    for prov, row in container.items():
                        key = f'{prefix}.{prov}'
                        if isinstance(row, dict) and key in preserved_urls:
                            row['auth_url'] = preserved_urls[key]
            if isinstance(cleaned.get('status'), dict) and 'status' in preserved_urls:
                cleaned['status']['auth_url'] = preserved_urls['status']
        return cleaned

    async def model_providers_snapshot(self) -> dict[str, Any]:
        snap = await self._get_model_pool().snapshot()
        return self._sanitize_provider_payload(snap)

    async def model_provider_login(self, provider: str) -> dict[str, Any]:
        from jiuwenswarm.server.runtime.codex_subscription.transport import CodexError
        from jiuwenswarm.server.runtime.gemini_subscription.transport import GeminiCliError

        try:
            res = await self._get_model_pool().login(provider)
            return self._sanitize_provider_payload(res)
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        except (CodexError, GeminiCliError) as exc:
            raise HTTPException(422, _safe_error_detail(exc, extra_secrets=self._secrets())) from None

    async def model_provider_complete_login(self, provider: str, payload: dict[str, Any]) -> dict[str, Any]:
        from jiuwenswarm.server.runtime.gemini_subscription.transport import GeminiCliError

        raw_code = payload.get('code') if 'code' in payload else payload.get('callback_url')
        if raw_code is not None and not isinstance(raw_code, str):
            raise HTTPException(400, 'Authorization code or callback URL must be a string.')
        if isinstance(raw_code, str) and (_INPUT_CTRL_RE.search(raw_code) or len(raw_code) > _MAX_AUTH_CODE_LENGTH):
            raise HTTPException(400, 'Authorization code or callback URL is invalid.')
        code = (raw_code or '').strip()
        raw_attempt_id = payload.get('login_attempt_id')
        if raw_attempt_id is not None and not isinstance(raw_attempt_id, str):
            raise HTTPException(400, 'login_attempt_id must be a string.')
        if isinstance(raw_attempt_id, str) and (
            _INPUT_CTRL_RE.search(raw_attempt_id) or len(raw_attempt_id) > _MAX_LOGIN_ATTEMPT_ID_LENGTH
        ):
            raise HTTPException(400, 'login_attempt_id is invalid.')
        attempt_id = raw_attempt_id.strip() if isinstance(raw_attempt_id, str) else ''
        if not attempt_id:
            raise HTTPException(400, 'login_attempt_id is required.')
        if not code:
            raise HTTPException(400, 'Authorization code or callback URL is required.')
        try:
            res = await self._get_model_pool().complete_login(provider, code, login_attempt_id=attempt_id)
            return self._sanitize_provider_payload(res, extra_secrets=(code,))
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=(*self._secrets(), code))) from None
        except GeminiCliError as exc:
            raise HTTPException(422, _safe_error_detail(exc, extra_secrets=(*self._secrets(), code))) from None

    async def model_provider_cancel_login(self, provider: str, payload: dict[str, Any]) -> dict[str, Any]:
        from jiuwenswarm.server.runtime.codex_subscription.transport import CodexError
        from jiuwenswarm.server.runtime.gemini_subscription.transport import GeminiCliError

        raw_attempt_id = payload.get('login_attempt_id')
        if raw_attempt_id is not None and not isinstance(raw_attempt_id, str):
            raise HTTPException(400, 'login_attempt_id must be a string.')
        if isinstance(raw_attempt_id, str) and (
            _INPUT_CTRL_RE.search(raw_attempt_id) or len(raw_attempt_id) > _MAX_LOGIN_ATTEMPT_ID_LENGTH
        ):
            raise HTTPException(400, 'login_attempt_id is invalid.')
        attempt_id = raw_attempt_id.strip() if isinstance(raw_attempt_id, str) else ''
        try:
            res = await self._get_model_pool().cancel_login(provider, login_attempt_id=attempt_id or None)
            return self._sanitize_provider_payload(res)
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        except (CodexError, GeminiCliError) as exc:
            raise HTTPException(422, _safe_error_detail(exc, extra_secrets=self._secrets())) from None

    async def model_provider_logout(self, provider: str) -> dict[str, Any]:
        from jiuwenswarm.server.runtime.codex_subscription.transport import CodexError
        from jiuwenswarm.server.runtime.gemini_subscription.transport import GeminiCliError

        try:
            res = await self._get_model_pool().logout(provider)
            return self._sanitize_provider_payload(res)
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        except (CodexError, GeminiCliError) as exc:
            raise HTTPException(422, _safe_error_detail(exc, extra_secrets=self._secrets())) from None

    async def model_provider_set_api_key(self, provider: str, payload: dict[str, Any]) -> dict[str, Any]:
        from jiuwenswarm.server.runtime.gemini_subscription.transport import GeminiCliError

        raw_val = payload.get('api_key')
        if raw_val is not None and not isinstance(raw_val, str):
            raise HTTPException(400, 'api_key must be a string.')
        if isinstance(raw_val, str) and (_INPUT_CTRL_RE.search(raw_val) or len(raw_val) > _MAX_API_KEY_LENGTH):
            raise HTTPException(400, 'api_key is invalid.')
        raw_key = (raw_val or '').strip()
        if not raw_key:
            raise HTTPException(400, 'api_key is required.')
        try:
            res = await self._get_model_pool().set_api_key(provider, raw_key)
            return self._sanitize_provider_payload(res, extra_secrets=(raw_key,))
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=(*self._secrets(), raw_key))) from None
        except GeminiCliError as exc:
            raise HTTPException(422, _safe_error_detail(exc, extra_secrets=(*self._secrets(), raw_key))) from None

    async def model_provider_test(self, provider: str, payload: dict[str, Any]) -> dict[str, Any]:
        from jiuwenswarm.server.runtime.codex_subscription.transport import CodexError
        from jiuwenswarm.server.runtime.gemini_subscription.transport import GeminiCliError

        model = str(payload.get('model') or '').strip() or None
        try:
            res = await self._get_model_pool().test_provider(provider, model=model)
            return self._sanitize_provider_payload(res)
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        except (CodexError, GeminiCliError) as exc:
            raise HTTPException(422, _safe_error_detail(exc, extra_secrets=self._secrets())) from None

    async def model_providers_save_routing(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            routing = self._get_model_pool().save_routing(payload)
            default_model = str(routing.get('default_model') or '').strip()
            role_models = routing.get('role_models') if isinstance(routing.get('role_models'), dict) else {}
            if default_model:
                for env_key in (
                    'FACTORY_AGENT_MODEL',
                    'FACTORY_ACTOR_MODEL',
                    'FACTORY_INTENT_MODEL',
                    'FACTORY_PLANNER_MODEL',
                    'FACTORY_SCHEDULER_MODEL',
                    'FACTORY_REVIEW_MODEL',
                ):
                    os.environ[env_key] = default_model
            for role_key, env_key in (
                ('intent', 'FACTORY_INTENT_MODEL'),
                ('planner', 'FACTORY_PLANNER_MODEL'),
                ('scheduler', 'FACTORY_SCHEDULER_MODEL'),
                ('actor', 'FACTORY_ACTOR_MODEL'),
                ('reviewer', 'FACTORY_REVIEW_MODEL'),
            ):
                val = str(role_models.get(role_key) or '').strip()
                if val:
                    os.environ[env_key] = val
            snap = await self._get_model_pool().snapshot()
            return self._sanitize_provider_payload({'ok': True, 'routing': routing, 'snapshot': snap})
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None

    def _secrets(self) -> tuple[str, ...]:
        return (*self.lab_adapter.secrets(), *self.rsi_adapter.secrets())

    def snapshot(self) -> dict[str, Any]:
        return self.aggregator.snapshot()

    def lineage(self, ref_id: str) -> dict[str, Any]:
        try:
            chain = self.aggregator.lineage(ref_id)
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        if chain is None:
            raise HTTPException(404, f'No cross-loop lineage found for {ref_id}')
        return chain

    def lab_requests(self) -> dict[str, Any]:
        factory_data = self.factory_adapter.collect()
        lab_data = self.lab_adapter.collect(stored_lab_requests=factory_data.get('stored_lab_requests'))
        return public_cockpit_value(lab_data, extra_secrets=self._secrets())

    def lab_request_detail(self, req_id: str) -> dict[str, Any]:
        try:
            detail = self.lab_adapter.get_request_detail(req_id, factory_adapter=self.factory_adapter)
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        if detail is None:
            raise HTTPException(404, f'Unknown Lab request: {req_id}')
        return public_cockpit_value(detail, extra_secrets=self._secrets())

    def export_lab_custody(self, req_id: str) -> dict[str, Any]:
        try:
            result = self.lab_adapter.export_custody(req_id, factory_adapter=self.factory_adapter)
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        except FileNotFoundError as exc:
            raise HTTPException(404, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        return public_cockpit_value(result, extra_secrets=self._secrets())

    def custody_archive_path(self, export_id: str):
        try:
            return self.lab_adapter.resolve_custody_archive(export_id)
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        except FileNotFoundError as exc:
            raise HTTPException(404, _safe_error_detail(exc, extra_secrets=self._secrets())) from None

    def rsi_status(self) -> dict[str, Any]:
        return self.rsi_adapter.get_status()

    def rsi_run_evidence(self, run_id: str) -> dict[str, Any]:
        try:
            return self.rsi_adapter.get_run_evidence(run_id)
        except BridgeHttpError as exc:
            raise HTTPException(exc.status_code, public_cockpit_value(exc.message, extra_secrets=self._secrets())) from None

    def rsi_orchestration(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return self.rsi_adapter.post_orchestration(payload)
        except BridgeHttpError as exc:
            detail = exc.payload if isinstance(exc.payload, dict) else {
                'error': public_cockpit_value(exc.message, extra_secrets=self._secrets()),
            }
            raise HTTPException(exc.status_code, detail) from None

    def slots(self) -> dict[str, Any]:
        return public_cockpit_value(self.slot_registry.list_envelope(), extra_secrets=self._secrets())

    def invoke_slot(self, slot_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            res = self.slot_registry.invoke_slot(
                slot_id,
                payload,
                context={
                    'factory_adapter': self.factory_adapter,
                    'lab_adapter': self.lab_adapter,
                    'rsi_adapter': self.rsi_adapter,
                },
            )
            return public_cockpit_value(res, extra_secrets=self._secrets())
        except SlotNotFoundError as exc:
            raise HTTPException(404, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        except BridgeHttpError as exc:
            detail = exc.payload if isinstance(exc.payload, dict) else {
                'error': public_cockpit_value(exc.message, extra_secrets=self._secrets()),
            }
            raise HTTPException(exc.status_code, public_cockpit_value(detail, extra_secrets=self._secrets())) from None
        except (ValueError, lab_mailbox.MailboxError) as exc:
            raise HTTPException(400, public_cockpit_value(str(exc), extra_secrets=self._secrets())) from None

    @staticmethod
    def _is_safe_user_label(value: Any) -> bool:
        if not isinstance(value, str) or not value or len(value) > 160:
            return False
        if not re.fullmatch(r'[A-Za-z0-9._@+\- ]{1,160}', value):
            return False
        lower = value.lower()
        return not (
            'sk-' in lower
            or 'eyj' in lower
            or 'bearer ' in lower
            or 'token' in lower
            or 'secret' in lower
            or 'password' in lower
        )

    def _public_continuous_payload(self, value: Any) -> Any:
        cleaned = public_cockpit_value(value, extra_secrets=self._secrets())
        if isinstance(value, dict) and isinstance(cleaned, dict):
            if self._is_safe_user_label(value.get('submitted_by')):
                cleaned['submitted_by'] = value['submitted_by']
            raw_camps = value.get('campaigns')
            clean_camps = cleaned.get('campaigns')
            if isinstance(raw_camps, list) and isinstance(clean_camps, list):
                for raw_c, clean_c in zip(raw_camps, clean_camps):
                    if (
                        isinstance(raw_c, dict)
                        and isinstance(clean_c, dict)
                        and self._is_safe_user_label(raw_c.get('submitted_by'))
                    ):
                        clean_c['submitted_by'] = raw_c['submitted_by']
        return cleaned

    def continuous_runs_status(self) -> dict[str, Any]:
        return self._public_continuous_payload(self.continuous_controller.status())

    def start_continuous_run(self, payload: dict[str, Any], release_gate=None) -> dict[str, Any]:
        try:
            res = (self.continuous_controller.start_campaign(payload, release_gate=release_gate)
                   if release_gate else self.continuous_controller.start_campaign(payload))
            return self._public_continuous_payload(res)
        except ReviewerPreflightError as exc:
            raise HTTPException(400, exc.detail) from None
        except tla_check.PlannerRuntimeError as exc:
            raise HTTPException(400, {'code': exc.code, 'message': _safe_error_detail(exc, extra_secrets=self._secrets())}) from None
        except ValueError as exc:
            from jiuwenswarm.factory.release_gate.contract import GateError
            if isinstance(exc, GateError):
                raise HTTPException(409 if exc.state == 'pending' else 400,
                                    {'state': exc.state, 'reason': exc.reason}) from None
            raise HTTPException(400, public_cockpit_value(str(exc), extra_secrets=self._secrets())) from None

    def start_fresh_bluezone(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._public_continuous_payload(
                self.continuous_controller.start_campaign(payload, fresh=True)
            )
        except ReviewerPreflightError as exc:
            raise HTTPException(400, exc.detail) from None
        except tla_check.PlannerRuntimeError as exc:
            raise HTTPException(400, {'code': exc.code, 'message': _safe_error_detail(exc, extra_secrets=self._secrets())}) from None
        except (OSError, ValueError) as exc:
            detail = str(exc) if isinstance(exc, ValueError) else 'Fresh Bluezone prerequisites are unavailable'
            raise HTTPException(400, public_cockpit_value(detail, extra_secrets=self._secrets())) from None

    def stop_continuous_run_after_current(self, campaign_id: str) -> dict[str, Any]:
        try:
            res = self.continuous_controller.stop_after_current(campaign_id)
            return self._public_continuous_payload(res)
        except KeyError as exc:
            raise HTTPException(404, _safe_error_detail(exc, extra_secrets=self._secrets())) from None

    def wave_artifact_path(self, wave_id: str, filename: str):
        try:
            return self.factory_adapter.resolve_wave_artifact(wave_id, filename)
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        except FileNotFoundError as exc:
            raise HTTPException(404, _safe_error_detail(exc, extra_secrets=self._secrets())) from None

    def wave_cdr_report(self, wave_id: str) -> dict[str, Any]:
        try:
            payload = self.factory_adapter.wave_cdr_report(wave_id)
            return public_cockpit_value(payload, extra_secrets=self._secrets())
        except ValueError as exc:
            raise HTTPException(400, _safe_error_detail(exc, extra_secrets=self._secrets())) from None
        except FileNotFoundError as exc:
            raise HTTPException(404, _safe_error_detail(exc, extra_secrets=self._secrets())) from None

    def wave_benchmark_row(self, wave_id: str, filename: str, row: int):
        # Return the same public projection used by the charts. Raw results files
        # can contain runner environment and request content.
        waves = self.factory_adapter._scan_cdr_waves()['waves']
        for wave in waves:
            if wave['wave_id'] != wave_id:
                continue
            for candidate in wave['candidates']:
                provenance = candidate['benchmark_provenance']
                if provenance['receipt'] == filename and provenance['row'] == row:
                    return public_cockpit_value({
                        'wave_id': wave_id, 'receipt': filename, 'row': row, 'result': candidate,
                    }, extra_secrets=self._secrets())
        raise HTTPException(404, 'Benchmark receipt row is unavailable')

    def _cc_factory_store_home(self) -> Path:
        roots = self.factory_adapter._extra_store_roots()
        if roots:
            return roots[0] / '.cc-factory'
        return Path.home() / '.jiuwenswarm' / 'factory-cc-catalog'

    def cc_factory_catalog(self) -> dict[str, Any]:
        factory_data = self.factory_adapter.collect()
        cdr = factory_data.get('cdr_waves') if isinstance(factory_data.get('cdr_waves'), dict) else {}
        waves = cdr.get('waves') if isinstance(cdr.get('waves'), list) else []
        rsi_data = self.rsi_adapter.get_status()
        receipt_dirs = [self._cc_factory_store_home(), *self.factory_adapter._extra_store_roots()]
        payload = build_cc_factory_catalog(
            waves=waves,
            rsi_loop=rsi_data,
            receipt_dirs=receipt_dirs,
            operator_enabled=True,
        )
        return public_cockpit_value(payload, extra_secrets=self._secrets())

    def cc_factory_ingest(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            preview = ingest_external_repo_recipe(payload, store_home=self._cc_factory_store_home())
            return public_cockpit_value(preview, extra_secrets=self._secrets())
        except ValueError as exc:
            raise HTTPException(400, public_cockpit_value(str(exc), extra_secrets=self._secrets())) from None

    def _model_registry_path(self) -> Path:
        roots = self.factory_adapter._extra_store_roots()
        return default_registry_path(roots)

    def models_catalog(self) -> dict[str, Any]:
        payload = build_model_catalog(registry_path=self._model_registry_path())
        return public_cockpit_value(payload, extra_secrets=self._secrets())

    def register_model(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            entry = register_model_entry(payload, registry_path=self._model_registry_path())
            catalog = build_model_catalog(registry_path=self._model_registry_path())
            return public_cockpit_value({
                'ok': True,
                'entry': entry,
                'catalog': catalog,
            }, extra_secrets=self._secrets())
        except ValueError as exc:
            raise HTTPException(400, public_cockpit_value(str(exc), extra_secrets=self._secrets())) from None

    @staticmethod
    def _validate_http_url(raw: str, *, field: str = 'Lab URL') -> tuple[str | None, str | None]:
        url = (raw or '').strip().rstrip('/')
        if not url:
            return None, f'Enter a {field} starting with http:// or https://.'
        try:
            parsed = urlsplit(url)
        except ValueError:
            return None, f'Invalid {field}. Use http://<host>:<port> or https://<host>.'
        if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
            return None, f'Invalid {field}: must start with http:// or https:// and include a valid host.'
        if parsed.username or parsed.password:
            return None, f'Do not embed credentials in {field}; use the Lab Token field instead.'
        return url, None

    def _remote_lab_config_path(self) -> Path:
        roots = self.factory_adapter._extra_store_roots()
        if roots:
            return roots[0] / '.cockpit-remote-lab.json'
        return Path.home() / '.jiuwenswarm' / 'cockpit-remote-lab.json'

    def remote_lab_config(self) -> dict[str, Any]:
        lab_url = self.lab_adapter._resolved_url() or ''
        has_token = bool(
            self.lab_adapter._explicit_token
            or os.environ.get('FACTORY_LAB_TOKEN')
            or os.environ.get('FACTORY_LAB_TOKEN_FILE')
            or self.lab_adapter._explicit_token_file
        )
        model_endpoint = (
            os.environ.get('FACTORY_REVIEW_OPENAI_BASE_URL')
            or os.environ.get('FACTORY_AGENT_OPENAI_BASE_URL')
            or ''
        ).strip()
        review_model = (os.environ.get('FACTORY_REVIEW_MODEL') or '').strip()
        return public_cockpit_value({
            'lab_url': lab_url,
            'has_token': has_token,
            'model_endpoint': model_endpoint,
            'review_model': review_model,
        }, extra_secrets=self._secrets())

    def test_remote_lab_connection(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_url = str(payload.get('lab_url') or '').strip()
        token = str(payload.get('token') or '').strip()
        raw_model_url = str(payload.get('model_endpoint') or '').strip()
        extra_secrets = (*self._secrets(), token) if token else self._secrets()

        lab_url, err = self._validate_http_url(raw_url, field='Lab URL')
        if err or not lab_url:
            return public_cockpit_value({
                'ok': False,
                'reachable': False,
                'auth_ok': False,
                'status': 'invalid_url',
                'error': err or 'Invalid Lab URL.',
            }, extra_secrets=extra_secrets)

        parsed = urlsplit(lab_url)
        host_port = f'{parsed.hostname}:{parsed.port}' if parsed.port else parsed.hostname
        effective_token = token
        if not effective_token and lab_url == (self.lab_adapter._resolved_url() or ''):
            effective_token = str(self.lab_adapter._explicit_token or '').strip()

        headers = {'Accept': 'application/json'}
        if effective_token:
            headers['Authorization'] = f'Bearer {effective_token}'

        started = time.monotonic()
        probe_paths = ('/v1/targets', '/v1/health', '/healthz', '/')
        last_error: str | None = None
        last_status_code: int | None = None
        connected_payload: dict[str, Any] | None = None

        for probe in probe_paths:
            target_url = f'{lab_url}{probe}'
            req = UrlRequest(target_url, headers=headers, method='GET')
            try:
                with urlopen(req, timeout=3.0) as resp:
                    raw_body = resp.read(65536).decode('utf-8', errors='replace')
                    parsed_body: Any = None
                    try:
                        parsed_body = json.loads(raw_body)
                    except ValueError:
                        parsed_body = None
                    connected_payload = parsed_body if isinstance(parsed_body, dict) else {'status': 'ok'}
                    last_status_code = getattr(resp, 'status', 200)
                    break
            except HTTPError as exc:
                last_status_code = exc.code
                if exc.code in {401, 403}:
                    return public_cockpit_value({
                        'ok': False,
                        'reachable': True,
                        'auth_ok': False,
                        'status': 'auth_failed',
                        'http_status': exc.code,
                        'latency_ms': round((time.monotonic() - started) * 1000, 1),
                        'error': (
                            f'Authentication rejected by {host_port} (HTTP {exc.code}). '
                            'Verify your Lab Bearer token and try again.'
                        ),
                    }, extra_secrets=extra_secrets)
                if exc.code == 404:
                    last_error = f'Endpoint {probe} returned HTTP 404'
                    continue
                last_error = f'Lab server at {host_port} returned HTTP {exc.code}.'
                break
            except (URLError, TimeoutError, OSError) as exc:
                reason = getattr(exc, 'reason', exc)
                reason_text = str(reason or type(exc).__name__).strip()
                if 'timed out' in reason_text.lower():
                    last_error = f'Connection to {host_port} timed out after 3s. Verify the host is online and Tailscale/VPN is connected.'
                elif 'refused' in reason_text.lower():
                    last_error = f'Connection refused by {host_port}. Verify Lab Manager / Mailbox is running on that port.'
                else:
                    last_error = f'Could not reach Lab at {host_port}. Check the host, port, and network connectivity.'
                break

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        if connected_payload is None:
            return public_cockpit_value({
                'ok': False,
                'reachable': last_status_code is not None,
                'auth_ok': False,
                'status': 'unreachable',
                'http_status': last_status_code,
                'latency_ms': latency_ms,
                'error': last_error or f'Could not reach Lab at {host_port}.',
            }, extra_secrets=extra_secrets)

        targets = connected_payload.get('targets') if isinstance(connected_payload.get('targets'), list) else []
        hardware_labels: list[str] = []
        for t in targets:
            if isinstance(t, dict):
                hw = str(t.get('hardware') or t.get('profile') or t.get('target_id') or '').strip()
                if hw and hw not in hardware_labels:
                    hardware_labels.append(hw)
        summary = (
            f"Connected · {', '.join(hardware_labels[:2])}"
            if hardware_labels
            else f'Connected · Lab healthy ({host_port})'
        )

        model_status: dict[str, Any] | None = None
        if raw_model_url:
            m_url, m_err = self._validate_http_url(raw_model_url, field='Model Endpoint')
            if m_err or not m_url:
                model_status = {'ok': False, 'status': 'invalid_url', 'error': m_err}
            else:
                try:
                    m_req = UrlRequest(f'{m_url}/models', headers={'Accept': 'application/json'}, method='GET')
                    with urlopen(m_req, timeout=2.5) as m_resp:
                        model_status = {'ok': 200 <= getattr(m_resp, 'status', 200) < 300, 'status': 'connected', 'summary': f'Model endpoint reachable ({urlsplit(m_url).netloc})'}
                except HTTPError as m_exc:
                    if m_exc.code in {401, 403}:
                        model_status = {'ok': False, 'status': 'auth_failed', 'error': f'Model endpoint rejected auth (HTTP {m_exc.code}).'}
                    else:
                        model_status = {'ok': False, 'status': 'http_error', 'error': f'Model endpoint returned HTTP {m_exc.code}.'}
                except (URLError, TimeoutError, OSError):
                    model_status = {'ok': False, 'status': 'unreachable', 'error': f'Could not reach model endpoint at {urlsplit(m_url).netloc}.'}

        return public_cockpit_value({
            'ok': True,
            'reachable': True,
            'auth_ok': True,
            'status': 'connected',
            'summary': summary,
            'targets_count': len(targets),
            'hardware': hardware_labels,
            'latency_ms': latency_ms,
            'model_endpoint_status': model_status,
        }, extra_secrets=extra_secrets)

    def save_remote_lab_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_url = str(payload.get('lab_url') or '').strip()
        token = str(payload.get('token') or '').strip()
        raw_model_url = str(payload.get('model_endpoint') or '').strip()
        extra_secrets = (*self._secrets(), token) if token else self._secrets()

        lab_url, err = self._validate_http_url(raw_url, field='Lab URL')
        if err or not lab_url:
            raise HTTPException(400, err or 'Invalid Lab URL.')

        model_url = ''
        if raw_model_url:
            validated_model, m_err = self._validate_http_url(raw_model_url, field='Model Endpoint')
            if m_err or not validated_model:
                raise HTTPException(400, m_err or 'Invalid Model Endpoint URL.')
            model_url = validated_model

        self.lab_adapter._explicit_url = lab_url
        if token:
            self.lab_adapter._explicit_token = token
        os.environ['FACTORY_LAB_MANAGER_URL'] = lab_url
        if model_url:
            os.environ['FACTORY_REVIEW_OPENAI_BASE_URL'] = model_url

        try:
            cfg_path = self._remote_lab_config_path()
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(cfg_path, {
                'schema': 'factory.cockpit-remote-lab/1',
                'lab_url': lab_url,
                'model_endpoint': model_url,
            })
        except OSError:
            pass

        return public_cockpit_value({
            'ok': True,
            'config': self.remote_lab_config(),
        }, extra_secrets=extra_secrets)


def attach_cockpit_routes(
    app: FastAPI,
    service: FactoryCockpitService | None = None,
    *,
    intent_service: Any = None,
    planner_service: Any = None,
    scheduler_service: Any = None,
    factory_service: Any = None,
    lab_adapter: LabBridgeAdapter | None = None,
    rsi_adapter: RsiBridgeAdapter | None = None,
    slot_registry: SlotRegistry | None = None,
    wave_executor: Any = None,
) -> FactoryCockpitService:
    """Mount the 3-Loop Cockpit BFF routes under ``/api/factory/cockpit``."""
    resolved_service = service or FactoryCockpitService(
        intent_service=intent_service or getattr(app.state, 'factory_intent_service', None),
        planner_service=planner_service or getattr(app.state, 'factory_planner_service', None),
        scheduler_service=scheduler_service or getattr(app.state, 'factory_scheduler_service', None),
        factory_service=factory_service or getattr(app.state, 'factory_service', None),
        lab_adapter=lab_adapter,
        rsi_adapter=rsi_adapter,
        slot_registry=slot_registry,
        wave_executor=wave_executor,
    )

    async def call(fn, *args):
        try:
            return await asyncio.to_thread(fn, *args)
        except HTTPException:
            raise
        except SlotNotReadyError:
            raise
        except Exception as exc:  # noqa: BLE001
            msg = public_cockpit_value(str(exc) or type(exc).__name__, extra_secrets=resolved_service._secrets())
            raise HTTPException(500, str(msg)[:400]) from None

    @app.get(PREFIX + '/snapshot')
    async def cockpit_snapshot():
        return await call(resolved_service.snapshot)

    @app.get(PREFIX + '/lineage/{ref_id}')
    async def cockpit_lineage(ref_id: str):
        return await call(resolved_service.lineage, ref_id)

    @app.get(PREFIX + '/lab/requests')
    async def cockpit_lab_requests():
        return await call(resolved_service.lab_requests)

    @app.get(PREFIX + '/lab/requests/{req_id}')
    async def cockpit_lab_request_detail(req_id: str):
        return await call(resolved_service.lab_request_detail, req_id)

    @app.post(PREFIX + '/lab/requests/{req_id}/export-custody')
    async def cockpit_lab_export_custody(req_id: str, request: Request):
        require_operator_auth(request, action='Lab custody export')
        return await call(resolved_service.export_lab_custody, req_id)

    @app.get(PREFIX + '/lab/custody/{export_id}/download')
    async def cockpit_lab_custody_download(export_id: str):
        archive_path = await call(resolved_service.custody_archive_path, export_id)
        return FileResponse(
            path=archive_path,
            media_type='application/gzip',
            filename=f'{export_id}.tar.gz',
        )

    @app.get(RSI_STATUS_PATH)
    async def cockpit_rsi_status(request: Request):
        if request.headers.get(RSI_READ_HOP_HEADER) and resolved_service.rsi_adapter.read_url:
            raise HTTPException(508, 'Select a Factory Cockpit connected directly to RSI.')
        return await call(resolved_service.rsi_status)

    @app.get(PREFIX + '/rsi/run-evidence/{run_id}')
    async def cockpit_rsi_run_evidence(run_id: str):
        return await call(resolved_service.rsi_run_evidence, run_id)

    @app.post(PREFIX + '/rsi/orchestration')
    async def cockpit_rsi_orchestration(request: Request):
        require_operator_auth(request, action='RSI orchestration')
        payload = await _read_optional_json(request, max_bytes=8192)
        return await call(resolved_service.rsi_orchestration, payload)

    @app.get(PREFIX + '/slots')
    async def cockpit_slots():
        return await call(resolved_service.slots)

    @app.post(PREFIX + '/slots/{slot_id}/invoke')
    async def cockpit_slot_invoke(slot_id: str, request: Request):
        require_operator_auth(request, action='Slot invocation')
        payload = await _read_optional_json(request)
        try:
            return await call(resolved_service.invoke_slot, slot_id, payload)
        except SlotNotReadyError as exc:
            return JSONResponse(
                status_code=501,
                content=public_cockpit_value(exc.to_payload(), extra_secrets=resolved_service._secrets()),
            )

    @app.get(PREFIX + '/continuous-runs')
    async def cockpit_continuous_runs_list():
        return await call(resolved_service.continuous_runs_status)

    @app.post(PREFIX + '/continuous-runs')
    async def cockpit_continuous_runs_start(request: Request):
        require_operator_auth(request, action='Continuous run launch')
        payload = await _read_optional_json(request, max_bytes=16384)
        if not str(payload.get('submitted_by') or '').strip():
            header_user = (
                request.headers.get('tailscale-user-login')
                or request.headers.get('x-forwarded-user')
                or ''
            ).strip()
            if header_user:
                payload = dict(payload, submitted_by=header_user)
        prepare = getattr(request.state, 'prepare_release', None)
        if prepare is not None:
            release = await call(prepare, payload)
            return await call(resolved_service.start_continuous_run, payload, release)
        if {'weight_quant', 'kv_cache'} & payload.keys():
            _check_fresh_operator(request)
            return await call(resolved_service.start_fresh_bluezone, payload)
        return await call(resolved_service.start_continuous_run, payload)

    @app.post(FRESH_BLUEZONE_ROUTE)
    async def cockpit_fresh_bluezone_start(request: Request):
        _check_fresh_operator(request)
        payload = await _read_optional_json(request, max_bytes=16384)
        if not str(payload.get('submitted_by') or '').strip():
            header_user = (
                request.headers.get('tailscale-user-login')
                or request.headers.get('x-forwarded-user')
                or ''
            ).strip()
            if header_user:
                payload = dict(payload, submitted_by=header_user)
        return await call(resolved_service.start_fresh_bluezone, payload)

    @app.post(PREFIX + '/continuous-runs/{campaign_id}/stop-after-current')
    async def cockpit_continuous_runs_stop(campaign_id: str, request: Request):
        require_operator_auth(request, action='Continuous run stop')
        return await call(resolved_service.stop_continuous_run_after_current, campaign_id)

    @app.get(PREFIX + '/waves/{wave_id}/cdr')
    async def cockpit_wave_cdr_report(wave_id: str):
        return await call(resolved_service.wave_cdr_report, wave_id)

    @app.get(PREFIX + '/waves/{wave_id}/artifact/{filename:path}')
    async def cockpit_wave_artifact(wave_id: str, filename: str, row: int | None = None):
        if row is not None:
            return await call(resolved_service.wave_benchmark_row, wave_id, filename, row)
        path = await call(resolved_service.wave_artifact_path, wave_id, filename)
        suffix = path.suffix.lower()
        media = (
            'text/html; charset=utf-8' if suffix == '.html'
            else 'application/json; charset=utf-8' if suffix == '.json'
            else 'text/markdown; charset=utf-8' if suffix == '.md'
            else 'text/plain; charset=utf-8'
        )
        headers = {'X-Content-Type-Options': 'nosniff'}
        if suffix == '.html':
            headers['Content-Security-Policy'] = "sandbox; default-src 'none'; style-src 'unsafe-inline'"
        return FileResponse(path=path, media_type=media, headers=headers)

    @app.get(PREFIX + '/cc-factory/catalog')
    async def cockpit_cc_factory_catalog():
        return await call(resolved_service.cc_factory_catalog)

    @app.post(PREFIX + '/cc-factory/ingest')
    async def cockpit_cc_factory_ingest(request: Request):
        require_operator_auth(request, action='CC factory ingest')
        payload = await _read_optional_json(request, max_bytes=65536)
        return await call(resolved_service.cc_factory_ingest, payload)

    @app.get(PREFIX + '/models')
    async def cockpit_models_catalog():
        return await call(resolved_service.models_catalog)

    @app.post(PREFIX + '/models/register')
    async def cockpit_models_register(request: Request):
        require_operator_auth(request, action='Model registration')
        payload = await _read_optional_json(request, max_bytes=32768)
        return await call(resolved_service.register_model, payload)

    @app.get(PREFIX + '/remote-lab/config')
    async def cockpit_remote_lab_config():
        return await call(resolved_service.remote_lab_config)

    @app.post(PREFIX + '/remote-lab/test')
    async def cockpit_remote_lab_test(request: Request):
        require_operator_auth(request, action='Remote lab connection test')
        payload = await _read_optional_json(request, max_bytes=8192)
        return await call(resolved_service.test_remote_lab_connection, payload)

    @app.post(PREFIX + '/remote-lab/config')
    async def cockpit_remote_lab_save(request: Request):
        require_operator_auth(request, action='Remote lab configuration')
        payload = await _read_optional_json(request, max_bytes=8192)
        return await call(resolved_service.save_remote_lab_config, payload)

    @app.get(PREFIX + '/model-providers')
    async def cockpit_model_providers():
        return await resolved_service.model_providers_snapshot()

    @app.post(PREFIX + '/model-providers/routing')
    async def cockpit_model_providers_routing(request: Request):
        require_operator_auth(request, action='Model provider changes')
        payload = await _read_optional_json(request, max_bytes=8192)
        return await resolved_service.model_providers_save_routing(payload)

    @app.post(PREFIX + '/model-providers/{provider}/login')
    async def cockpit_model_provider_login(provider: str, request: Request):
        require_operator_auth(request, action='Model provider changes')
        return await resolved_service.model_provider_login(provider)

    @app.post(PREFIX + '/model-providers/{provider}/complete')
    async def cockpit_model_provider_complete(provider: str, request: Request):
        require_operator_auth(request, action='Model provider changes')
        payload = await _read_optional_json(request, max_bytes=4096)
        return await resolved_service.model_provider_complete_login(provider, payload)

    @app.post(PREFIX + '/model-providers/{provider}/cancel')
    async def cockpit_model_provider_cancel(provider: str, request: Request):
        require_operator_auth(request, action='Model provider changes')
        payload = await _read_optional_json(request, max_bytes=4096)
        return await resolved_service.model_provider_cancel_login(provider, payload)

    @app.post(PREFIX + '/model-providers/{provider}/logout')
    async def cockpit_model_provider_logout(provider: str, request: Request):
        require_operator_auth(request, action='Model provider changes')
        return await resolved_service.model_provider_logout(provider)

    @app.post(PREFIX + '/model-providers/{provider}/api-key')
    async def cockpit_model_provider_api_key(provider: str, request: Request):
        require_operator_auth(request, action='Model provider changes')
        payload = await _read_optional_json(request, max_bytes=4096)
        return await resolved_service.model_provider_set_api_key(provider, payload)

    @app.post(PREFIX + '/model-providers/{provider}/test')
    async def cockpit_model_provider_test(provider: str, request: Request):
        require_operator_auth(request, action='Model provider changes')
        payload = await _read_optional_json(request, max_bytes=4096)
        return await resolved_service.model_provider_test(provider, payload)

    app.state.factory_cockpit_service = resolved_service
    return resolved_service
