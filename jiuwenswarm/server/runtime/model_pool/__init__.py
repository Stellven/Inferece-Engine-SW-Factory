"""Unified multi-provider CLI model pool (Codex CLI + Gemini CLI + Local Agy Relay) for Software Factory."""
from __future__ import annotations

from .agy_tunnel import (
    AGY_MODEL_IDS,
    AgyErrorCode,
    AgyTunnelConfig,
    AgyTunnelError,
    AgyTunnelService,
    AgyTunnelTransport,
    is_agy_model,
)
from .pool import (
    ALLOWED_OAUTH_HOSTS,
    DEFAULT_CODEX_MODELS,
    DEFAULT_ROUTING,
    ModelPoolService,
    default_pool_root,
    get_model_pool_service,
    infer_provider_for_model,
    is_known_pool_model,
    safe_provider_auth_url,
)

__all__ = [
    'AGY_MODEL_IDS',
    'ALLOWED_OAUTH_HOSTS',
    'AgyErrorCode',
    'AgyTunnelConfig',
    'AgyTunnelError',
    'AgyTunnelService',
    'AgyTunnelTransport',
    'DEFAULT_CODEX_MODELS',
    'DEFAULT_ROUTING',
    'ModelPoolService',
    'default_pool_root',
    'get_model_pool_service',
    'infer_provider_for_model',
    'is_agy_model',
    'is_known_pool_model',
    'safe_provider_auth_url',
]
