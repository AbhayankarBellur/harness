"""Environment-driven configuration for the Harness Lab HTTP API."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_APP_NAME = "Harness Lab API"
DEFAULT_API_VERSION = "0.2.0"
DEFAULT_ENVIRONMENT = "development"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_READINESS_TIMEOUT_SECONDS = 3.0

_VALID_LOG_LEVELS = frozenset({"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"})


@dataclass(frozen=True)
class APISettings:
    """Validated runtime settings for the FastAPI application."""

    app_name: str = DEFAULT_APP_NAME
    api_version: str = DEFAULT_API_VERSION
    environment: str = DEFAULT_ENVIRONMENT
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    log_level: str = DEFAULT_LOG_LEVEL
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    readiness_probe_timeout_seconds: float = DEFAULT_READINESS_TIMEOUT_SECONDS
    gateway_max_calls: int | None = None
    allow_hybrid_fallback: bool = False
    dotenv_path: Path | None = None


def _parse_int(value: str, name: str, *, minimum: int = 1, maximum: int = 65535) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {parsed}")
    return parsed


def _parse_positive_float(value: str, name: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {parsed}")
    return parsed


def _parse_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean string, got {value!r}")


def load_api_settings(
    env: Mapping[str, str] | None = None,
    *,
    dotenv_path: str | Path | None = None,
) -> APISettings:
    """Load API and gateway integration settings from environment variables."""
    resolved_dotenv = Path(dotenv_path) if dotenv_path is not None else None
    if env is None:
        load_dotenv(dotenv_path=resolved_dotenv, override=False)
        env = os.environ

    app_name = env.get("HARNESS_API_NAME", "").strip() or DEFAULT_APP_NAME
    api_version = env.get("HARNESS_API_VERSION", "").strip() or DEFAULT_API_VERSION
    environment = env.get("HARNESS_ENV", "").strip() or DEFAULT_ENVIRONMENT
    host = env.get("HARNESS_API_HOST", "").strip() or DEFAULT_HOST

    raw_port = env.get("HARNESS_API_PORT", "").strip()
    port = _parse_int(raw_port, "HARNESS_API_PORT") if raw_port else DEFAULT_PORT

    log_level = (env.get("HARNESS_API_LOG_LEVEL", "").strip() or DEFAULT_LOG_LEVEL).upper()
    if log_level not in _VALID_LOG_LEVELS:
        raise ValueError(
            f"HARNESS_API_LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}, got {log_level!r}"
        )

    raw_timeout = env.get("HARNESS_API_REQUEST_TIMEOUT", "").strip()
    request_timeout = (
        _parse_positive_float(raw_timeout, "HARNESS_API_REQUEST_TIMEOUT")
        if raw_timeout
        else DEFAULT_REQUEST_TIMEOUT_SECONDS
    )

    raw_probe_timeout = env.get("HARNESS_API_READINESS_TIMEOUT", "").strip()
    readiness_timeout = (
        _parse_positive_float(raw_probe_timeout, "HARNESS_API_READINESS_TIMEOUT")
        if raw_probe_timeout
        else DEFAULT_READINESS_TIMEOUT_SECONDS
    )

    raw_max_calls = env.get("HARNESS_GATEWAY_MAX_CALLS", "").strip()
    gateway_max_calls = (
        _parse_int(raw_max_calls, "HARNESS_GATEWAY_MAX_CALLS", minimum=1, maximum=1_000_000)
        if raw_max_calls
        else None
    )

    raw_fallback = env.get("HARNESS_GATEWAY_ALLOW_HYBRID_FALLBACK", "").strip()
    allow_hybrid_fallback = (
        _parse_bool(raw_fallback, "HARNESS_GATEWAY_ALLOW_HYBRID_FALLBACK")
        if raw_fallback
        else False
    )

    return APISettings(
        app_name=app_name,
        api_version=api_version,
        environment=environment,
        host=host,
        port=port,
        log_level=log_level,
        request_timeout_seconds=request_timeout,
        readiness_probe_timeout_seconds=readiness_timeout,
        gateway_max_calls=gateway_max_calls,
        allow_hybrid_fallback=allow_hybrid_fallback,
        dotenv_path=resolved_dotenv,
    )
