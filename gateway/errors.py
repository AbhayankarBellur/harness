"""Structured errors, exception classification, and secret redaction for Model Gateway."""

from __future__ import annotations

import os
from enum import Enum
from typing import Any

import openai


class ErrorCategory(str, Enum):
    """Normalized error categories across model providers and routing."""

    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER = "server"
    INVALID_REQUEST = "invalid_request"
    CLASSIFICATION = "classification"
    ROUTING = "routing"
    BUDGET = "budget"
    UNKNOWN = "unknown"


_PLACEHOLDER_SECRETS = frozenset({"", "EMPTY", "none", "None"})


def redact_gateway_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Mask API keys and credentials in any log or error string."""
    sanitized = text
    candidates: list[str] = [
        s for s in extra_secrets if s and s not in _PLACEHOLDER_SECRETS
    ]
    for env_name in ("OPENROUTER_API_KEY", "HARNESS_MODEL_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val and val not in _PLACEHOLDER_SECRETS:
            candidates.append(val)
    for secret in candidates:
        if secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


class GatewayError(RuntimeError):
    """Base exception for all Model Gateway failures."""

    def __init__(
        self,
        message: str,
        *,
        category: ErrorCategory = ErrorCategory.UNKNOWN,
        provider: str | None = None,
        model_id: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(redact_gateway_secrets(message))
        self.category = category
        self.provider = provider
        self.model_id = model_id
        self.status_code = status_code


class ProviderExecutionError(GatewayError):
    """Error raised when a provider request fails or times out."""


class RoutingError(GatewayError):
    """Error raised when no eligible model satisfies routing constraints."""

    def __init__(
        self,
        message: str,
        *,
        rejected_models: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__(message, category=ErrorCategory.ROUTING)
        self.rejected_models: dict[str, list[str]] = rejected_models or {}


class ClassificationError(GatewayError):
    """Error raised when semantic classification fails or returns invalid schema."""

    def __init__(
        self,
        message: str,
        *,
        raw_output: str | None = None,
        provider: str | None = None,
        model_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            category=ErrorCategory.CLASSIFICATION,
            provider=provider,
            model_id=model_id,
        )
        self.raw_output = (
            redact_gateway_secrets(raw_output) if raw_output is not None else None
        )


class BudgetExceededError(GatewayError):
    """Error raised when the live model-generation call budget is exhausted."""

    def __init__(self, used: int, limit: int) -> None:
        super().__init__(
            f"Generation call budget exhausted ({used}/{limit} calls used).",
            category=ErrorCategory.BUDGET,
        )
        self.used = used
        self.limit = limit


def classify_provider_exception(
    exc: BaseException,
    *,
    provider: str | None = None,
    model_id: str | None = None,
) -> ProviderExecutionError:
    """Classify a raw provider/SDK exception into a normalized ``ProviderExecutionError``."""
    if isinstance(exc, GatewayError) and isinstance(exc, ProviderExecutionError):
        return exc

    status_code: int | None = getattr(exc, "status_code", None)
    category = ErrorCategory.UNKNOWN

    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        category = ErrorCategory.AUTH
    elif isinstance(exc, openai.RateLimitError):
        category = ErrorCategory.RATE_LIMIT
    elif isinstance(exc, (openai.APITimeoutError, TimeoutError)):
        category = ErrorCategory.TIMEOUT
    elif isinstance(exc, (openai.APIConnectionError, ConnectionError)):
        category = ErrorCategory.CONNECTION
    elif isinstance(exc, openai.InternalServerError):
        category = ErrorCategory.SERVER
    elif isinstance(exc, (openai.BadRequestError, openai.NotFoundError, openai.UnprocessableEntityError)):
        category = ErrorCategory.INVALID_REQUEST
    elif isinstance(exc, openai.APIStatusError):
        if status_code in (401, 403):
            category = ErrorCategory.AUTH
        elif status_code == 402:
            category = ErrorCategory.BUDGET
        elif status_code == 429:
            category = ErrorCategory.RATE_LIMIT
        elif status_code is not None and status_code >= 500:
            category = ErrorCategory.SERVER
        elif status_code is not None and 400 <= status_code < 500:
            category = ErrorCategory.INVALID_REQUEST
    else:
        lowered = str(exc).lower()
        if "timed out" in lowered or "timeout" in lowered:
            category = ErrorCategory.TIMEOUT
        elif "401" in lowered or "unauthorized" in lowered or "authentication" in lowered:
            category = ErrorCategory.AUTH
        elif "429" in lowered or "rate limit" in lowered:
            category = ErrorCategory.RATE_LIMIT
        elif "connection" in lowered or "refused" in lowered:
            category = ErrorCategory.CONNECTION

    clean_msg = redact_gateway_secrets(f"{type(exc).__name__}: {exc}")
    return ProviderExecutionError(
        clean_msg,
        category=category,
        provider=provider,
        model_id=model_id,
        status_code=status_code,
    )


def should_mark_unhealthy(category: ErrorCategory) -> bool:
    """Return True if an error category indicates provider/model unavailability."""
    return category in {
        ErrorCategory.AUTH,
        ErrorCategory.CONNECTION,
        ErrorCategory.TIMEOUT,
        ErrorCategory.SERVER,
    }
