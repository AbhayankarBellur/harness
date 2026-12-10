"""Isolated model provider configuration for the Deep Agents runtime.

Provider selection and credential loading live strictly in this module so the
rest of the runtime depends only on ``langchain_core.language_models.BaseChatModel``.
P0 targets a local OpenAI-compatible vLLM endpoint; another provider (such as
OpenRouter) can be plugged in here without modifying agent orchestration.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

DEFAULT_MODEL_BASE_URL: str = "http://localhost:8000/v1"
DEFAULT_MODEL_NAME: str = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
DEFAULT_MODEL_API_KEY: str = "EMPTY"
DEFAULT_TEMPERATURE: float = 0.0
DEFAULT_MAX_RETRIES: int = 2
DEFAULT_REQUEST_TIMEOUT: float = 60.0


class ConfigurationError(ValueError):
    """Raised when model provider configuration is invalid."""


def redact_secrets(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Replace non-placeholder secret values in ``text`` with ``[REDACTED]``."""
    sanitized = text
    candidates = [s for s in secrets if s and s != DEFAULT_MODEL_API_KEY]
    env_key = os.environ.get("HARNESS_MODEL_API_KEY", "").strip()
    if env_key and env_key != DEFAULT_MODEL_API_KEY:
        candidates.append(env_key)
    for secret in candidates:
        if secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


@dataclass(frozen=True)
class ModelConfig:
    """Validated OpenAI-compatible model provider settings."""

    base_url: str
    model: str
    api_key: SecretStr = field(repr=False)
    temperature: float = DEFAULT_TEMPERATURE
    max_retries: int = DEFAULT_MAX_RETRIES
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    max_tokens: int | None = None

    def __str__(self) -> str:
        return (
            f"ModelConfig(base_url={self.base_url!r}, model={self.model!r}, "
            f"temperature={self.temperature}, api_key='[REDACTED]')"
        )


def _resolve_env_or_default(
    env: Mapping[str, str],
    name: str,
    default: str,
) -> str:
    if name not in env:
        return default
    stripped = env[name].strip()
    if not stripped:
        raise ConfigurationError(
            f"Environment variable {name} is set but empty. "
            "Provide a non-empty value or unset it to use the local default."
        )
    return stripped


def load_model_config(
    env: Mapping[str, str] | None = None,
    *,
    dotenv_path: str | Path | None = None,
    load_env_file: bool = True,
    temperature: float = DEFAULT_TEMPERATURE,
    max_retries: int = DEFAULT_MAX_RETRIES,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
    max_tokens: int | None = None,
) -> ModelConfig:
    """Load and validate local/OpenAI-compatible model settings from environment.

    Reads:
        - ``HARNESS_MODEL_BASE_URL`` (default: ``http://localhost:8000/v1``)
        - ``HARNESS_MODEL_NAME`` (default: ``Qwen/Qwen2.5-1.5B-Instruct-AWQ``)
        - ``HARNESS_MODEL_API_KEY`` (default: ``EMPTY``)

    Raises:
        ConfigurationError: If an explicitly provided variable is empty or blank.
    """
    if env is None:
        if load_env_file:
            load_dotenv(dotenv_path=dotenv_path, override=False)
        env = os.environ

    base_url = _resolve_env_or_default(
        env, "HARNESS_MODEL_BASE_URL", DEFAULT_MODEL_BASE_URL
    )
    model = _resolve_env_or_default(env, "HARNESS_MODEL_NAME", DEFAULT_MODEL_NAME)
    api_key = _resolve_env_or_default(
        env, "HARNESS_MODEL_API_KEY", DEFAULT_MODEL_API_KEY
    )

    return ModelConfig(
        base_url=base_url,
        model=model,
        api_key=SecretStr(api_key),
        temperature=temperature,
        max_retries=max_retries,
        request_timeout=request_timeout,
        max_tokens=max_tokens,
    )


def create_chat_model(
    config: ModelConfig | None = None,
    **model_kwargs: Any,
) -> ChatOpenAI:
    """Instantiate a configured ``ChatOpenAI`` client for the Chat Completions API."""
    resolved = config or load_model_config()
    params: dict[str, Any] = {
        "base_url": resolved.base_url,
        "api_key": resolved.api_key,
        "model": resolved.model,
        "temperature": resolved.temperature,
        "max_retries": resolved.max_retries,
        "timeout": resolved.request_timeout,
        "use_responses_api": False,
    }
    if resolved.max_tokens is not None:
        params["max_tokens"] = resolved.max_tokens
    params.update(model_kwargs)

    try:
        return ChatOpenAI(**params)
    except Exception as exc:  # pragma: no cover - defensive secret redaction
        secret = resolved.api_key.get_secret_value()
        raise RuntimeError(
            redact_secrets(f"Failed to initialize ChatOpenAI: {exc}", (secret,))
        ) from None
