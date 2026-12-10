"""Provider abstraction and adapters for local vLLM and OpenRouter."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from .errors import ErrorCategory, ProviderExecutionError, redact_gateway_secrets
from .registry import ModelSpec


@dataclass(frozen=True)
class ProviderHealthReport:
    """Result of a non-generative provider connectivity/model listing probe."""

    provider: str
    reachable: bool
    models_found: tuple[str, ...] = ()
    latency_ms: float | None = None
    error_category: ErrorCategory | None = None
    error_message: str | None = None


class BaseModelProvider(ABC):
    """Common interface implemented by every model provider adapter."""

    provider_name: str

    @abstractmethod
    def build_chat_model(
        self,
        spec: ModelSpec,
        *,
        temperature: float = 0.0,
        timeout: float | None = None,
        **model_kwargs: Any,
    ) -> BaseChatModel:
        """Return a configured LangChain ``BaseChatModel`` for ``spec``."""

    @abstractmethod
    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        """Probe provider availability without consuming generation calls."""


def _probe_models_endpoint(
    provider_name: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> ProviderHealthReport:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        items = payload.get("data") or []
        model_ids = tuple(
            str(item["id"]) for item in items if isinstance(item, dict) and "id" in item
        )
        return ProviderHealthReport(
            provider=provider_name,
            reachable=True,
            models_found=model_ids,
            latency_ms=latency_ms,
        )
    except urllib.error.HTTPError as exc:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        cat = (
            ErrorCategory.AUTH
            if exc.code in (401, 403)
            else ErrorCategory.RATE_LIMIT
            if exc.code == 429
            else ErrorCategory.SERVER
            if exc.code >= 500
            else ErrorCategory.INVALID_REQUEST
        )
        return ProviderHealthReport(
            provider=provider_name,
            reachable=False,
            latency_ms=latency_ms,
            error_category=cat,
            error_message=redact_gateway_secrets(f"HTTP {exc.code}: {exc.reason}"),
        )
    except TimeoutError:
        return ProviderHealthReport(
            provider=provider_name,
            reachable=False,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            error_category=ErrorCategory.TIMEOUT,
            error_message=f"Probe timed out after {timeout}s",
        )
    except Exception as exc:
        lowered = str(exc).lower()
        cat = (
            ErrorCategory.TIMEOUT
            if "timed out" in lowered or "timeout" in lowered
            else ErrorCategory.CONNECTION
        )
        return ProviderHealthReport(
            provider=provider_name,
            reachable=False,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            error_category=cat,
            error_message=redact_gateway_secrets(f"{type(exc).__name__}: {exc}"),
        )


class LocalVLLMProvider(BaseModelProvider):
    """Adapter for a local OpenAI-compatible vLLM Chat Completions server."""

    provider_name = "local_vllm"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        env: Mapping[str, str] | None = None,
        dotenv_path: str | Path | None = None,
    ) -> None:
        if env is None:
            load_dotenv(dotenv_path=dotenv_path, override=False)
            env = os.environ
        self.base_url = (
            base_url
            or env.get("HARNESS_MODEL_BASE_URL", "").strip()
            or "http://localhost:8000/v1"
        ).rstrip("/")
        self.api_key = (
            api_key or env.get("HARNESS_MODEL_API_KEY", "").strip() or "EMPTY"
        )

    def build_chat_model(
        self,
        spec: ModelSpec,
        *,
        temperature: float = 0.0,
        timeout: float | None = None,
        **model_kwargs: Any,
    ) -> ChatOpenAI:
        resolved_timeout = timeout if timeout is not None else spec.timeout_seconds
        params: dict[str, Any] = {
            "base_url": self.base_url,
            "api_key": SecretStr(self.api_key),
            "model": spec.model_id,
            "temperature": temperature,
            "timeout": resolved_timeout,
            "max_retries": 0,
            "use_responses_api": False,
        }
        if spec.max_tokens is not None:
            params["max_tokens"] = spec.max_tokens
        params.update(model_kwargs)
        return ChatOpenAI(**params)

    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        return _probe_models_endpoint(
            self.provider_name,
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=timeout,
        )


class OpenRouterProvider(BaseModelProvider):
    """Adapter for OpenRouter using ``OPENROUTER_API_KEY`` from the environment."""

    provider_name = "openrouter"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        env: Mapping[str, str] | None = None,
        dotenv_path: str | Path | None = None,
        app_title: str = "Harness Lab",
    ) -> None:
        if env is None:
            load_dotenv(dotenv_path=dotenv_path, override=False)
            env = os.environ
        self.base_url = (
            base_url
            or env.get("OPENROUTER_BASE_URL", "").strip()
            or "https://openrouter.ai/api/v1"
        ).rstrip("/")
        self._api_key = (
            api_key if api_key is not None else env.get("OPENROUTER_API_KEY", "")
        ).strip()
        self.app_title = app_title

    def _require_api_key(self) -> str:
        if not self._api_key:
            raise ProviderExecutionError(
                "OPENROUTER_API_KEY is not configured. Set it in your environment or .env.",
                category=ErrorCategory.AUTH,
                provider=self.provider_name,
            )
        return self._api_key

    def build_chat_model(
        self,
        spec: ModelSpec,
        *,
        temperature: float = 0.0,
        timeout: float | None = None,
        **model_kwargs: Any,
    ) -> ChatOpenAI:
        api_key = self._require_api_key()
        resolved_timeout = timeout if timeout is not None else spec.timeout_seconds
        params: dict[str, Any] = {
            "base_url": self.base_url,
            "api_key": SecretStr(api_key),
            "model": spec.model_id,
            "temperature": temperature,
            "timeout": resolved_timeout,
            "max_retries": 0,
            "use_responses_api": False,
            "default_headers": {"X-Title": self.app_title},
        }
        if spec.max_tokens is not None:
            params["max_tokens"] = spec.max_tokens
        params.update(model_kwargs)
        return ChatOpenAI(**params)

    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return _probe_models_endpoint(
            self.provider_name,
            f"{self.base_url}/models",
            headers=headers,
            timeout=timeout,
        )


class ProviderRegistry:
    """Registry mapping provider names to concrete ``BaseModelProvider`` adapters."""

    def __init__(self, providers: list[BaseModelProvider] | None = None) -> None:
        self._providers: dict[str, BaseModelProvider] = {}
        for provider in providers or []:
            self.register(provider)

    def register(self, provider: BaseModelProvider) -> None:
        self._providers[provider.provider_name] = provider

    def get(self, provider_name: str) -> BaseModelProvider:
        if provider_name not in self._providers:
            raise KeyError(f"Provider not registered: {provider_name!r}")
        return self._providers[provider_name]

    def list_providers(self) -> list[str]:
        return list(self._providers.keys())
