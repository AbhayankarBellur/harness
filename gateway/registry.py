"""Model registry serving as the single source of truth for routing eligibility."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class HealthStatus(str, Enum):
    """Operational health status of a registered model."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class ToolCallingStatus(str, Enum):
    """Validation status for tool/function-calling capability."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class ModelPricing:
    """Token pricing per 1M tokens in USD (``None`` when unknown or self-hosted)."""

    input_per_1m_usd: float | None = None
    output_per_1m_usd: float | None = None

    @property
    def max_per_1m_usd(self) -> float | None:
        values = [v for v in (self.input_per_1m_usd, self.output_per_1m_usd) if v is not None]
        return max(values) if values else None

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float | None:
        if self.input_per_1m_usd is None or self.output_per_1m_usd is None:
            return None
        return round(
            (input_tokens / 1_000_000.0) * self.input_per_1m_usd
            + (output_tokens / 1_000_000.0) * self.output_per_1m_usd,
            8,
        )


@dataclass
class ModelSpec:
    """Metadata and operational constraints for one model endpoint."""

    model_key: str
    provider: str
    model_id: str
    capabilities: frozenset[str]
    context_window: int
    supports_tools: bool
    tool_calling_status: ToolCallingStatus = ToolCallingStatus.UNVERIFIED
    pricing: ModelPricing = field(default_factory=ModelPricing)
    available: bool = True
    health_status: HealthStatus = HealthStatus.HEALTHY
    timeout_seconds: float = 30.0
    max_tokens: int | None = None
    estimated_latency_ms: float | None = None
    constraints: dict[str, Any] = field(default_factory=dict)
    last_error: str | None = None
    last_checked_at: str | None = None

    def __post_init__(self) -> None:
        if self.context_window <= 0:
            raise ValueError(f"context_window must be positive for {self.model_key}")
        if self.timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive for {self.model_key}")
        if not self.supports_tools and self.tool_calling_status == ToolCallingStatus.VERIFIED:
            raise ValueError(
                f"{self.model_key}: tool_calling_status cannot be VERIFIED when supports_tools=False"
            )


class ModelRegistry:
    """In-memory registry of configured models and their live health state."""

    def __init__(self, models: list[ModelSpec] | None = None) -> None:
        self._models: dict[str, ModelSpec] = {}
        for spec in models or []:
            self.register(spec)

    def register(self, spec: ModelSpec) -> None:
        self._models[spec.model_key] = spec

    def get(self, model_key: str) -> ModelSpec:
        if model_key not in self._models:
            raise KeyError(f"Unknown model key in registry: {model_key!r}")
        return self._models[model_key]

    def list_models(self, *, provider: str | None = None) -> list[ModelSpec]:
        specs = list(self._models.values())
        if provider is not None:
            specs = [s for s in specs if s.provider == provider]
        return specs

    def mark_health(
        self,
        model_key: str,
        status: HealthStatus,
        *,
        available: bool | None = None,
        error: str | None = None,
        latency_ms: float | None = None,
    ) -> ModelSpec:
        spec = self.get(model_key)
        spec.health_status = status
        if available is not None:
            spec.available = available
        spec.last_error = error
        spec.last_checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if latency_ms is not None:
            spec.estimated_latency_ms = round(latency_ms, 2)
        return spec

    def mark_tool_calling_status(
        self,
        model_key: str,
        status: ToolCallingStatus,
    ) -> ModelSpec:
        spec = self.get(model_key)
        spec.tool_calling_status = status
        spec.supports_tools = status != ToolCallingStatus.UNSUPPORTED
        return spec

    @classmethod
    def from_dicts(cls, entries: list[dict[str, Any]]) -> ModelRegistry:
        """Build a ``ModelRegistry`` from configuration dictionaries."""
        specs: list[ModelSpec] = []
        for raw in entries:
            pricing_raw = raw.get("pricing") or {}
            pricing = ModelPricing(
                input_per_1m_usd=pricing_raw.get("input_per_1m_usd"),
                output_per_1m_usd=pricing_raw.get("output_per_1m_usd"),
            )
            specs.append(
                ModelSpec(
                    model_key=str(raw["model_key"]),
                    provider=str(raw["provider"]),
                    model_id=str(raw["model_id"]),
                    capabilities=frozenset(raw.get("capabilities") or ()),
                    context_window=int(raw["context_window"]),
                    supports_tools=bool(raw["supports_tools"]),
                    tool_calling_status=ToolCallingStatus(
                        raw.get("tool_calling_status", ToolCallingStatus.UNVERIFIED.value)
                    ),
                    pricing=pricing,
                    available=bool(raw.get("available", True)),
                    health_status=HealthStatus(
                        raw.get("health_status", HealthStatus.HEALTHY.value)
                    ),
                    timeout_seconds=float(raw.get("timeout_seconds", 30.0)),
                    max_tokens=raw.get("max_tokens"),
                    estimated_latency_ms=raw.get("estimated_latency_ms"),
                    constraints=dict(raw.get("constraints") or {}),
                )
            )
        return cls(specs)


def build_default_registry() -> ModelRegistry:
    """Return the default P1 registry with local vLLM and shortlisted OpenRouter models."""
    return ModelRegistry(
        [
            ModelSpec(
                model_key="local-vllm/qwen2.5-1.5b-awq",
                provider="local_vllm",
                model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                capabilities=frozenset(
                    {"chat", "tool_calling", "calculation", "classification", "fast", "general"}
                ),
                context_window=4096,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
                available=True,
                health_status=HealthStatus.HEALTHY,
                timeout_seconds=30.0,
                estimated_latency_ms=1500.0,
                constraints={
                    "deployment": "wsl_vllm",
                    "requires_tool_call_parser": "hermes",
                    "max_num_seqs": 2,
                    "notes": "Verified in P0 with Deep Agents (~2850 input tokens per turn).",
                },
            ),
            ModelSpec(
                model_key="openrouter/gemma-4-26b-a4b-free",
                provider="openrouter",
                model_id="google/gemma-4-26b-a4b-it:free",
                capabilities=frozenset(
                    {"chat", "tool_calling", "reasoning", "coding", "structured_output", "general"}
                ),
                context_window=262144,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.UNVERIFIED,
                pricing=ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
                available=True,
                health_status=HealthStatus.HEALTHY,
                timeout_seconds=30.0,
                max_tokens=1024,
                estimated_latency_ms=3000.0,
                constraints={
                    "tier": "free",
                    "daily_free_limit": 50,
                    "notes": "Free-tier candidate; tool calling must be verified live.",
                },
            ),
            ModelSpec(
                model_key="openrouter/gemma-4-31b-free",
                provider="openrouter",
                model_id="google/gemma-4-31b-it:free",
                capabilities=frozenset(
                    {"chat", "tool_calling", "reasoning", "coding", "structured_output", "general"}
                ),
                context_window=262144,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.UNVERIFIED,
                pricing=ModelPricing(input_per_1m_usd=0.0, output_per_1m_usd=0.0),
                available=True,
                health_status=HealthStatus.HEALTHY,
                timeout_seconds=30.0,
                max_tokens=1024,
                estimated_latency_ms=3500.0,
                constraints={
                    "tier": "free",
                    "daily_free_limit": 50,
                    "notes": "Higher-capacity free-tier reasoning candidate.",
                },
            ),
            ModelSpec(
                model_key="openrouter/gpt-4.1-nano",
                provider="openrouter",
                model_id="openai/gpt-4.1-nano",
                capabilities=frozenset(
                    {"chat", "tool_calling", "reasoning", "coding", "structured_output", "fast", "general"}
                ),
                context_window=1047576,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(input_per_1m_usd=0.10, output_per_1m_usd=0.40),
                available=True,
                health_status=HealthStatus.HEALTHY,
                timeout_seconds=30.0,
                max_tokens=1024,
                estimated_latency_ms=1800.0,
                constraints={
                    "tier": "paid",
                    "notes": "Low-cost OpenAI nano model via OpenRouter; tool calling verified in P1.",
                },
            ),
            ModelSpec(
                model_key="openrouter/gemini-2.5-flash-lite",
                provider="openrouter",
                model_id="google/gemini-2.5-flash-lite",
                capabilities=frozenset(
                    {"chat", "tool_calling", "reasoning", "coding", "structured_output", "fast", "general"}
                ),
                context_window=1048576,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(input_per_1m_usd=0.10, output_per_1m_usd=0.40),
                available=True,
                health_status=HealthStatus.HEALTHY,
                timeout_seconds=30.0,
                max_tokens=1024,
                estimated_latency_ms=1800.0,
                constraints={
                    "tier": "paid",
                    "notes": "Low-cost Gemini Flash Lite model via OpenRouter; tool calling verified in P1.",
                },
            ),
        ]
    )
