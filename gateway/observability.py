"""Structured gateway logging, call-budget enforcement, and callback hooks."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage

from .errors import BudgetExceededError, ErrorCategory, redact_gateway_secrets


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class GenerationBudget:
    """Thread-safe counter enforcing a hard cap on live model-generation calls."""

    def __init__(self, max_calls: int | None = None) -> None:
        if max_calls is not None and max_calls < 0:
            raise ValueError("max_calls must be non-negative.")
        self._lock = threading.Lock()
        self.max_calls = max_calls
        self.used_calls: int = 0
        self.events: list[dict[str, Any]] = []

    @property
    def remaining_calls(self) -> int | None:
        if self.max_calls is None:
            return None
        with self._lock:
            return max(0, self.max_calls - self.used_calls)

    def consume(
        self,
        *,
        purpose: str,
        provider: str | None = None,
        model_id: str | None = None,
    ) -> int:
        with self._lock:
            if self.max_calls is not None and self.used_calls >= self.max_calls:
                raise BudgetExceededError(self.used_calls, self.max_calls)
            self.used_calls += 1
            call_num = self.used_calls
            self.events.append(
                {
                    "call_number": call_num,
                    "timestamp": _utc_now_iso(),
                    "purpose": purpose,
                    "provider": provider,
                    "model_id": model_id,
                }
            )
            return call_num


@dataclass(frozen=True)
class GatewayExecutionRecord:
    """Structured audit log entry for one routed gateway request."""

    request_id: str
    timestamp: str
    provider: str
    model_key: str
    model_id: str
    strategy: str
    rationale: list[str]
    latency_ms: float
    outcome: str
    generation_calls: int = 0
    error_category: ErrorCategory | None = None
    error_message: str | None = None
    tool_invoked: bool = False
    invoked_tool_names: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    token_usage: dict[str, int] = field(default_factory=dict)
    fallback_used: bool = False
    rejected_models: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model_key": self.model_key,
            "model_id": self.model_id,
            "strategy": self.strategy,
            "rationale": list(self.rationale),
            "latency_ms": self.latency_ms,
            "outcome": self.outcome,
            "generation_calls": self.generation_calls,
            "error_category": (
                self.error_category.value if self.error_category is not None else None
            ),
            "error_message": (
                redact_gateway_secrets(self.error_message)
                if self.error_message is not None
                else None
            ),
            "tool_invoked": self.tool_invoked,
            "invoked_tool_names": list(self.invoked_tool_names),
            "tool_calls": list(self.tool_calls),
            "tool_results": list(self.tool_results),
            "token_usage": dict(self.token_usage),
            "fallback_used": self.fallback_used,
            "rejected_models": dict(self.rejected_models),
        }


class GatewayCallbackHandler(BaseCallbackHandler):
    """Enforces generation budget and captures raw provider errors per LLM call."""

    def __init__(
        self,
        *,
        provider: str,
        model_id: str,
        purpose: str = "agent_generation",
        budget: GenerationBudget | None = None,
    ) -> None:
        super().__init__()
        self.provider = provider
        self.model_id = model_id
        self.purpose = purpose
        self.budget = budget
        self.calls_started: int = 0
        self.last_raw_error: BaseException | None = None

    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if self.budget is not None:
            self.budget.consume(
                purpose=self.purpose,
                provider=self.provider,
                model_id=self.model_id,
            )
        self.calls_started += 1

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self.last_raw_error = error
