"""Model Gateway integrating model registry, routing, providers, and Deep Agents."""

from __future__ import annotations

import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool

from .errors import (
    BudgetExceededError,
    ClassificationError,
    ErrorCategory,
    GatewayError,
    RoutingError,
    classify_provider_exception,
    redact_gateway_secrets,
    should_mark_unhealthy,
)
from .observability import (
    GatewayCallbackHandler,
    GatewayExecutionRecord,
    GenerationBudget,
)
from .providers import (
    LocalVLLMProvider,
    OpenRouterProvider,
    ProviderHealthReport,
    ProviderRegistry,
)
from .registry import HealthStatus, ModelRegistry, ModelSpec, build_default_registry
from .routing import (
    DeterministicRouter,
    HybridRouter,
    RoutingDecision,
    RoutingStrategy,
    SemanticClassifier,
    SemanticRouter,
    TaskRequirements,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime.deep_agents import (  # noqa: E402
    AgentExecutionResult,
    ExecutionTrace,
    execute_task,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class GatewayAgentResult:
    """Combined routing decision, P0 agent execution result, and gateway log record."""

    decision: RoutingDecision
    agent_result: AgentExecutionResult
    record: GatewayExecutionRecord


class ModelGateway:
    """Model-agnostic gateway bridging Deep Agents and configured model providers."""

    def __init__(
        self,
        *,
        registry: ModelRegistry | None = None,
        providers: ProviderRegistry | None = None,
        classifier_model: BaseChatModel | None = None,
        classifier_model_key: str = "local-vllm/qwen2.5-1.5b-awq",
        budget: GenerationBudget | None = None,
        allow_hybrid_deterministic_fallback: bool = False,
        dotenv_path: str | Path | None = None,
    ) -> None:
        self.registry = registry or build_default_registry()
        if providers is not None:
            self.providers = providers
        else:
            env_path = dotenv_path or (REPO_ROOT / ".env")
            self.providers = ProviderRegistry(
                [
                    LocalVLLMProvider(dotenv_path=env_path),
                    OpenRouterProvider(dotenv_path=env_path),
                ]
            )
        self._explicit_classifier_model = classifier_model
        self.classifier_model_key = classifier_model_key
        self.budget = budget
        self.allow_hybrid_deterministic_fallback = allow_hybrid_deterministic_fallback
        self.execution_logs: list[GatewayExecutionRecord] = []

        self._deterministic_router = DeterministicRouter(self.registry)

    def _get_classifier(self) -> SemanticClassifier:
        if self._explicit_classifier_model is not None:
            return SemanticClassifier(
                self._explicit_classifier_model,
                budget=self.budget,
            )
        spec = self.registry.get(self.classifier_model_key)
        provider = self.providers.get(spec.provider)
        model = provider.build_chat_model(spec, temperature=0.0)
        return SemanticClassifier(
            model,
            provider_name=spec.provider,
            model_id=spec.model_id,
            budget=self.budget,
        )

    def probe_providers(
        self,
        *,
        timeout: float = 5.0,
        sync_registry: bool = True,
    ) -> dict[str, ProviderHealthReport]:
        """Check connectivity of all registered providers using 0 generation calls."""
        reports: dict[str, ProviderHealthReport] = {}
        for provider_name in self.providers.list_providers():
            provider = self.providers.get(provider_name)
            report = provider.check_health(timeout=timeout)
            reports[provider_name] = report

            if sync_registry:
                for spec in self.registry.list_models(provider=provider_name):
                    if not report.reachable:
                        self.registry.mark_health(
                            spec.model_key,
                            HealthStatus.UNHEALTHY,
                            available=False,
                            error=report.error_message,
                            latency_ms=report.latency_ms,
                        )
                    elif report.models_found and spec.model_id not in report.models_found:
                        self.registry.mark_health(
                            spec.model_key,
                            HealthStatus.UNHEALTHY,
                            available=False,
                            error=f"Model {spec.model_id!r} not listed by {provider_name}",
                            latency_ms=report.latency_ms,
                        )
                    else:
                        self.registry.mark_health(
                            spec.model_key,
                            HealthStatus.HEALTHY,
                            available=True,
                            error=None,
                        )
        return reports

    def route(
        self,
        task: str,
        *,
        strategy: RoutingStrategy | str = RoutingStrategy.DETERMINISTIC,
        requirements: TaskRequirements | None = None,
    ) -> RoutingDecision:
        """Select a model using the requested routing strategy."""
        resolved_strategy = (
            strategy
            if isinstance(strategy, RoutingStrategy)
            else RoutingStrategy(strategy)
        )
        if resolved_strategy == RoutingStrategy.DETERMINISTIC:
            return self._deterministic_router.route(requirements)

        classifier = self._get_classifier()
        if resolved_strategy == RoutingStrategy.SEMANTIC:
            return SemanticRouter(self.registry, classifier).route(task)

        return HybridRouter(
            self.registry,
            classifier,
            allow_deterministic_fallback=self.allow_hybrid_deterministic_fallback,
        ).route(task, requirements)

    def build_model(
        self,
        spec_or_key: ModelSpec | str,
        *,
        temperature: float = 0.0,
        timeout: float | None = None,
        **model_kwargs: Any,
    ) -> BaseChatModel:
        spec = (
            spec_or_key
            if isinstance(spec_or_key, ModelSpec)
            else self.registry.get(spec_or_key)
        )
        provider = self.providers.get(spec.provider)
        return provider.build_chat_model(
            spec,
            temperature=temperature,
            timeout=timeout,
            **model_kwargs,
        )

    def resolve_decision(
        self,
        task: str,
        *,
        model_key: str | None = None,
        strategy: RoutingStrategy | str = RoutingStrategy.DETERMINISTIC,
        requirements: TaskRequirements | None = None,
    ) -> RoutingDecision:
        """Step 1 of two-step context flow: resolve routing decision without executing."""
        return self._resolve_target(
            task,
            model_key=model_key,
            strategy=strategy,
            requirements=requirements,
        )

    def _resolve_target(
        self,
        task: str,
        *,
        model_key: str | None,
        strategy: RoutingStrategy | str,
        requirements: TaskRequirements | None,
    ) -> RoutingDecision:
        if model_key is not None:
            spec = self.registry.get(model_key)
            if not spec.available or spec.health_status == HealthStatus.UNHEALTHY:
                raise RoutingError(
                    f"Explicitly requested model {model_key!r} is unavailable "
                    f"(available={spec.available}, health={spec.health_status.value}).",
                    rejected_models={
                        model_key: [
                            f"available={spec.available}, health={spec.health_status.value}"
                        ]
                    },
                )
            resolved_strategy = (
                strategy
                if isinstance(strategy, RoutingStrategy)
                else RoutingStrategy(strategy)
            )
            return RoutingDecision(
                strategy=resolved_strategy,
                selected_model=spec,
                rationale=[f"Explicit model_key override selected {model_key}."],
            )
        return self.route(task, strategy=strategy, requirements=requirements)

    def invoke_direct(
        self,
        prompt: str,
        *,
        model_key: str | None = None,
        strategy: RoutingStrategy | str = RoutingStrategy.DETERMINISTIC,
        requirements: TaskRequirements | None = None,
        temperature: float = 0.0,
        timeout: float | None = None,
    ) -> tuple[AIMessage, GatewayExecutionRecord]:
        """Run a single direct chat-model request through the gateway."""
        request_id = f"gw-{uuid.uuid4().hex[:12]}"
        decision = self._resolve_target(
            prompt,
            model_key=model_key,
            strategy=strategy,
            requirements=requirements,
        )
        spec = decision.selected_model
        started = time.perf_counter()

        try:
            chat_model = self.build_model(
                spec, temperature=temperature, timeout=timeout
            )
            if self.budget is not None:
                self.budget.consume(
                    purpose="direct_inference",
                    provider=spec.provider,
                    model_id=spec.model_id,
                )
            raw_msg = chat_model.invoke([HumanMessage(content=prompt)])
        except BudgetExceededError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            record = GatewayExecutionRecord(
                request_id=request_id,
                timestamp=_utc_now_iso(),
                provider=spec.provider,
                model_key=spec.model_key,
                model_id=spec.model_id,
                strategy=decision.strategy.value,
                rationale=decision.rationale,
                latency_ms=latency_ms,
                outcome="error",
                generation_calls=0,
                error_category=exc.category,
                error_message=str(exc),
                fallback_used=decision.fallback_used,
                rejected_models=decision.rejected_models,
            )
            self.execution_logs.append(record)
            raise
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            classified = classify_provider_exception(
                exc, provider=spec.provider, model_id=spec.model_id
            )
            if should_mark_unhealthy(classified.category):
                self.registry.mark_health(
                    spec.model_key,
                    HealthStatus.UNHEALTHY,
                    error=str(classified),
                    latency_ms=latency_ms,
                )
            record = GatewayExecutionRecord(
                request_id=request_id,
                timestamp=_utc_now_iso(),
                provider=spec.provider,
                model_key=spec.model_key,
                model_id=spec.model_id,
                strategy=decision.strategy.value,
                rationale=decision.rationale,
                latency_ms=latency_ms,
                outcome="error",
                generation_calls=1,
                error_category=classified.category,
                error_message=str(classified),
                fallback_used=decision.fallback_used,
                rejected_models=decision.rejected_models,
            )
            self.execution_logs.append(record)
            raise classified from None

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        usage = getattr(raw_msg, "usage_metadata", None)
        token_usage = (
            {
                k: usage[k]
                for k in ("input_tokens", "output_tokens", "total_tokens")
                if isinstance(usage.get(k), int)
            }
            if isinstance(usage, dict)
            else {}
        )
        record = GatewayExecutionRecord(
            request_id=request_id,
            timestamp=_utc_now_iso(),
            provider=spec.provider,
            model_key=spec.model_key,
            model_id=spec.model_id,
            strategy=decision.strategy.value,
            rationale=decision.rationale,
            latency_ms=latency_ms,
            outcome="success",
            generation_calls=1,
            token_usage=token_usage,
            fallback_used=decision.fallback_used,
            rejected_models=decision.rejected_models,
        )
        self.execution_logs.append(record)
        return raw_msg, record

    def run_agent(
        self,
        task: str,
        *,
        history: Sequence[Mapping[str, str]] | None = None,
        model_key: str | None = None,
        strategy: RoutingStrategy | str = RoutingStrategy.DETERMINISTIC,
        requirements: TaskRequirements | None = None,
        decision: RoutingDecision | None = None,
        tools: Sequence[BaseTool | Callable[..., Any]] | None = None,
        system_prompt: str | None = None,
        trace: ExecutionTrace | None = None,
        temperature: float = 0.0,
        timeout: float | None = None,
        max_tokens: int | None = None,
    ) -> GatewayAgentResult:
        """Route a task and run the existing P0 Deep Agents runtime through the gateway."""
        request_id = f"gw-{uuid.uuid4().hex[:12]}"
        resolved_decision = (
            decision
            if decision is not None
            else self._resolve_target(
                task,
                model_key=model_key,
                strategy=strategy,
                requirements=requirements,
            )
        )
        spec = resolved_decision.selected_model
        gw_callback = GatewayCallbackHandler(
            provider=spec.provider,
            model_id=spec.model_id,
            purpose="deep_agent_execution",
            budget=self.budget,
        )

        started = time.perf_counter()
        try:
            model_kwargs = {"max_tokens": max_tokens} if max_tokens is not None else {}
            chat_model = self.build_model(
                spec,
                temperature=temperature,
                timeout=timeout,
                **model_kwargs,
            )
            active_trace = trace or ExecutionTrace(
                task=task, model_name=spec.model_id
            )
            agent_result = execute_task(
                task,
                history=history,
                model=chat_model,
                tools=tools,
                system_prompt=system_prompt,
                config={"callbacks": [gw_callback]},
                trace=active_trace,
            )
        except BudgetExceededError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            record = GatewayExecutionRecord(
                request_id=request_id,
                timestamp=_utc_now_iso(),
                provider=spec.provider,
                model_key=spec.model_key,
                model_id=spec.model_id,
                strategy=resolved_decision.strategy.value,
                rationale=resolved_decision.rationale,
                latency_ms=latency_ms,
                outcome="error",
                generation_calls=gw_callback.calls_started,
                error_category=exc.category,
                error_message=str(exc),
                fallback_used=resolved_decision.fallback_used,
                rejected_models=resolved_decision.rejected_models,
            )
            self.execution_logs.append(record)
            raise
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            raw_exc = gw_callback.last_raw_error or exc
            if isinstance(raw_exc, BudgetExceededError):
                classified: GatewayError = raw_exc
            else:
                classified = classify_provider_exception(
                    raw_exc, provider=spec.provider, model_id=spec.model_id
                )
                if should_mark_unhealthy(classified.category):
                    self.registry.mark_health(
                        spec.model_key,
                        HealthStatus.UNHEALTHY,
                        error=str(classified),
                        latency_ms=latency_ms,
                    )
            record = GatewayExecutionRecord(
                request_id=request_id,
                timestamp=_utc_now_iso(),
                provider=spec.provider,
                model_key=spec.model_key,
                model_id=spec.model_id,
                strategy=resolved_decision.strategy.value,
                rationale=resolved_decision.rationale,
                latency_ms=latency_ms,
                outcome="error",
                generation_calls=gw_callback.calls_started,
                error_category=classified.category,
                error_message=redact_gateway_secrets(str(classified)),
                fallback_used=resolved_decision.fallback_used,
                rejected_models=resolved_decision.rejected_models,
            )
            self.execution_logs.append(record)
            raise classified from None

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        meta = agent_result.metadata
        record = GatewayExecutionRecord(
            request_id=request_id,
            timestamp=_utc_now_iso(),
            provider=spec.provider,
            model_key=spec.model_key,
            model_id=spec.model_id,
            strategy=resolved_decision.strategy.value,
            rationale=resolved_decision.rationale,
            latency_ms=latency_ms,
            outcome="success",
            generation_calls=gw_callback.calls_started,
            tool_invoked=bool(meta.get("tool_invoked")),
            invoked_tool_names=list(meta.get("invoked_tool_names") or []),
            tool_calls=list(meta.get("tool_calls") or []),
            tool_results=list(meta.get("tool_results") or []),
            token_usage=dict(meta.get("token_usage") or {}),
            fallback_used=resolved_decision.fallback_used,
            rejected_models=resolved_decision.rejected_models,
        )
        self.execution_logs.append(record)
        return GatewayAgentResult(
            decision=resolved_decision,
            agent_result=agent_result,
            record=record,
        )
