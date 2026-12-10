"""Application service layer coordinating requests with the Model Gateway."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import status

from gateway import (
    GenerationBudget,
    ModelGateway,
    ModelSpec,
    RoutingError,
    RoutingStrategy,
    TaskRequirements,
    redact_gateway_secrets,
)

from .config import APISettings
from .errors import APIRequestTimeoutError, ServiceNotReadyError
from .schemas import (
    AgentExecutionMetadata,
    AgentRunRequest,
    AgentRunResponse,
    ComponentStatus,
    HealthResponse,
    ReadinessResponse,
)


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_gateway_secrets(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v) for v in value]
    return value


class AgentAPIService:
    """Thin service facade separating FastAPI HTTP transport from Model Gateway logic."""

    def __init__(
        self,
        settings: APISettings,
        gateway: ModelGateway | None = None,
    ) -> None:
        self.settings = settings
        self.gateway: ModelGateway | None = gateway
        self.initialized: bool = False

    def startup(self) -> None:
        """Initialize the Model Gateway if not already injected."""
        if self.gateway is None:
            budget = (
                GenerationBudget(max_calls=self.settings.gateway_max_calls)
                if self.settings.gateway_max_calls is not None
                else None
            )
            self.gateway = ModelGateway(
                budget=budget,
                allow_hybrid_deterministic_fallback=self.settings.allow_hybrid_fallback,
                dotenv_path=self.settings.dotenv_path,
            )
        self.initialized = True

    def shutdown(self) -> None:
        """Mark service uninitialized on application shutdown."""
        self.initialized = False

    def get_health(self) -> HealthResponse:
        """Return application liveness independent of provider availability."""
        return HealthResponse(
            status="ok",
            app_name=self.settings.app_name,
            version=self.settings.api_version,
            environment=self.settings.environment,
        )

    async def get_readiness(self, *, request_id: str) -> tuple[int, ReadinessResponse]:
        """Check API, gateway, and provider availability without model generation."""
        components: dict[str, ComponentStatus] = {
            "api": ComponentStatus(
                status="healthy" if self.initialized else "unhealthy",
                details={"environment": self.settings.environment},
            )
        }

        if not self.initialized or self.gateway is None:
            components["gateway"] = ComponentStatus(
                status="unhealthy",
                details={"reason": "ModelGateway is not initialized."},
            )
            return (
                status.HTTP_503_SERVICE_UNAVAILABLE,
                ReadinessResponse(
                    status="not_ready",
                    request_id=request_id,
                    components=components,
                ),
            )

        registered_models = self.gateway.registry.list_models()
        if not registered_models:
            components["gateway"] = ComponentStatus(
                status="unhealthy",
                details={"reason": "ModelRegistry contains no models."},
            )
            return (
                status.HTTP_503_SERVICE_UNAVAILABLE,
                ReadinessResponse(
                    status="not_ready",
                    request_id=request_id,
                    components=components,
                ),
            )

        components["gateway"] = ComponentStatus(
            status="healthy",
            details={
                "registered_models": len(registered_models),
                "registered_providers": self.gateway.providers.list_providers(),
            },
        )

        reports = await asyncio.to_thread(
            self.gateway.probe_providers,
            timeout=self.settings.readiness_probe_timeout_seconds,
            sync_registry=True,
        )

        reachable_count = 0
        for provider_name, report in reports.items():
            if report.reachable:
                reachable_count += 1
            details: dict[str, Any] = {
                "reachable": report.reachable,
                "models_count": len(report.models_found),
                "latency_ms": report.latency_ms,
            }
            if report.error_category is not None:
                details["error_category"] = report.error_category.value
            if report.error_message:
                details["error"] = redact_gateway_secrets(report.error_message)
            components[f"provider:{provider_name}"] = ComponentStatus(
                status="healthy" if report.reachable else "unhealthy",
                details=details,
            )

        if not reports or reachable_count == 0:
            return (
                status.HTTP_503_SERVICE_UNAVAILABLE,
                ReadinessResponse(
                    status="not_ready",
                    request_id=request_id,
                    components=components,
                ),
            )

        overall_status = "ready" if reachable_count == len(reports) else "degraded"
        return (
            status.HTTP_200_OK,
            ReadinessResponse(
                status=overall_status,
                request_id=request_id,
                components=components,
            ),
        )

    def _resolve_model_preference(
        self,
        gateway: ModelGateway,
        request: AgentRunRequest,
    ) -> str | None:
        if request.model is None:
            return None

        candidate = request.model
        all_specs = gateway.registry.list_models()
        matched: ModelSpec | None = None

        for spec in all_specs:
            if spec.model_key == candidate:
                matched = spec
                break

        if matched is None:
            for spec in all_specs:
                if spec.model_id == candidate and (
                    request.provider is None or spec.provider == request.provider
                ):
                    matched = spec
                    break

        if matched is None:
            raise RoutingError(
                f"Requested model {candidate!r} is not registered"
                + (f" for provider {request.provider!r}." if request.provider else "."),
                rejected_models={
                    spec.model_key: [f"does not match requested model={candidate!r}"]
                    for spec in all_specs
                },
            )

        if request.provider is not None and matched.provider != request.provider:
            raise RoutingError(
                f"Requested model {candidate!r} belongs to provider {matched.provider!r}, "
                f"not {request.provider!r}.",
                rejected_models={
                    matched.model_key: [
                        f"provider={matched.provider!r} != requested provider={request.provider!r}"
                    ]
                },
            )

        if request.requires_tools and not matched.supports_tools:
            raise RoutingError(
                f"Requested model {matched.model_key!r} does not support tool calling.",
                rejected_models={
                    matched.model_key: ["tool calling required but unsupported"]
                },
            )

        return matched.model_key

    async def run_agent(
        self,
        request: AgentRunRequest,
        *,
        request_id: str,
    ) -> AgentRunResponse:
        """Execute an agent task through the Model Gateway with bounded timeout."""
        if not self.initialized or self.gateway is None:
            raise ServiceNotReadyError("API service or ModelGateway is not initialized.")

        gateway = self.gateway
        resolved_model_key = self._resolve_model_preference(gateway, request)
        requirements = TaskRequirements(
            requires_tools=bool(request.requires_tools),
            allowed_providers=(
                frozenset({request.provider}) if request.provider is not None else None
            ),
            preferred_provider=request.provider,
        )

        timeout_s = self.settings.request_timeout_seconds
        started = time.perf_counter()

        def _invoke() -> Any:
            return gateway.run_agent(
                request.input,
                model_key=resolved_model_key,
                strategy=request.strategy,
                requirements=requirements,
                timeout=timeout_s,
                max_tokens=request.max_output_tokens,
            )

        try:
            gw_result = await asyncio.wait_for(
                asyncio.to_thread(_invoke),
                timeout=timeout_s,
            )
        except TimeoutError as exc:
            raise APIRequestTimeoutError(timeout_s) from exc

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        agent_meta = gw_result.agent_result.metadata
        record = gw_result.record

        exec_meta = AgentExecutionMetadata(
            model_invocation_count=int(agent_meta.get("model_invocation_count", record.generation_calls)),
            tool_invocation_count=int(agent_meta.get("tool_invocation_count", len(record.tool_calls))),
            tool_invoked=record.tool_invoked,
            invoked_tool_names=list(record.invoked_tool_names),
            tool_calls=_sanitize_value(record.tool_calls),
            tool_results=_sanitize_value(record.tool_results),
            token_usage=dict(record.token_usage),
            routing_rationale=[
                redact_gateway_secrets(line) for line in gw_result.decision.rationale
            ],
            rejected_models=_sanitize_value(gw_result.decision.rejected_models),
            fallback_used=gw_result.decision.fallback_used,
            request_metadata=_sanitize_value(request.metadata),
        )

        return AgentRunResponse(
            request_id=request_id,
            status="completed",
            output=redact_gateway_secrets(gw_result.agent_result.response),
            selected_provider=record.provider,
            selected_model=record.model_id,
            routing_strategy=gw_result.decision.strategy.value,
            execution_duration_ms=elapsed_ms,
            metadata=exec_meta,
        )
