"""Offline unit and integration tests for the P2 FastAPI foundation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from api import APISettings, create_app, load_api_settings
from gateway import (
    BaseModelProvider,
    ErrorCategory,
    GenerationBudget,
    ModelGateway,
    ModelPricing,
    ModelRegistry,
    ModelSpec,
    ProviderHealthReport,
    ProviderRegistry,
    ToolCallingStatus,
)


class ScriptedChatModel(BaseChatModel):
    """Deterministic fake BaseChatModel for offline API tests."""

    responses: list[AIMessage] = []
    raised_error: Any = None
    delay_seconds: float = 0.0
    model_name: str = "fake-api-model"
    _cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-api-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        if self.raised_error is not None:
            raise self.raised_error
        if self._cursor >= len(self.responses):
            raise IndexError("ScriptedChatModel ran out of scripted responses.")
        msg = self.responses[self._cursor]
        self._cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


class MockProvider(BaseModelProvider):
    """In-memory mock provider adapter."""

    def __init__(
        self,
        provider_name: str,
        models_by_id: dict[str, BaseChatModel] | None = None,
        *,
        reachable: bool = True,
        error_category: ErrorCategory | None = None,
        error_message: str | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.models_by_id = models_by_id or {}
        self.reachable = reachable
        self.error_category = error_category
        self.error_message = error_message
        self.build_calls: list[dict[str, Any]] = []

    def build_chat_model(
        self,
        spec: ModelSpec,
        *,
        temperature: float = 0.0,
        timeout: float | None = None,
        **model_kwargs: Any,
    ) -> BaseChatModel:
        self.build_calls.append(
            {
                "model_id": spec.model_id,
                "temperature": temperature,
                "timeout": timeout if timeout is not None else spec.timeout_seconds,
                "model_kwargs": dict(model_kwargs),
            }
        )
        return self.models_by_id[spec.model_id]

    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        return ProviderHealthReport(
            provider=self.provider_name,
            reachable=self.reachable,
            models_found=tuple(self.models_by_id.keys()) if self.reachable else (),
            latency_ms=2.5,
            error_category=self.error_category,
            error_message=self.error_message,
        )


def _build_mock_gateway(
    *,
    local_model: BaseChatModel | None = None,
    openrouter_model: BaseChatModel | None = None,
    classifier_model: BaseChatModel | None = None,
    local_reachable: bool = True,
    openrouter_reachable: bool = True,
    max_calls: int | None = None,
) -> ModelGateway:
    reg = ModelRegistry(
        [
            ModelSpec(
                model_key="local-vllm/qwen2.5-1.5b-awq",
                provider="local_vllm",
                model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                capabilities=frozenset({"chat", "tool_calling", "calculation", "fast"}),
                context_window=4096,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(0.0, 0.0),
                estimated_latency_ms=800.0,
            ),
            ModelSpec(
                model_key="openrouter/gpt-4.1-nano",
                provider="openrouter",
                model_id="openai/gpt-4.1-nano",
                capabilities=frozenset({"chat", "tool_calling", "reasoning", "coding"}),
                context_window=128000,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(0.1, 0.4),
                estimated_latency_ms=2000.0,
            ),
        ]
    )
    default_local = local_model or ScriptedChatModel(
        model_name="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_local_1",
                        "name": "calculate_total",
                        "args": {"unit_price": 250, "quantity": 12},
                    }
                ],
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            AIMessage(
                content="The total cost is 3000.",
                usage_metadata={"input_tokens": 130, "output_tokens": 12, "total_tokens": 142},
            ),
        ],
    )
    default_or = openrouter_model or ScriptedChatModel(
        model_name="openai/gpt-4.1-nano",
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_or_1",
                        "name": "calculate_total",
                        "args": {"unit_price": 250, "quantity": 12},
                    }
                ],
            ),
            AIMessage(content="OpenRouter total is 3000."),
        ],
    )
    providers = ProviderRegistry(
        [
            MockProvider(
                "local_vllm",
                {"Qwen/Qwen2.5-1.5B-Instruct-AWQ": default_local},
                reachable=local_reachable,
                error_category=None if local_reachable else ErrorCategory.CONNECTION,
                error_message=None if local_reachable else "Connection refused",
            ),
            MockProvider(
                "openrouter",
                {"openai/gpt-4.1-nano": default_or},
                reachable=openrouter_reachable,
                error_category=None if openrouter_reachable else ErrorCategory.CONNECTION,
                error_message=None if openrouter_reachable else "Unreachable",
            ),
        ]
    )
    budget = GenerationBudget(max_calls=max_calls) if max_calls is not None else None
    return ModelGateway(
        registry=reg,
        providers=providers,
        classifier_model=classifier_model,
        budget=budget,
    )


# ---------------------------------------------------------------------------
# 1. Config, startup/shutdown, OpenAPI, & liveness
# ---------------------------------------------------------------------------


def test_load_api_settings_defaults_and_validation() -> None:
    defaults = load_api_settings(env={})
    assert defaults.app_name == "Harness Lab API"
    assert defaults.port == 8080
    assert defaults.request_timeout_seconds == 30.0

    with pytest.raises(ValueError, match="HARNESS_API_PORT"):
        load_api_settings(env={"HARNESS_API_PORT": "99999"})

    with pytest.raises(ValueError, match="HARNESS_API_REQUEST_TIMEOUT"):
        load_api_settings(env={"HARNESS_API_REQUEST_TIMEOUT": "-5"})

    with pytest.raises(ValueError, match="HARNESS_API_LOG_LEVEL"):
        load_api_settings(env={"HARNESS_API_LOG_LEVEL": "VERBOSE"})


def _test_settings(tmp_path: Path, **overrides: Any) -> APISettings:
    return APISettings(
        database_url=f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}",
        **overrides,
    )


def test_app_lifespan_liveness_and_openapi(tmp_path: Path) -> None:
    gw = _build_mock_gateway()
    app = create_app(settings=_test_settings(tmp_path), gateway=gw)
    assert app.state.service.initialized is False

    with TestClient(app) as client:
        assert app.state.service.initialized is True
        res = client.get("/health")
        assert res.status_code == 200
        assert res.headers["X-Request-ID"].startswith("req-")
        assert res.json() == {
            "status": "ok",
            "app_name": "Harness Lab API",
            "version": "0.3.0",
            "environment": "development",
        }

        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        paths = openapi.json()["paths"]
        assert "/health" in paths
        assert "/health/ready" in paths
        assert "/v1/agent/run" in paths
        assert client.get("/docs").status_code == 200

    assert app.state.service.initialized is False


# ---------------------------------------------------------------------------
# 2. Readiness endpoint & provider outage distinction
# ---------------------------------------------------------------------------


def test_readiness_all_healthy_degraded_and_all_unhealthy(tmp_path: Path) -> None:
    # All healthy -> 200 ready
    app_ok = create_app(settings=_test_settings(tmp_path), gateway=_build_mock_gateway())
    with TestClient(app_ok) as client:
        r = client.get("/health/ready")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ready"
        assert body["components"]["api"]["status"] == "healthy"
        assert body["components"]["database"]["status"] == "healthy"
        assert body["components"]["gateway"]["status"] == "healthy"
        assert body["components"]["provider:local_vllm"]["status"] == "healthy"
        assert body["components"]["provider:openrouter"]["status"] == "healthy"

    # One provider down -> 200 degraded
    app_deg = create_app(
        settings=_test_settings(tmp_path),
        gateway=_build_mock_gateway(openrouter_reachable=False),
    )
    with TestClient(app_deg) as client:
        r = client.get("/health/ready")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "degraded"
        assert body["components"]["provider:local_vllm"]["status"] == "healthy"
        assert body["components"]["provider:openrouter"]["status"] == "unhealthy"

    # All providers down -> 503 not_ready (API and gateway remain healthy!)
    app_down = create_app(
        settings=_test_settings(tmp_path),
        gateway=_build_mock_gateway(local_reachable=False, openrouter_reachable=False),
    )
    with TestClient(app_down) as client:
        r = client.get("/health/ready")
        assert r.status_code == 503
        body = r.json()
        assert body["status"] == "not_ready"
        assert body["components"]["api"]["status"] == "healthy"
        assert body["components"]["gateway"]["status"] == "healthy"
        assert body["components"]["provider:local_vllm"]["status"] == "unhealthy"


# ---------------------------------------------------------------------------
# 3. Valid agent run, routing strategies, & provider/model preferences
# ---------------------------------------------------------------------------


def test_agent_run_deterministic_and_request_id_propagation(tmp_path: Path) -> None:
    app = create_app(settings=_test_settings(tmp_path), gateway=_build_mock_gateway())
    with TestClient(app) as client:
        res = client.post(
            "/v1/agent/run",
            headers={"X-Request-ID": "client-trace-42"},
            json={
                "input": "Calculate total cost of 12 items priced at 250 each.",
                "strategy": "deterministic",
                "provider": "local_vllm",
                "requires_tools": True,
                "max_output_tokens": 256,
                "metadata": {"source": "unit-test"},
            },
        )

    assert res.status_code == 200
    assert res.headers["X-Request-ID"] == "client-trace-42"
    data = res.json()
    assert data["request_id"] == "client-trace-42"
    assert data["status"] == "completed"
    assert "3000" in data["output"]
    assert data["selected_provider"] == "local_vllm"
    assert data["selected_model"] == "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    assert data["routing_strategy"] == "deterministic"
    assert data["execution_duration_ms"] >= 0
    assert data["metadata"]["tool_invoked"] is True
    assert data["metadata"]["invoked_tool_names"] == ["calculate_total"]
    assert data["metadata"]["model_invocation_count"] == 2
    assert data["metadata"]["request_metadata"] == {"source": "unit-test"}
    assert "messages" not in data
    assert "trace" not in data


def test_agent_run_semantic_and_hybrid_strategies_and_provider_preference(
    tmp_path: Path,
) -> None:
    cls_payload = json.dumps(
        {
            "task_category": "reasoning",
            "complexity": "high",
            "reasoning_required": True,
            "tools_required": True,
            "estimated_context_tokens": 1000,
            "preferred_capability": "reasoning",
            "confidence": 0.95,
            "rationale": "Needs reasoning.",
        }
    )
    classifier = ScriptedChatModel(
        responses=[AIMessage(content=cls_payload), AIMessage(content=cls_payload)]
    )
    gw = _build_mock_gateway(classifier_model=classifier)
    app = create_app(settings=_test_settings(tmp_path), gateway=gw)

    with TestClient(app) as client:
        # Semantic selects openrouter/gpt-4.1-nano and preserves SemanticRouter rationale
        sem_res = client.post(
            "/v1/agent/run",
            json={
                "input": "Solve and calculate 12 * 250",
                "strategy": "semantic",
            },
        )
        assert sem_res.status_code == 200
        sem_body = sem_res.json()
        assert sem_body["selected_provider"] == "openrouter"
        assert sem_body["routing_strategy"] == "semantic"
        assert any(
            "Semantic classification:" in line
            for line in sem_body["metadata"]["routing_rationale"]
        )

        # Hybrid with explicit provider="local_vllm" enforces hard constraint
        hyb_res = client.post(
            "/v1/agent/run",
            json={
                "input": "Solve and calculate 12 * 250",
                "strategy": "hybrid",
                "provider": "local_vllm",
                "requires_tools": True,
            },
        )
        assert hyb_res.status_code == 200
        assert hyb_res.json()["selected_provider"] == "local_vllm"
        assert hyb_res.json()["routing_strategy"] == "hybrid"


# ---------------------------------------------------------------------------
# 4. Validation, gateway errors, timeout, & secret redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"input": "   "},
        {"input": "hi", "strategy": "unknown"},
        {"input": "hi", "provider": "invalid_provider"},
        {"input": "hi", "max_output_tokens": 0},
        {"input": "hi", "unexpected_field": True},
    ],
)
def test_invalid_payloads_return_422(tmp_path: Path, payload: dict[str, Any]) -> None:
    app = create_app(settings=_test_settings(tmp_path), gateway=_build_mock_gateway())
    with TestClient(app) as client:
        res = client.post("/v1/agent/run", json=payload)
    assert res.status_code == 422
    body = res.json()
    assert body["error"]["code"] == "validation_error"
    assert body["request_id"].startswith("req-")


def test_error_mapping_and_secret_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-or-secret-api-must-not-leak"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")

    # 503 unknown model / no eligible model
    app_route = create_app(settings=_test_settings(tmp_path), gateway=_build_mock_gateway())
    with TestClient(app_route) as client:
        r_503 = client.post(
            "/v1/agent/run",
            json={"input": "hello", "model": "nonexistent/model"},
        )
        assert r_503.status_code == 503
        assert r_503.json()["error"]["code"] == "no_eligible_model"

    # 503 provider auth error with secret redacted
    auth_err = openai.AuthenticationError(
        f"Invalid API key {secret}",
        response=httpx.Response(401, request=req),
        body=None,
    )
    gw_auth = _build_mock_gateway(local_model=ScriptedChatModel(raised_error=auth_err))
    with TestClient(create_app(settings=_test_settings(tmp_path), gateway=gw_auth)) as client:
        r_auth = client.post(
            "/v1/agent/run",
            json={"input": "hello", "provider": "local_vllm"},
        )
        assert r_auth.status_code == 503
        assert r_auth.json()["error"]["code"] == "provider_auth_error"
        assert secret not in r_auth.text
        assert "[REDACTED]" in r_auth.text

    # 504 provider timeout
    timeout_err = openai.APITimeoutError(request=req)
    gw_timeout = _build_mock_gateway(local_model=ScriptedChatModel(raised_error=timeout_err))
    with TestClient(create_app(settings=_test_settings(tmp_path), gateway=gw_timeout)) as client:
        r_to = client.post(
            "/v1/agent/run",
            json={"input": "hello", "provider": "local_vllm"},
        )
        assert r_to.status_code == 504
        assert r_to.json()["error"]["code"] == "provider_timeout"

    # 502 semantic classification error
    bad_cls = ScriptedChatModel(responses=[AIMessage(content="not-json")])
    gw_cls = _build_mock_gateway(classifier_model=bad_cls)
    with TestClient(create_app(settings=_test_settings(tmp_path), gateway=gw_cls)) as client:
        r_cls = client.post(
            "/v1/agent/run",
            json={"input": "hello", "strategy": "hybrid"},
        )
        assert r_cls.status_code == 502
        assert r_cls.json()["error"]["code"] == "semantic_classification_failed"

    # 500 unexpected internal error (no raw traceback/secret leaked)
    class BrokenGateway:
        registry = ModelRegistry([])

        def run_agent(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"Internal state leaked {secret}")

    app_500 = create_app(settings=_test_settings(tmp_path), gateway=BrokenGateway())  # type: ignore[arg-type]
    with TestClient(app_500, raise_server_exceptions=False) as client:
        r_500 = client.post("/v1/agent/run", json={"input": "hello"})
        assert r_500.status_code == 500
        assert r_500.json()["error"]["code"] == "internal_server_error"
        assert secret not in r_500.text
        assert "AssertionError" not in r_500.text


def test_api_level_request_timeout_returns_504(tmp_path: Path) -> None:
    slow_model = ScriptedChatModel(
        delay_seconds=0.4,
        responses=[AIMessage(content="too late")],
    )
    gw = _build_mock_gateway(local_model=slow_model)
    settings = _test_settings(tmp_path, request_timeout_seconds=0.1)
    with TestClient(create_app(settings=settings, gateway=gw)) as client:
        res = client.post(
            "/v1/agent/run",
            json={"input": "hello", "provider": "local_vllm"},
        )
    assert res.status_code == 504
    assert res.json()["error"]["code"] == "request_timeout"


def test_sync_gateway_execution_does_not_block_event_loop_and_forwards_timeouts(
    tmp_path: Path,
) -> None:
    import asyncio
    import httpx as real_httpx

    slow_local = ScriptedChatModel(
        delay_seconds=0.25,
        model_name="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        responses=[AIMessage(content="Completed after worker delay.")],
    )
    gw = _build_mock_gateway(local_model=slow_local, max_calls=5)
    settings = _test_settings(tmp_path, request_timeout_seconds=12.5)
    app = create_app(settings=settings, gateway=gw)

    async def _run_concurrent() -> tuple[real_httpx.Response, real_httpx.Response, float]:
        async with app.router.lifespan_context(app):
            transport = real_httpx.ASGITransport(app=app)
            async with real_httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as async_client:
                # Health and readiness must consume zero generation calls
                health_pre = await async_client.get("/health")
                ready_pre = await async_client.get("/health/ready")
                assert health_pre.status_code == 200
                assert ready_pre.status_code == 200
                assert gw.budget is not None
                assert gw.budget.used_calls == 0

                agent_task = asyncio.create_task(
                    async_client.post(
                        "/v1/agent/run",
                        json={
                            "input": "hello",
                            "provider": "local_vllm",
                            "max_output_tokens": 128,
                        },
                    )
                )
                await asyncio.sleep(0.03)
                t0 = time.perf_counter()
                health_during = await async_client.get("/health")
                health_elapsed = time.perf_counter() - t0
                agent_res = await agent_task
                return agent_res, health_during, health_elapsed

    agent_res, health_during, health_elapsed = asyncio.run(_run_concurrent())
    assert health_during.status_code == 200
    assert health_elapsed < 0.15
    assert agent_res.status_code == 200
    local_provider = gw.providers.get("local_vllm")
    assert local_provider.build_calls[-1]["timeout"] == 12.5  # type: ignore[attr-defined]
    assert local_provider.build_calls[-1]["model_kwargs"] == {"max_tokens": 128}  # type: ignore[attr-defined]

