"""Comprehensive offline, deterministic tests for the P1 Model Gateway.

Covers every requirement in Section 7 without making any live API requests.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import openai
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI

from gateway import (
    BaseModelProvider,
    BudgetExceededError,
    ClassificationError,
    DeterministicRouter,
    ErrorCategory,
    GenerationBudget,
    HealthStatus,
    HybridRouter,
    LocalVLLMProvider,
    ModelGateway,
    ModelPricing,
    ModelRegistry,
    ModelSpec,
    OpenRouterProvider,
    ProviderExecutionError,
    ProviderHealthReport,
    ProviderRegistry,
    RoutingError,
    RoutingStrategy,
    SemanticClassifier,
    SemanticRouter,
    TaskRequirements,
    ToolCallingStatus,
    build_default_registry,
    classify_provider_exception,
)


class FakeChatModel(BaseChatModel):
    """Deterministic fake BaseChatModel supporting bind_tools and scripted replies/errors."""

    responses: list[AIMessage] = []
    raised_error: Any = None
    model_name: str = "fake-model"
    _cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-gateway-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> FakeChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.raised_error is not None:
            raise self.raised_error
        if self._cursor >= len(self.responses):
            raise IndexError("FakeChatModel ran out of scripted responses.")
        msg = self.responses[self._cursor]
        self._cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakeProvider(BaseModelProvider):
    """In-memory mock provider adapter returning pre-scripted FakeChatModel instances."""

    def __init__(
        self,
        provider_name: str,
        models_by_id: dict[str, BaseChatModel] | None = None,
        health_report: ProviderHealthReport | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.models_by_id = models_by_id or {}
        self.health_report = health_report or ProviderHealthReport(
            provider=provider_name,
            reachable=True,
            models_found=tuple(self.models_by_id.keys()),
            latency_ms=1.0,
        )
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
            }
        )
        if spec.model_id not in self.models_by_id:
            raise KeyError(f"Mock model not scripted for {spec.model_id}")
        return self.models_by_id[spec.model_id]

    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        return self.health_report


def _sample_registry() -> ModelRegistry:
    return ModelRegistry(
        [
            ModelSpec(
                model_key="local-vllm/qwen-small",
                provider="local_vllm",
                model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                capabilities=frozenset({"chat", "tool_calling", "calculation", "fast"}),
                context_window=4096,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(0.0, 0.0),
                estimated_latency_ms=1000.0,
                timeout_seconds=15.0,
            ),
            ModelSpec(
                model_key="openrouter/no-tools-model",
                provider="openrouter",
                model_id="vendor/no-tools",
                capabilities=frozenset({"chat", "reasoning", "coding"}),
                context_window=65536,
                supports_tools=False,
                tool_calling_status=ToolCallingStatus.UNSUPPORTED,
                pricing=ModelPricing(0.0, 0.0),
                estimated_latency_ms=1200.0,
            ),
            ModelSpec(
                model_key="openrouter/strong-reasoning",
                provider="openrouter",
                model_id="vendor/strong-reasoning",
                capabilities=frozenset({"chat", "tool_calling", "reasoning", "coding"}),
                context_window=131072,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(0.50, 1.50),
                estimated_latency_ms=2500.0,
            ),
            ModelSpec(
                model_key="openrouter/expensive-huge",
                provider="openrouter",
                model_id="vendor/expensive-huge",
                capabilities=frozenset({"chat", "tool_calling", "reasoning", "coding"}),
                context_window=200000,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(15.0, 60.0),
                estimated_latency_ms=4000.0,
            ),
        ]
    )


# ---------------------------------------------------------------------------
# 1. Model registry & provider adapter tests
# ---------------------------------------------------------------------------


def test_registry_validation_and_roundtrip() -> None:
    with pytest.raises(ValueError, match="context_window"):
        ModelSpec(
            model_key="bad/ctx",
            provider="local_vllm",
            model_id="bad",
            capabilities=frozenset({"chat"}),
            context_window=0,
            supports_tools=False,
        )

    with pytest.raises(ValueError, match="VERIFIED"):
        ModelSpec(
            model_key="bad/tools",
            provider="local_vllm",
            model_id="bad",
            capabilities=frozenset({"chat"}),
            context_window=4096,
            supports_tools=False,
            tool_calling_status=ToolCallingStatus.VERIFIED,
        )

    reg = build_default_registry()
    assert len(reg.list_models()) >= 3
    qwen = reg.get("local-vllm/qwen2.5-1.5b-awq")
    assert qwen.tool_calling_status == ToolCallingStatus.VERIFIED

    loaded = ModelRegistry.from_dicts(
        [
            {
                "model_key": "custom/m1",
                "provider": "openrouter",
                "model_id": "m/1",
                "capabilities": ["chat", "reasoning"],
                "context_window": 32768,
                "supports_tools": True,
                "pricing": {"input_per_1m_usd": 0.1, "output_per_1m_usd": 0.2},
            }
        ]
    )
    assert loaded.get("custom/m1").pricing.estimate_cost_usd(1_000_000, 500_000) == 0.2


def test_local_vllm_provider_does_not_require_openrouter_key() -> None:
    local = LocalVLLMProvider(env={})
    openrouter = OpenRouterProvider(env={})
    spec_local = build_default_registry().get("local-vllm/qwen2.5-1.5b-awq")
    spec_or = build_default_registry().get("openrouter/gemma-4-26b-a4b-free")

    chat_local = local.build_chat_model(spec_local)
    assert isinstance(chat_local, ChatOpenAI)
    assert chat_local.openai_api_base == "http://localhost:8000/v1"
    assert chat_local.use_responses_api is False

    with pytest.raises(ProviderExecutionError) as exc_info:
        openrouter.build_chat_model(spec_or)
    assert exc_info.value.category == ErrorCategory.AUTH


def test_openrouter_provider_builds_model_without_leaking_key() -> None:
    secret = "sk-or-unit-secret-999"
    openrouter = OpenRouterProvider(env={"OPENROUTER_API_KEY": secret})
    spec_or = build_default_registry().get("openrouter/gemma-4-26b-a4b-free")
    chat_or = openrouter.build_chat_model(spec_or, timeout=12.0)

    assert isinstance(chat_or, ChatOpenAI)
    assert chat_or.openai_api_base == "https://openrouter.ai/api/v1"
    assert chat_or.request_timeout == 12.0
    assert chat_or.max_retries == 0
    assert chat_or.max_tokens == 1024
    assert chat_or.openai_api_key is not None
    assert chat_or.openai_api_key.get_secret_value() == secret


# ---------------------------------------------------------------------------
# 2. Deterministic routing tests
# ---------------------------------------------------------------------------


def test_deterministic_routing_filters_tools_context_cost_and_health() -> None:
    reg = _sample_registry()
    router = DeterministicRouter(reg)

    # Needs tools + reasoning + budget <= $2/1M -> excludes no-tools and expensive-huge
    decision = router.route(
        TaskRequirements(
            task_category="reasoning",
            required_capabilities=frozenset({"reasoning"}),
            requires_tools=True,
            max_cost_per_1m_usd=2.0,
        )
    )
    assert decision.strategy == RoutingStrategy.DETERMINISTIC
    assert decision.selected_model.model_key == "openrouter/strong-reasoning"
    assert "openrouter/no-tools-model" in decision.rejected_models
    assert "openrouter/expensive-huge" in decision.rejected_models
    assert "local-vllm/qwen-small" in decision.rejected_models

    # Reproducibility check
    decision_2 = router.route(
        TaskRequirements(
            task_category="reasoning",
            required_capabilities=frozenset({"reasoning"}),
            requires_tools=True,
            max_cost_per_1m_usd=2.0,
        )
    )
    assert decision_2.selected_model.model_key == decision.selected_model.model_key
    assert decision_2.score_breakdown == decision.score_breakdown


def test_deterministic_routing_rejects_context_window_and_unhealthy_models() -> None:
    reg = _sample_registry()
    reg.mark_health("openrouter/strong-reasoning", HealthStatus.UNHEALTHY, error="503")
    router = DeterministicRouter(reg)

    # Context 16000 excludes local-vllm (4096); strong-reasoning is unhealthy;
    # max_cost 5.0 excludes expensive-huge (60.0); no-tools fails tool check.
    with pytest.raises(RoutingError) as exc_info:
        router.route(
            TaskRequirements(
                requires_tools=True,
                min_context_window=16000,
                max_cost_per_1m_usd=5.0,
            )
        )
    assert exc_info.value.category == ErrorCategory.ROUTING
    assert len(exc_info.value.rejected_models) == 4


# ---------------------------------------------------------------------------
# 3. Semantic classifier & semantic routing tests
# ---------------------------------------------------------------------------


def test_semantic_classifier_parses_fenced_json_and_tracks_budget() -> None:
    payload = {
        "task_category": "calculation",
        "complexity": "low",
        "reasoning_required": False,
        "tools_required": True,
        "estimated_context_tokens": 512,
        "preferred_capability": "calculation",
        "confidence": 0.94,
        "rationale": "Simple deterministic arithmetic best handled by tool call.",
    }
    fake_classifier_model = FakeChatModel(
        responses=[AIMessage(content=f"```json\n{json.dumps(payload)}\n```")]
    )
    budget = GenerationBudget(max_calls=5)
    classifier = SemanticClassifier(
        fake_classifier_model,
        provider_name="local_vllm",
        model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        budget=budget,
    )
    router = SemanticRouter(_sample_registry(), classifier)
    decision = router.route("Calculate 12 * 250 using calculate_total")

    assert budget.used_calls == 1
    assert decision.strategy == RoutingStrategy.SEMANTIC
    assert decision.semantic_classification is not None
    assert decision.semantic_classification.tools_required is True
    assert decision.selected_model.model_key == "local-vllm/qwen-small"


def test_semantic_classifier_handles_malformed_json_and_invalid_schema() -> None:
    bad_json_model = FakeChatModel(responses=[AIMessage(content="not valid json at all")])
    with pytest.raises(ClassificationError) as exc1:
        SemanticClassifier(bad_json_model).classify("hello")
    assert exc1.value.category == ErrorCategory.CLASSIFICATION

    bad_schema_model = FakeChatModel(
        responses=[
            AIMessage(
                content=json.dumps(
                    {
                        "task_category": "invalid_cat",
                        "complexity": "low",
                        "reasoning_required": False,
                        "tools_required": False,
                        "estimated_context_tokens": 100,
                        "preferred_capability": "chat",
                        "confidence": 1.5,
                    }
                )
            )
        ]
    )
    with pytest.raises(ClassificationError):
        SemanticClassifier(bad_schema_model).classify("hello")


# ---------------------------------------------------------------------------
# 4. Hybrid routing & hard-constraint precedence tests
# ---------------------------------------------------------------------------


def test_hybrid_routing_enforces_hard_constraints_over_semantic_recommendation() -> None:
    # Semantic classifier recommends "reasoning" with low context & tools_required=False,
    # BUT caller hard constraints require tools=True, context>=8000, and max_cost<=2.0.
    # Therefore "openrouter/no-tools-model" and "local-vllm/qwen-small" and
    # "openrouter/expensive-huge" MUST all be rejected!
    semantic_json = json.dumps(
        {
            "task_category": "reasoning",
            "complexity": "high",
            "reasoning_required": True,
            "tools_required": False,
            "estimated_context_tokens": 500,
            "preferred_capability": "reasoning",
            "confidence": 0.99,
            "rationale": "Needs strong reasoning.",
        }
    )
    classifier = SemanticClassifier(
        FakeChatModel(responses=[AIMessage(content=semantic_json)])
    )
    hybrid = HybridRouter(_sample_registry(), classifier)

    decision = hybrid.route(
        "Analyze complex scenario",
        requirements=TaskRequirements(
            requires_tools=True,
            min_context_window=8000,
            max_cost_per_1m_usd=2.0,
        ),
    )
    assert decision.strategy == RoutingStrategy.HYBRID
    assert decision.selected_model.model_key == "openrouter/strong-reasoning"
    assert "openrouter/no-tools-model" in decision.rejected_models
    assert "local-vllm/qwen-small" in decision.rejected_models
    assert "openrouter/expensive-huge" in decision.rejected_models


def test_hybrid_routing_raises_when_semantic_incompatible_with_hard_constraints() -> None:
    # Classifier estimates 150000 context tokens, hard constraint caps cost at $2/1M ->
    # only expensive-huge has >= 150000 context, so NO model is eligible -> RoutingError.
    semantic_json = json.dumps(
        {
            "task_category": "coding",
            "complexity": "high",
            "reasoning_required": True,
            "tools_required": True,
            "estimated_context_tokens": 150000,
            "preferred_capability": "coding",
            "confidence": 0.9,
            "rationale": "Huge repository.",
        }
    )
    classifier = SemanticClassifier(
        FakeChatModel(responses=[AIMessage(content=semantic_json)])
    )
    hybrid = HybridRouter(_sample_registry(), classifier)

    with pytest.raises(RoutingError):
        hybrid.route(
            "Refactor huge monorepo",
            requirements=TaskRequirements(max_cost_per_1m_usd=2.0),
        )


def test_hybrid_explicit_deterministic_fallback_is_observable() -> None:
    broken_classifier = SemanticClassifier(
        FakeChatModel(responses=[AIMessage(content="corrupted output")])
    )
    hybrid = HybridRouter(
        _sample_registry(),
        broken_classifier,
        allow_deterministic_fallback=True,
    )
    decision = hybrid.route(
        "Compute total",
        requirements=TaskRequirements(requires_tools=True, prefer_local=True),
    )
    assert decision.fallback_used is True
    assert decision.semantic_classification is None
    assert decision.selected_model.model_key == "local-vllm/qwen-small"
    assert any("fallback" in r.lower() for r in decision.rationale)


# ---------------------------------------------------------------------------
# 5. Gateway + Deep Agents execution, provider switching, errors, & budget
# ---------------------------------------------------------------------------


def test_gateway_switches_providers_for_same_agent_and_logs_execution() -> None:
    reg = ModelRegistry(
        [
            ModelSpec(
                model_key="local-vllm/qwen",
                provider="local_vllm",
                model_id="local-qwen",
                capabilities=frozenset({"chat", "tool_calling", "calculation", "fast"}),
                context_window=4096,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(0.0, 0.0),
            ),
            ModelSpec(
                model_key="openrouter/ext",
                provider="openrouter",
                model_id="ext-model",
                capabilities=frozenset({"chat", "tool_calling", "reasoning"}),
                context_window=128000,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(0.0, 0.0),
            ),
        ]
    )
    local_fake = FakeChatModel(
        model_name="local-qwen",
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_l1",
                        "name": "calculate_total",
                        "args": {"unit_price": 250, "quantity": 12},
                    }
                ],
            ),
            AIMessage(content="Local answer: 3000"),
        ],
    )
    ext_fake = FakeChatModel(
        model_name="ext-model",
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_e1",
                        "name": "calculate_total",
                        "args": {"unit_price": 250, "quantity": 12},
                    }
                ],
            ),
            AIMessage(content="External answer: 3000"),
        ],
    )
    providers = ProviderRegistry(
        [
            FakeProvider("local_vllm", {"local-qwen": local_fake}),
            FakeProvider("openrouter", {"ext-model": ext_fake}),
        ]
    )
    budget = GenerationBudget(max_calls=6)
    gateway = ModelGateway(registry=reg, providers=providers, budget=budget)

    r1 = gateway.run_agent(
        "Calculate 12 * 250",
        strategy=RoutingStrategy.DETERMINISTIC,
        requirements=TaskRequirements(requires_tools=True, prefer_local=True),
    )
    r2 = gateway.run_agent(
        "Calculate 12 * 250",
        strategy=RoutingStrategy.DETERMINISTIC,
        requirements=TaskRequirements(
            requires_tools=True,
            required_capabilities=frozenset({"reasoning"}),
        ),
    )

    assert r1.decision.selected_model.provider == "local_vllm"
    assert r1.record.tool_invoked is True
    assert "3000" in r1.agent_result.response
    assert r1.agent_result.trace is not None
    assert r1.agent_result.trace.model_invocation_count == 2

    assert r2.decision.selected_model.provider == "openrouter"
    assert r2.record.tool_invoked is True
    assert "3000" in r2.agent_result.response
    assert budget.used_calls == 4
    assert len(gateway.execution_logs) == 2
    assert gateway.execution_logs[0].to_dict()["outcome"] == "success"


def test_gateway_classifies_timeout_and_marks_model_unhealthy_without_silent_fallback() -> None:
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    timeout_exc = openai.APITimeoutError(request=req)

    reg = _sample_registry()
    providers = ProviderRegistry(
        [
            FakeProvider(
                "openrouter",
                {"vendor/strong-reasoning": FakeChatModel(raised_error=timeout_exc)},
            ),
            FakeProvider(
                "local_vllm",
                {"Qwen/Qwen2.5-1.5B-Instruct-AWQ": FakeChatModel(responses=[AIMessage(content="unused")])},
            ),
        ]
    )
    gateway = ModelGateway(registry=reg, providers=providers)

    with pytest.raises(ProviderExecutionError) as exc_info:
        gateway.run_agent(
            "Reason about X",
            requirements=TaskRequirements(
                requires_tools=True,
                required_capabilities=frozenset({"reasoning"}),
                max_cost_per_1m_usd=2.0,
            ),
        )

    assert exc_info.value.category == ErrorCategory.TIMEOUT
    assert reg.get("openrouter/strong-reasoning").health_status == HealthStatus.UNHEALTHY
    assert len(gateway.execution_logs) == 1
    assert gateway.execution_logs[0].outcome == "error"
    assert gateway.execution_logs[0].error_category == ErrorCategory.TIMEOUT


def test_error_classification_and_budget_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-or-secret-classified-123"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp_401 = httpx.Response(401, request=req)
    resp_402 = httpx.Response(402, request=req)
    resp_429 = httpx.Response(429, request=req)
    resp_500 = httpx.Response(500, request=req)

    auth_err = classify_provider_exception(
        openai.AuthenticationError(f"Bad key {secret}", response=resp_401, body=None)
    )
    assert auth_err.category == ErrorCategory.AUTH
    assert secret not in str(auth_err)
    assert "[REDACTED]" in str(auth_err)

    assert (
        classify_provider_exception(
            openai.APIStatusError("Low credits", response=resp_402, body=None)
        ).category
        == ErrorCategory.BUDGET
    )

    assert (
        classify_provider_exception(
            openai.RateLimitError("Too many", response=resp_429, body=None)
        ).category
        == ErrorCategory.RATE_LIMIT
    )
    assert (
        classify_provider_exception(
            openai.InternalServerError("Down", response=resp_500, body=None)
        ).category
        == ErrorCategory.SERVER
    )
    assert (
        classify_provider_exception(openai.APIConnectionError(request=req)).category
        == ErrorCategory.CONNECTION
    )

    budget = GenerationBudget(max_calls=1)
    budget.consume(purpose="first")
    with pytest.raises(BudgetExceededError) as budget_exc:
        budget.consume(purpose="second")
    assert budget_exc.value.category == ErrorCategory.BUDGET
