"""Offline deterministic tests for the P4 Context Management Layer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from api import APISettings, create_app, load_api_settings
from context import (
    ContextBudgetConfig,
    ContextBudgetError,
    ContextManager,
    ContextMessage,
    TokenEstimator,
)
from gateway import (
    BaseModelProvider,
    ModelGateway,
    ModelPricing,
    ModelRegistry,
    ModelSpec,
    ProviderHealthReport,
    ProviderRegistry,
    ToolCallingStatus,
)
from runtime.deep_agents import calculate_total


def _spec(
    key: str = "local-vllm/qwen",
    *,
    provider: str = "local_vllm",
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
    context_window: int = 4096,
    max_tokens: int | None = None,
) -> ModelSpec:
    return ModelSpec(
        model_key=key,
        provider=provider,
        model_id=model_id,
        capabilities=frozenset({"chat", "tool_calling"}),
        context_window=context_window,
        supports_tools=True,
        tool_calling_status=ToolCallingStatus.VERIFIED,
        pricing=ModelPricing(0.0, 0.0),
        max_tokens=max_tokens,
    )


# ---------------------------------------------------------------------------
# 1. Token estimation & config tests
# ---------------------------------------------------------------------------


def test_token_estimator_modes_and_tool_schemas() -> None:
    auto_est = TokenEstimator(mode="auto")
    qwen_tok = auto_est.estimate_text("Calculate 12 * 250", model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ")
    gpt_tok = auto_est.estimate_text("Calculate 12 * 250", model_id="openai/gpt-4.1-nano")
    assert qwen_tok.tokens > 0 and qwen_tok.approximate is True
    assert qwen_tok.method == "tiktoken:cl100k_base"
    assert gpt_tok.method == "tiktoken:o200k_base"

    heur_est = TokenEstimator(mode="heuristic")
    h_tok = heur_est.estimate_text("Calculate 12 * 250")
    assert h_tok.tokens > 0
    assert h_tok.approximate is True
    assert h_tok.method == "heuristic:chars_per_3.5"

    tool_tok = auto_est.estimate_tool_schemas([calculate_total])
    assert tool_tok.tokens > 20


def test_context_api_settings_loading_and_validation() -> None:
    cfg = load_api_settings(
        env={
            "HARNESS_CONTEXT_SAFETY_MARGIN": "300",
            "HARNESS_CONTEXT_OUTPUT_RESERVE": "400",
            "HARNESS_CONTEXT_MAX_INPUT_TOKENS": "2048",
            "HARNESS_CONTEXT_MAX_HISTORY_MESSAGES": "12",
            "HARNESS_CONTEXT_TOKEN_ESTIMATION_MODE": "heuristic",
        }
    )
    assert cfg.context_safety_margin_tokens == 300
    assert cfg.context_output_reserve_tokens == 400
    assert cfg.context_max_input_tokens == 2048
    assert cfg.context_max_history_messages == 12
    assert cfg.context_estimation_mode == "heuristic"

    with pytest.raises(ValueError, match="HARNESS_CONTEXT_TOKEN_ESTIMATION_MODE"):
        load_api_settings(env={"HARNESS_CONTEXT_TOKEN_ESTIMATION_MODE": "invalid"})


# ---------------------------------------------------------------------------
# 2. Budgeting, output reservation, tool overhead, & model-aware capacity
# ---------------------------------------------------------------------------


def test_budget_calculation_output_reservation_and_tool_overhead() -> None:
    manager = ContextManager(
        ContextBudgetConfig(
            safety_margin_tokens=100,
            default_output_reserve_tokens=500,
        )
    )
    spec = _spec(context_window=2000, max_tokens=300)

    # Requesting 600 output tokens must be capped to spec.max_tokens=300 with warning
    res_no_tools = manager.assemble(
        current_input="Hello",
        model_spec=spec,
        system_prompt="Be concise.",
        requested_output_tokens=600,
    )
    assert res_no_tools.reserved_output_tokens == 300
    assert any("capped to 300" in w for w in res_no_tools.warnings)
    # effective_input_budget = 2000 - 300 - 100 = 1600
    assert res_no_tools.estimated_input_tokens + res_no_tools.remaining_token_capacity == 1600

    res_with_tools = manager.assemble(
        current_input="Hello",
        model_spec=spec,
        system_prompt="Be concise.",
        tools=[calculate_total],
        requested_output_tokens=200,
    )
    assert res_with_tools.tool_schema_tokens > 0
    assert (
        res_with_tools.estimated_input_tokens
        == res_with_tools.system_prompt_tokens
        + res_with_tools.tool_schema_tokens
        + res_with_tools.current_input_tokens
        + manager.estimator.priming_tokens
    )


def test_model_specific_context_windows_keep_more_history_on_larger_model() -> None:
    history = [
        ContextMessage(
            id=f"m{i}",
            role="user" if i % 2 == 1 else "assistant",
            content=f"Turn {i} detailed context content " + ("alpha " * 30),
            status="completed",
            sequence_number=i,
        )
        for i in range(1, 13)  # 6 complete (user, assistant) pairs
    ]
    manager = ContextManager(
        ContextBudgetConfig(safety_margin_tokens=50, default_output_reserve_tokens=100)
    )
    small_spec = _spec("small/m", context_window=500)
    large_spec = _spec("large/m", context_window=32000)

    small_res = manager.assemble(
        current_input="Latest question",
        history=history,
        model_spec=small_spec,
        system_prompt="System.",
    )
    large_res = manager.assemble(
        current_input="Latest question",
        history=history,
        model_spec=large_spec,
        system_prompt="System.",
    )

    assert len(small_res.selected_history) < len(history)
    assert len(small_res.excluded_messages) > 0
    assert len(large_res.selected_history) == len(history)
    assert len(large_res.excluded_messages) == 0


# ---------------------------------------------------------------------------
# 3. History selection, complete pairs, failed exclusion, & oversized input
# ---------------------------------------------------------------------------


def test_recent_history_pair_preservation_and_failed_exclusion() -> None:
    history = [
        ContextMessage(id="m1", role="user", content="Pair 1 user " + ("x " * 20), sequence_number=1),
        ContextMessage(id="m2", role="assistant", content="Pair 1 assistant " + ("y " * 20), sequence_number=2),
        ContextMessage(id="m3", role="user", content="Failed turn user", status="failed", sequence_number=3),
        ContextMessage(id="m4", role="user", content="Pair 2 user " + ("a " * 15), sequence_number=4),
        ContextMessage(id="m5", role="assistant", content="Pair 2 assistant " + ("b " * 15), sequence_number=5),
        ContextMessage(id="m6", role="user", content="Pair 3 user", sequence_number=6),
        ContextMessage(id="m7", role="assistant", content="Pair 3 assistant", sequence_number=7),
    ]
    # Budget big enough for Pair 3 + Pair 2, NOT Pair 1 (or only Pair 3 if tighter)
    manager = ContextManager(
        ContextBudgetConfig(
            safety_margin_tokens=20,
            default_output_reserve_tokens=50,
            max_input_token_budget=120,
        )
    )
    res = manager.assemble(
        current_input="Current prompt",
        history=history,
        model_spec=_spec(context_window=4096),
        system_prompt="System.",
    )

    # System and current user always preserved in assembled final_messages
    assert res.final_messages[0] == {"role": "system", "content": "System."}
    assert res.final_messages[-1] == {"role": "user", "content": "Current prompt"}

    # Failed m3 excluded with explicit reason; Pair 1 kept intact as excluded pair (no orphaned m2)
    selected_ids = [m.id for m in res.selected_history]
    assert "m3" not in selected_ids
    assert "m6" in selected_ids and "m7" in selected_ids
    # Chronological order preserved
    selected_seqs = [m.sequence_number for m in res.selected_history]
    assert selected_seqs == sorted(selected_seqs)

    # Check pair integrity: m1 and m2 are either both selected or both excluded
    assert ("m1" in selected_ids) == ("m2" in selected_ids)
    assert ("m4" in selected_ids) == ("m5" in selected_ids)

    reasons_by_id = {ex.id: ex.reason for ex in res.excluded_messages}
    assert reasons_by_id["m3"] == "incomplete_or_failed_status"
    assert reasons_by_id["m1"] in ("exceeds_token_budget", "older_than_budget_cutoff")
    assert reasons_by_id["m2"] in ("exceeds_token_budget", "older_than_budget_cutoff")

    # Privacy check: observability metadata never exposes full private message bodies
    obs = res.to_observability_dict(
        conversation_id="conv-123",
        provider="local_vllm",
        model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
    )
    assert obs["conversation_id"] == "conv-123"
    assert obs["history_messages_available"] == 7
    assert obs["history_messages_selected"] == len(selected_ids)
    assert obs["history_messages_excluded"] == len(res.excluded_messages)
    assert 0.0 < obs["context_utilization_pct"] <= 100.0
    assert "Failed turn user" not in str(obs)
    assert "Pair 1 user" not in str(obs)


def test_oversized_current_message_raises_context_budget_error() -> None:
    manager = ContextManager(
        ContextBudgetConfig(safety_margin_tokens=100, default_output_reserve_tokens=200)
    )
    huge_prompt = "token " * 1000
    with pytest.raises(ContextBudgetError) as exc_info:
        manager.assemble(
            current_input=huge_prompt,
            model_spec=_spec(context_window=800),
            system_prompt="System.",
        )
    assert exc_info.value.context_window == 800
    assert exc_info.value.required_tokens > exc_info.value.available_input_tokens


# ---------------------------------------------------------------------------
# 4. End-to-end API + ContextManager integration (two-step routing + selection)
# ---------------------------------------------------------------------------


class _FakeModel(BaseChatModel):
    responses: list[AIMessage] = []
    captured_inputs: list[list[tuple[str, str]]] = []
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    _idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-p4-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _FakeModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.captured_inputs.append([(m.type, str(m.content)) for m in messages])
        msg = self.responses[self._idx]
        self._idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


class _FakeProvider(BaseModelProvider):
    provider_name = "local_vllm"

    def __init__(self, chat_model: BaseChatModel) -> None:
        self.chat_model = chat_model

    def build_chat_model(
        self,
        spec: ModelSpec,
        *,
        temperature: float = 0.0,
        timeout: float | None = None,
        **model_kwargs: Any,
    ) -> BaseChatModel:
        return self.chat_model

    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        return ProviderHealthReport(
            provider=self.provider_name,
            reachable=True,
            models_found=("Qwen/Qwen2.5-1.5B-Instruct-AWQ",),
            latency_ms=1.0,
        )


def test_api_conversation_applies_context_manager_and_exposes_diagnostics(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "p4_api.db"
    fake_model = _FakeModel(
        responses=[
            AIMessage(content="Reply 1 " + ("detail " * 35)),
            AIMessage(content="Reply 2 " + ("detail " * 35)),
            AIMessage(content="Final Reply 3 based on recent context."),
        ]
    )
    registry = ModelRegistry(
        [
            ModelSpec(
                model_key="local-vllm/qwen2.5-1.5b-awq",
                provider="local_vllm",
                model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                capabilities=frozenset({"chat", "tool_calling"}),
                context_window=4096,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(0.0, 0.0),
            )
        ]
    )
    gw = ModelGateway(
        registry=registry,
        providers=ProviderRegistry([_FakeProvider(fake_model)]),
    )
    # 4096 - 512 - 256 - 2900 - ~55 - ~20 = ~353 tokens available for history,
    # so after 2 verbose turns (~100 tokens each), Turn 3 triggers exclusion of Turn 1!
    settings = APISettings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        db_auto_migrate=True,
        context_safety_margin_tokens=256,
        context_output_reserve_tokens=512,
        context_max_input_tokens=3060,
    )
    app = create_app(settings=settings, gateway=gw)

    with TestClient(app) as client:
        conv_id = client.post("/v1/conversations", json={"title": "P4 Context"}).json()["id"]
        assert (
            client.post(
                f"/v1/conversations/{conv_id}/messages",
                json={"content": "Turn 1 " + ("context " * 25)},
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/v1/conversations/{conv_id}/messages",
                json={"content": "Turn 2 " + ("recent " * 25)},
            ).status_code
            == 200
        )
        r3 = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Turn 3 question"},
        )
        assert r3.status_code == 200
        body3 = r3.json()
        ctx = body3["metadata"]["context"]
        assert ctx["conversation_id"] == conv_id
        assert ctx["selected_provider"] == "local_vllm"
        assert ctx["context_window"] == 4096
        assert ctx["history_messages_available"] == 4
        assert ctx["history_messages_selected"] == 2
        assert ctx["history_messages_excluded"] == 2
        assert body3["history_messages_used"] == 2
        assert len(ctx["warnings"]) >= 1

        # Oversized prompt rejected safely with 422 context_budget_exceeded and Turn 3 preserved
        r_huge = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "oversized " * 500},
        )
        assert r_huge.status_code == 422
        assert r_huge.json()["error"]["code"] == "context_budget_exceeded"
