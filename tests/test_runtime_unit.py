"""Deterministic unit tests for the Harness Lab Deep Agents runtime.

These tests never require network access, a running vLLM server, or external APIs.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI

from runtime.deep_agents import (
    DEFAULT_MODEL_API_KEY,
    DEFAULT_MODEL_BASE_URL,
    DEFAULT_MODEL_NAME,
    ConfigurationError,
    ExecutionTrace,
    ModelConfig,
    calculate_total,
    create_chat_model,
    create_runtime_agent,
    execute_task,
    load_model_config,
    redact_secrets,
)


class ScriptedToolChatModel(BaseChatModel):
    """Minimal deterministic chat model supporting ``bind_tools`` for graph tests."""

    responses: list[AIMessage]
    _cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedToolChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._cursor >= len(self.responses):
            raise IndexError("ScriptedToolChatModel ran out of scripted responses.")
        msg = self.responses[self._cursor]
        self._cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


# ---------------------------------------------------------------------------
# 1 & 2. Model configuration validation & API key / defaults handling
# ---------------------------------------------------------------------------


def test_load_model_config_defaults_when_env_absent() -> None:
    cfg = load_model_config(env={})
    assert isinstance(cfg, ModelConfig)
    assert cfg.base_url == DEFAULT_MODEL_BASE_URL
    assert cfg.model == DEFAULT_MODEL_NAME
    assert cfg.api_key.get_secret_value() == DEFAULT_MODEL_API_KEY
    assert cfg.temperature == 0.0


def test_load_model_config_overrides_from_env() -> None:
    cfg = load_model_config(
        env={
            "HARNESS_MODEL_BASE_URL": "http://127.0.0.1:8001/v1",
            "HARNESS_MODEL_NAME": "custom/model-id",
            "HARNESS_MODEL_API_KEY": "secret-token-123",
        }
    )
    assert cfg.base_url == "http://127.0.0.1:8001/v1"
    assert cfg.model == "custom/model-id"
    assert cfg.api_key.get_secret_value() == "secret-token-123"
    assert "secret-token-123" not in str(cfg)
    assert "secret-token-123" not in repr(cfg)


@pytest.mark.parametrize(
    "var_name",
    ["HARNESS_MODEL_BASE_URL", "HARNESS_MODEL_NAME", "HARNESS_MODEL_API_KEY"],
)
def test_empty_env_var_raises_clear_error(var_name: str) -> None:
    secret = "secret-should-not-leak"
    env = {
        "HARNESS_MODEL_BASE_URL": "http://localhost:8000/v1",
        "HARNESS_MODEL_NAME": "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        "HARNESS_MODEL_API_KEY": secret,
        var_name: "   ",
    }
    with pytest.raises(ConfigurationError) as exc_info:
        load_model_config(env=env)

    message = str(exc_info.value)
    assert var_name in message
    assert secret not in message


def test_create_chat_model_uses_config() -> None:
    cfg = load_model_config(
        env={
            "HARNESS_MODEL_BASE_URL": "http://localhost:8000/v1",
            "HARNESS_MODEL_NAME": "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
            "HARNESS_MODEL_API_KEY": "EMPTY",
        }
    )
    model = create_chat_model(cfg)
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    assert model.openai_api_base == "http://localhost:8000/v1"
    assert model.temperature == 0.0
    assert model.use_responses_api is False
    assert model.openai_api_key is not None
    assert model.openai_api_key.get_secret_value() == "EMPTY"


def test_redact_secrets_masks_real_credentials_only() -> None:
    masked = redact_secrets("Auth failed for sk-test-abc123", ("sk-test-abc123",))
    assert "sk-test-abc123" not in masked
    assert "[REDACTED]" in masked
    assert redact_secrets("Using EMPTY key", ("EMPTY",)) == "Using EMPTY key"


# ---------------------------------------------------------------------------
# 3. Tool calculation correctness
# ---------------------------------------------------------------------------


def test_calculate_total_exact_integer() -> None:
    assert calculate_total.invoke({"unit_price": 250, "quantity": 12}) == {"total": 3000}


def test_calculate_total_decimal_precision() -> None:
    assert calculate_total.invoke({"unit_price": 19.99, "quantity": 3}) == {"total": 59.97}


def test_calculate_total_zero() -> None:
    assert calculate_total.invoke({"unit_price": 250, "quantity": 0}) == {"total": 0}


@pytest.mark.parametrize(
    ("unit_price", "quantity"),
    [
        (-1, 5),
        (10, -2),
        (float("nan"), 5),
        (float("inf"), 5),
    ],
)
def test_calculate_total_rejects_invalid_inputs(unit_price: Any, quantity: Any) -> None:
    with pytest.raises(ValueError):
        calculate_total.invoke({"unit_price": unit_price, "quantity": quantity})


def test_calculate_total_func_rejects_booleans() -> None:
    with pytest.raises(ValueError):
        calculate_total.func(True, 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_total.func(10, False)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Tool registration
# ---------------------------------------------------------------------------


def test_tool_registered_on_deep_agent() -> None:
    fake_model = ScriptedToolChatModel(responses=[AIMessage(content="ok")])
    agent = create_runtime_agent(model=fake_model)
    tools_node = agent.nodes["tools"].bound
    assert "calculate_total" in tools_node.tools_by_name


# ---------------------------------------------------------------------------
# 5. Agent response handling
# ---------------------------------------------------------------------------


def test_execute_task_invokes_tool_and_returns_metadata() -> None:
    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_calc_1",
                        "name": "calculate_total",
                        "args": {"unit_price": 250, "quantity": 12},
                    }
                ],
                usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            ),
            AIMessage(
                content="The total cost of 12 items at 250 each is 3000.",
                usage_metadata={"input_tokens": 35, "output_tokens": 15, "total_tokens": 50},
            ),
        ]
    )

    result = execute_task(
        "Calculate the total cost of 12 items priced at 250 each.",
        model=fake_model,
    )

    assert "3000" in result.response
    assert result.metadata["tool_invoked"] is True
    assert result.metadata["invoked_tool_names"] == ["calculate_total"]
    assert len(result.metadata["tool_calls"]) == 1
    assert result.metadata["tool_calls"][0]["args"] == {"unit_price": 250, "quantity": 12}
    assert len(result.metadata["tool_results"]) == 1
    assert json.loads(result.metadata["tool_results"][0]["content"]) == {"total": 3000}
    assert result.metadata["token_usage"] == {
        "input_tokens": 55,
        "output_tokens": 25,
        "total_tokens": 80,
    }


def test_execute_task_rejects_empty_prompt() -> None:
    fake_model = ScriptedToolChatModel(responses=[])
    with pytest.raises(ValueError, match="non-empty"):
        execute_task("   ", model=fake_model)


def test_execute_task_redacts_api_key_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-secret-never-leak"
    monkeypatch.setenv("HARNESS_MODEL_API_KEY", secret)

    class FailingAgent:
        def invoke(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError(f"Upstream rejected credential {secret}")

    with pytest.raises(RuntimeError) as exc_info:
        execute_task("hello", agent=FailingAgent())

    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 6. Execution lifecycle tracing & HTML timeline
# ---------------------------------------------------------------------------


def test_execution_trace_captures_full_lifecycle_in_order() -> None:
    fake_model = ScriptedToolChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_trace_1",
                        "name": "calculate_total",
                        "args": {"unit_price": 250, "quantity": 12},
                    }
                ],
            ),
            AIMessage(content="The total cost is 3000."),
        ]
    )

    result = execute_task(
        "Calculate 12 items at 250 each.",
        model=fake_model,
    )

    assert result.trace is not None
    assert result.trace.model_invocation_count == 2
    assert result.trace.tool_invocation_count == 1
    assert result.metadata["model_invocation_count"] == 2
    assert result.metadata["tool_invocation_count"] == 1
    assert result.metadata["errors"] == []

    event_types = [ev.event_type for ev in result.trace.events]
    expected_sequence = [
        "user_request_received",
        "agent_execution_started",
        "model_invocation_started",
        "model_response_received",
        "tool_call_decision_detected",
        "tool_execution_started",
        "tool_execution_completed",
        "tool_result_appended",
        "model_invocation_started",
        "model_response_received",
        "final_response_received",
        "graph_execution_completed",
    ]
    assert event_types == expected_sequence

    # Timestamps / offsets must be monotonically non-decreasing
    offsets = [ev.offset_ms for ev in result.trace.events]
    assert offsets == sorted(offsets)

    # Distinguish model decision from Python tool execution
    decision_ev = next(
        ev for ev in result.trace.events if ev.event_type == "tool_call_decision_detected"
    )
    tool_start_ev = next(
        ev for ev in result.trace.events if ev.event_type == "tool_execution_started"
    )
    tool_done_ev = next(
        ev for ev in result.trace.events if ev.event_type == "tool_execution_completed"
    )
    assert decision_ev.details["source"] == "model_decision"
    assert decision_ev.details["tool_name"] == "calculate_total"
    assert decision_ev.details["tool_args"] == {"unit_price": 250, "quantity": 12}

    assert tool_start_ev.details["source"] == "python_tool_execution"
    assert tool_done_ev.details["source"] == "python_tool_execution"
    assert tool_done_ev.details["tool_result"] == {"total": 3000}
    assert tool_done_ev.duration_ms is not None and tool_done_ev.duration_ms >= 0

    timeline_text = result.trace.format_timeline()
    assert "tool_call_decision_detected" in timeline_text
    assert "tool_result_appended" in timeline_text
    assert "graph_execution_completed" in timeline_text

    html_doc = result.trace.render_html()
    assert "<!DOCTYPE html>" in html_doc
    assert "calculate_total" in html_doc
    assert "3000" in html_doc


def test_execution_trace_records_errors_and_redacts_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-secret-trace-leak"
    monkeypatch.setenv("HARNESS_MODEL_API_KEY", secret)
    trace = ExecutionTrace(task=f"Use key {secret} <script>", model_name="test-model")

    class FailingAgent:
        def invoke(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError(f"Failure with {secret}")

    with pytest.raises(RuntimeError):
        execute_task(f"Check {secret}", agent=FailingAgent(), trace=trace)

    assert len(trace.errors) == 1
    assert secret not in json.dumps(trace.to_dict())
    assert secret not in trace.format_timeline()
    html_doc = trace.render_html()
    assert secret not in html_doc
    assert "<script>" not in html_doc
    assert "&lt;script&gt;" in html_doc
