"""Deep Agents runtime adapter wrapping LangGraph orchestration."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool

from .config import create_chat_model, redact_secrets
from .tools import get_default_tools
from .tracing import ExecutionTrace, LifecycleTraceCallback

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise assistant operating inside the Harness Lab runtime. "
    "Whenever a registered tool can perform a calculation or task deterministically, "
    "you MUST invoke that tool rather than estimating or performing mental arithmetic. "
    "After receiving the tool output, state the final answer clearly."
)


@dataclass(frozen=True)
class AgentExecutionResult:
    """Structured result returned by ``execute_task``."""

    response: str
    metadata: dict[str, Any] = field(default_factory=dict)
    messages: list[BaseMessage] = field(default_factory=list)
    trace: ExecutionTrace | None = None


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts).strip()
    return str(content).strip() if content is not None else ""


def _resolve_model_name(model: BaseChatModel | None) -> str | None:
    if model is None:
        return None
    for attr in ("model_name", "model"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value:
            return value
    return type(model).__name__


def _extract_execution_metadata(
    messages: Sequence[BaseMessage],
    *,
    model_name: str | None,
    elapsed_ms: float,
    trace: ExecutionTrace | None = None,
    input_message_count: int = 1,
) -> tuple[str, dict[str, Any]]:
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    final_response = ""
    token_usage: dict[str, int] = {}

    turn_messages = (
        messages[input_message_count:]
        if len(messages) > input_message_count
        else messages
    )

    for msg in turn_messages:
        if isinstance(msg, AIMessage):
            calls = getattr(msg, "tool_calls", None) or []
            for call in calls:
                tool_calls.append(
                    {
                        "id": call.get("id"),
                        "name": call.get("name"),
                        "args": call.get("args"),
                    }
                )
            usage = getattr(msg, "usage_metadata", None)
            if isinstance(usage, dict):
                for key in ("input_tokens", "output_tokens", "total_tokens"):
                    val = usage.get(key)
                    if isinstance(val, int):
                        token_usage[key] = token_usage.get(key, 0) + val

            text = _extract_text_content(msg.content)
            if text:
                final_response = text
        elif isinstance(msg, ToolMessage):
            tool_results.append(
                {
                    "tool_call_id": msg.tool_call_id,
                    "name": msg.name,
                    "content": _extract_text_content(msg.content),
                }
            )

    invoked_tool_names = [c["name"] for c in tool_calls if c.get("name")]
    metadata: dict[str, Any] = {
        "model": model_name,
        "elapsed_ms": round(elapsed_ms, 2),
        "message_count": len(messages),
        "history_message_count": max(0, input_message_count - 1),
        "tool_invoked": bool(tool_calls),
        "invoked_tool_names": invoked_tool_names,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
    }
    if token_usage:
        metadata["token_usage"] = token_usage
    if trace is not None:
        metadata["model_invocation_count"] = trace.model_invocation_count
        metadata["tool_invocation_count"] = trace.tool_invocation_count
        metadata["trace_event_count"] = len(trace.events)
        metadata["errors"] = list(trace.errors)
    return final_response, metadata


def _merge_callbacks(
    config: dict[str, Any] | None,
    callback: LifecycleTraceCallback,
) -> dict[str, Any]:
    merged = dict(config or {})
    existing = list(merged.get("callbacks") or [])
    existing.append(callback)
    merged["callbacks"] = existing
    return merged


def create_runtime_agent(
    model: BaseChatModel | None = None,
    tools: Sequence[BaseTool | Callable[..., Any]] | None = None,
    *,
    system_prompt: str | None = None,
    **agent_kwargs: Any,
) -> Any:
    """Create a Deep Agents compiled LangGraph agent using a configured model."""
    resolved_model = model if model is not None else create_chat_model()
    resolved_tools = list(tools) if tools is not None else get_default_tools()
    resolved_prompt = (
        system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    )
    return create_deep_agent(
        model=resolved_model,
        tools=resolved_tools,
        system_prompt=resolved_prompt,
        **agent_kwargs,
    )


def _build_input_messages(
    task: str,
    history: Sequence[Mapping[str, str]] | None = None,
) -> list[dict[str, str]]:
    prepared: list[dict[str, str]] = []
    for entry in history or ():
        role = str(entry.get("role", "")).strip()
        content = str(entry.get("content", ""))
        if role not in {"user", "assistant"}:
            raise ValueError(
                f"History message role must be 'user' or 'assistant', got {role!r}."
            )
        if not content.strip():
            raise ValueError("History message content must be non-empty.")
        prepared.append({"role": role, "content": content})
    prepared.append({"role": "user", "content": task})
    return prepared


def execute_task(
    task: str,
    *,
    history: Sequence[Mapping[str, str]] | None = None,
    agent: Any = None,
    model: BaseChatModel | None = None,
    tools: Sequence[BaseTool | Callable[..., Any]] | None = None,
    system_prompt: str | None = None,
    config: dict[str, Any] | None = None,
    trace: ExecutionTrace | None = None,
    enable_trace: bool = True,
) -> AgentExecutionResult:
    """Execute a user task through the Deep Agents runtime and return response + metadata."""
    if not task or not task.strip():
        raise ValueError("Task prompt must be a non-empty string.")

    input_messages = _build_input_messages(task, history)

    resolved_model = model
    if agent is None:
        if resolved_model is None:
            resolved_model = create_chat_model()
        agent = create_runtime_agent(
            model=resolved_model,
            tools=tools,
            system_prompt=system_prompt,
        )

    model_name = _resolve_model_name(resolved_model)
    active_trace: ExecutionTrace | None = None
    invoke_config = config
    if enable_trace:
        active_trace = (
            trace
            if trace is not None
            else ExecutionTrace(task=task, model_name=model_name)
        )
        active_trace.record(
            "user_request_received",
            details={"prompt": task},
        )
        callback = LifecycleTraceCallback(active_trace)
        invoke_config = _merge_callbacks(config, callback)

    start = time.perf_counter()
    try:
        raw_state = agent.invoke(
            {"messages": input_messages},
            config=invoke_config,
        )
    except Exception as exc:
        if active_trace is not None and not active_trace.errors:
            err = active_trace.add_error("agent_invoke", exc)
            active_trace.record("graph_execution_error", details=err)
        raise RuntimeError(redact_secrets(f"Agent execution failed: {exc}")) from None
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    messages: list[BaseMessage] = list(raw_state.get("messages", []))
    response, metadata = _extract_execution_metadata(
        messages,
        model_name=model_name,
        elapsed_ms=elapsed_ms,
        trace=active_trace,
        input_message_count=len(input_messages),
    )
    return AgentExecutionResult(
        response=response,
        metadata=metadata,
        messages=messages,
        trace=active_trace,
    )
