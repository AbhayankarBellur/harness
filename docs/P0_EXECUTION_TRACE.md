# P0 Execution Trace & Agent Lifecycle Observability

## Overview

This document explains how the P0 Deep Agents + LangGraph + local vLLM runtime is instrumented to make its end-to-end execution lifecycle observable without introducing external tracing platforms, databases, or a second agent implementation.

All instrumentation attaches directly to the existing `execute_task()` entrypoint in `runtime/deep-agents/adapter.py` via `LifecycleTraceCallback` and `ExecutionTrace` in `runtime/deep-agents/tracing.py`.

---

## Execution Lifecycle Sequence (Mermaid)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Adapter as execute_task()
    participant Graph as LangGraph (Deep Agents)
    participant Model as vLLM (Qwen2.5-1.5B-Instruct-AWQ)
    participant Tools as ToolNode (calculate_total)

    User->>Adapter: 1. user_request_received
    Adapter->>Graph: invoke(messages=[HumanMessage])
    Graph-->>Adapter: 2. agent_execution_started (root LangGraph)

    Graph->>Model: 3. model_invocation_started (#1, 2 msgs)
    Model-->>Graph: 4. model_response_received (2663.02 ms, 2854 tokens)
    Note over Adapter,Model: 5. tool_call_decision_detected (source=model_decision)<br/>AIMessage.tool_calls -> calculate_total(unit_price=250, quantity=12)

    Graph->>Tools: 6. tool_execution_started (source=python_tool_execution)
    Tools-->>Graph: 7. tool_execution_completed (0.33 ms -> {"total": 3000})
    Graph-->>Adapter: 8. tool_result_appended (ToolMessage added; 4 msgs in state)

    Graph->>Model: 9. model_invocation_started (#2, 4 msgs)
    Model-->>Graph: 10. model_response_received & final_response_received (253.26 ms, 2905 tokens)
    Graph-->>Adapter: 11. graph_execution_completed (2930.55 ms total)
    Adapter-->>User: AgentExecutionResult(response, metadata, messages, trace)
```

---

## How the Instrumentation Works

### 1. Callback-Based Observation (`LifecycleTraceCallback`)

`execute_task()` creates an `ExecutionTrace` instance, records `user_request_received`, merges `LifecycleTraceCallback(trace)` into the LangGraph `config["callbacks"]`, and executes `agent.invoke(...)`.

`LifecycleTraceCallback` (a `langchain_core.callbacks.BaseCallbackHandler`) observes genuine LangGraph/LangChain runtime hooks:

| Lifecycle Stage | Trace Event Type | LangChain / LangGraph Hook |
|---|---|---|
| 1. User request received | `user_request_received` | Recorded at entry of `execute_task()` |
| 2. Agent execution started | `agent_execution_started` | `on_chain_start` on root `LangGraph` run (`parent_run_id is None`) |
| 3. Model invocation started | `model_invocation_started` | `on_chat_model_start` (increments `model_invocation_count`) |
| 4. Model response received | `model_response_received` | `on_llm_end` (computes latency from `run_id`, records token usage) |
| 5. Tool-call decision detected | `tool_call_decision_detected` | `on_llm_end` when `AIMessage.tool_calls` is non-empty |
| 6. Tool execution started | `tool_execution_started` | `on_tool_start` (increments `tool_invocation_count`) |
| 7. Tool execution completed | `tool_execution_completed` | `on_tool_end` (computes tool duration, captures parsed `ToolMessage`) |
| 8. Tool result appended | `tool_result_appended` | `on_chain_end` on LangGraph `tools` node emitting `ToolMessage` |
| 9. Model invoked again | `model_invocation_started` | Second `on_chat_model_start` (`message_count` increases from 2 to 4) |
| 10. Final response received | `final_response_received` | `on_llm_end` when `tool_calls` is empty and text content is present |
| 11. Graph execution completed | `graph_execution_completed` | `on_chain_end` on root `LangGraph` run |
| Error paths | `model_invocation_error`, `tool_execution_error`, `graph_execution_error` | `on_llm_error`, `on_tool_error`, `on_chain_error` |

### 2. Distinguishing Model Decisions from Python Execution

A core goal of harness observability is proving that a tool actually executed rather than trusting assistant prose:

- `tool_call_decision_detected` carries `"source": "model_decision"` and captures the structured `AIMessage.tool_calls` request emitted by the model.
- `tool_execution_started` and `tool_execution_completed` carry `"source": "python_tool_execution"` and fire only when LangGraph's `ToolNode` actually invokes the Python function `calculate_total`.
- `tool_result_appended` fires when the `tools` node returns its `ToolMessage` state update to LangGraph, strictly before the second `model_invocation_started` event.

### 3. Secret Redaction & Error Safety

Every recorded prompt, tool payload, response preview, and exception message passes through `redact_secrets()` (from `runtime/deep-agents/config.py`), ensuring non-placeholder credentials (`HARNESS_MODEL_API_KEY`) never appear in `ExecutionTrace.events`, terminal output, metadata, or HTML timelines.

---

## Captured Live Execution Trace (Qwen2.5-1.5B-Instruct-AWQ)

Captured by running:

```powershell
uv run python examples/trace_first_agent.py
```

Actual terminal output:

```text
Execution Trace (model=Qwen/Qwen2.5-1.5B-Instruct-AWQ, model_calls=2, tool_calls=1, total_ms=2964.68, errors=0)
------------------------------------------------------------------------------------------------
[01] 2026-12-10T05:56:21.308+00:00 (+   32.87 ms) user_request_received | {"prompt": "Calculate the total cost of 12 items priced at 250 each. Use the registered calculate_total tool and report the exact result."}
[02] 2026-12-10T05:56:21.308+00:00 (+   34.13 ms) agent_execution_started | {"graph": "LangGraph", "initial_messages": 1}
[03] 2026-12-10T05:56:21.318+00:00 (+   42.63 ms) model_invocation_started | {"invocation": 1, "model": "Qwen/Qwen2.5-1.5B-Instruct-AWQ", "message_count": 2}
[04] 2026-12-10T05:56:23.982+00:00 (+ 2705.66 ms) model_response_received (2663.02 ms) | {"invocation": 1, "has_tool_calls": true, "tool_call_count": 1, "token_usage": {"input_tokens": 2824, "output_tokens": 30, "total_tokens": 2854}}
[05] 2026-12-10T05:56:23.982+00:00 (+ 2705.70 ms) tool_call_decision_detected | {"source": "model_decision", "invocation": 1, "tool_call_id": "chatcmpl-tool-96aba2574b2c1c82", "tool_name": "calculate_total", "tool_args": {"unit_price": 250, "quantity": 12}}
[06] 2026-12-10T05:56:23.984+00:00 (+ 2707.61 ms) tool_execution_started | {"source": "python_tool_execution", "tool_name": "calculate_total", "tool_args": {"unit_price": 250, "quantity": 12}}
[07] 2026-12-10T05:56:23.984+00:00 (+ 2707.95 ms) tool_execution_completed (0.33 ms) | {"source": "python_tool_execution", "tool_name": "calculate_total", "tool_call_id": "chatcmpl-tool-96aba2574b2c1c82", "tool_result": {"total": 3000}}
[08] 2026-12-10T05:56:23.984+00:00 (+ 2708.30 ms) tool_result_appended (1.81 ms) | {"node": "tools", "appended_count": 1, "tool_messages": [{"tool_call_id": "chatcmpl-tool-96aba2574b2c1c82", "tool_name": "calculate_total", "content": "{\"total\": 3000}"}]}
[09] 2026-12-10T05:56:23.984+00:00 (+ 2710.50 ms) model_invocation_started | {"invocation": 2, "model": "Qwen/Qwen2.5-1.5B-Instruct-AWQ", "message_count": 4}
[10] 2026-12-10T05:56:24.241+00:00 (+ 2963.77 ms) model_response_received (253.26 ms) | {"invocation": 2, "has_tool_calls": false, "tool_call_count": 0, "token_usage": {"input_tokens": 2880, "output_tokens": 25, "total_tokens": 2905}, "content_preview": "The total cost for 12 items priced at 250 each is **$3000**."}
[11] 2026-12-10T05:56:24.241+00:00 (+ 2963.80 ms) final_response_received | {"invocation": 2, "response": "The total cost for 12 items priced at 250 each is **$3000**."}
[12] 2026-12-10T05:56:24.241+00:00 (+ 2964.68 ms) graph_execution_completed (2930.55 ms) | {"graph": "LangGraph", "final_message_count": 4, "model_invocation_count": 2, "tool_invocation_count": 1}
------------------------------------------------------------------------------------------------
Final Response: The total cost for 12 items priced at 250 each is **$3000**.
HTML Timeline Written: C:\Projects\harness-lab\docs\P0_EXECUTION_TRACE.html
```

### Timing Breakdown Observed in the Live Run

- **First model invocation** (`model_invocation_started` #1 -> `model_response_received`): `2663.02 ms` (`2824` input tokens including the Deep Agents system prompt and 9 tool schemas; `30` output tokens).
- **Python tool execution** (`calculate_total(250, 12)`): `0.33 ms` (`tool_result={"total": 3000}`).
- **Second model invocation** (`model_invocation_started` #2 -> `model_response_received`): `253.26 ms` (`2880` input tokens with the appended `ToolMessage`; `25` output tokens — fast due to vLLM prefix caching of the shared prompt + tool schemas).
- **Total graph execution**: `2930.55 ms` (`2964.68 ms` end-to-end from request receipt).

---

## HTML Execution Timeline

Running `examples/trace_first_agent.py` also generates a self-contained HTML execution timeline from the captured `ExecutionTrace` events at [`docs/P0_EXECUTION_TRACE.html`](./P0_EXECUTION_TRACE.html) (use `--no-html` to skip or `--html <path>` to customize).

---

## Test Verification

- **Deterministic unit tests (`uv run pytest -v`)**: `21 passed, 1 deselected` in `1.18s` (covers the full 12-event chronological sequence, `model_decision` vs `python_tool_execution` separation, error capture, secret redaction, and HTML rendering).
- **Live local vLLM integration test (`uv run pytest -m live -v`)**: `1 passed, 21 deselected` in `3.96s` (verifies `model_invocation_count == 2`, `tool_invocation_count == 1`, `tool_result_appended` strictly before the second `model_invocation_started`, and `graph_execution_completed`).
