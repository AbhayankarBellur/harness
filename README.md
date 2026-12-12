# Harness Lab (`harness`)

A progressive, production-structured AI agent harness built from first principles using **Deep Agents**, **LangGraph**, **FastAPI**, **SQLAlchemy 2.x + Alembic**, and a **model-agnostic Gateway & Context Management Layer** supporting local **vLLM** (`Qwen2.5-1.5B-Instruct-AWQ`) and **OpenRouter**.

---

## Project Evolution Overview

| Milestone | Git Tag | Focus | Key Capabilities Added | Phase Doc |
|---|---|---|---|---|
| **P0** | `p0-complete` | First Working AI Agent & Lifecycle Tracing | Isolated local vLLM `ChatOpenAI` config, `create_deep_agent` adapter, deterministic `calculate_total` tool, LangGraph callback tracing (`ExecutionTrace`), CLI & HTML timeline. | [`docs/P0_FIRST_AGENT.md`](docs/P0_FIRST_AGENT.md) · [`docs/P0_EXECUTION_TRACE.md`](docs/P0_EXECUTION_TRACE.md) |
| **P1** | `p1-complete` | Model Gateway | `BaseModelProvider` abstraction (`LocalVLLMProvider`, `OpenRouterProvider`), `ModelRegistry`, Deterministic / Semantic / Hybrid routers, `GenerationBudget`, error classification, secret redaction. | [`docs/P1_MODEL_GATEWAY.md`](docs/P1_MODEL_GATEWAY.md) |
| **P2** | `p2-complete` | API Foundation | FastAPI + Uvicorn HTTP layer (`/health`, `/health/ready`, `/v1/agent/run`), OpenAPI docs, `X-Request-ID`, structured JSON logging, worker-thread execution + API timeout mapping. | [`docs/P2_API_FOUNDATION.md`](docs/P2_API_FOUNDATION.md) |
| **P3** | `p3-complete` | Conversation Management | SQLite + SQLAlchemy 2.x + Alembic migrations, `ConversationRepository`, per-conversation locking, `/v1/conversations` CRUD & multi-turn context persistence across restarts. | [`docs/P3_CONVERSATION_MANAGEMENT.md`](docs/P3_CONVERSATION_MANAGEMENT.md) |
| **P4** | `p4-complete` | Initial Context Management | `TokenEstimator` (`tiktoken` + conservative fallback), `ContextManager` model-aware budgeting, coherent pair selection, two-step routing + assembly, privacy-safe `metadata.context` diagnostics. | [`docs/P4_CONTEXT_MANAGEMENT.md`](docs/P4_CONTEXT_MANAGEMENT.md) |
| **P5** | `p5-complete` | Projects & Workspace Management | `WorkspaceORM` & `ProjectORM` hierarchy (`Workspace → Projects → Conversations → Messages`), non-destructive `0002` migration (`ws-default` backfill), strict read-only project archival, composite cross-workspace FKs, snapshot prompt composition (`compose_system_prompt`), workspace/project REST endpoints. | [`docs/P5_PROJECTS_WORKSPACES.md`](docs/P5_PROJECTS_WORKSPACES.md) |
| **P6** | `p6-complete` | Persistent Memory Engine | Independent `memory/` package (`MemoryORM`, `MemoryVersionORM`, `MemoryExtractionRunORM`, SQLite `memories_fts`), two-tier extractor (`deterministic` default + optional `model`/`hybrid`), FTS5 BM25 + portable lexical retriever, supersession & soft deletion, bounded `ContextManager` injection, `/v1/memories` CRUD/provenance API. | [`docs/P6_PERSISTENT_MEMORY.md`](docs/P6_PERSISTENT_MEMORY.md) |

### End-to-End Architecture (P0 → P6)

```mermaid
flowchart TD
    Client["API Client"] --> API["FastAPI Layer (api/) — /v1/workspaces, /v1/projects, /v1/conversations, /v1/memories"]
    API --> Service["AgentAPIService + ConversationLockManager"]
    Service --> DB[("SQLite / PostgreSQL (db/ + migrations/ 0003 + memories_fts)")]
    Service -->|"Step 1: resolve_decision()"| GW["ModelGateway (gateway/)"]
    GW --> Router["Deterministic / Semantic / Hybrid Routers + ModelRegistry"]
    Service -->|"Step 2a: retrieve_for_turn(scope, query)"| Mem["MemoryEngine (memory/)"]
    Mem --> DB
    Service -->|"Step 2b: assemble(ProjectSnapshot, Memories, History)"| Ctx["ContextManager + compose_system_prompt (context/)"]
    Ctx -->|"Step 3: run_agent(decision, selected_history, system_prompt)"| GW
    GW --> P0["Deep Agents Runtime + LifecycleTraceCallback (runtime/deep-agents/)"]
    P0 --> Providers["Local vLLM (Qwen2.5-1.5B-Instruct-AWQ) / OpenRouter"]
    Service -->|"Step 4 (post-turn): extract_and_store_turn()"| Mem
```

### Quickstart

```powershell
# 1. Install dependencies with uv
uv sync

# 2. Configure environment (copy placeholder template and adjust if needed)
Copy-Item .env.example .env

# 3. Apply database migrations
uv run alembic upgrade head

# 4. Run all P0–P6 offline unit tests (77 passed)
uv run pytest -v

# 5. Start the FastAPI server (defaults to 127.0.0.1:8080)
uv run python -m api
```

---

## Table of Contents

1. [Phase 0 — First Working AI Agent (Local vLLM)](#phase-0--first-working-ai-agent-local-vllm)
2. [Phase 0 — Execution Trace & Agent Lifecycle Observability](#phase-0--execution-trace--agent-lifecycle-observability)
3. [Phase 1 — Model Gateway Architecture & Handover](#phase-1--model-gateway-architecture--handover)
4. [Phase 2 — API Foundation Architecture & Handover](#phase-2--api-foundation-architecture--handover)
5. [Phase 3 — Conversation Management Architecture & Handover](#phase-3--conversation-management-architecture--handover)
6. [Phase 4 — Initial Context Management Architecture & Handover](#phase-4--initial-context-management-architecture--handover)
7. [Phase 5 — Projects & Workspace Management Architecture & Handover](#phase-5--projects--workspace-management-architecture--handover)
8. [Phase 6 — Persistent Memory Engine Architecture & Handover](#phase-6--persistent-memory-engine-architecture--handover)

---

<a id="phase-0--first-working-ai-agent-local-vllm"></a>
## Phase 0 — First Working AI Agent (Local vLLM)

> Source: [`docs/P0_FIRST_AGENT.md`](docs/P0_FIRST_AGENT.md) · Tag: `p0-complete`

### Overview

This document describes the P0 agent runtime implementation in `harness-lab` using **Deep Agents** (`deepagents`), **LangGraph** (`langgraph`), and a local **vLLM** OpenAI-compatible Chat Completions server via `langchain-openai` (`ChatOpenAI`).

### Architecture and Execution Flow

#### Directory Layout

- `runtime/deep-agents/config.py`: Isolated model provider configuration (`ModelConfig`, `load_model_config`, `create_chat_model`, `ConfigurationError`, `redact_secrets`). All provider-specific logic lives here so another provider (e.g., OpenRouter or a P1 gateway) can be swapped in without modifying agent orchestration.
- `runtime/deep-agents/tools.py`: Deterministic tool definitions (`calculate_total`, `get_default_tools`).
- `runtime/deep-agents/adapter.py`: Deep Agents runtime adapter (`create_runtime_agent`, `execute_task`, `AgentExecutionResult`). Accepts any `BaseChatModel` instance, registers tools through `deepagents.create_deep_agent`, and returns both the final assistant response and structured execution metadata.
- `runtime/deep-agents/__init__.py` & `runtime/__init__.py`: Package exports and import bridge for the hyphenated `runtime/deep-agents/` directory (`from runtime.deep_agents import ...`).
- `src/harness_lab/runtime.py`: Convenience loader `load_deep_agents_runtime()` for installed package consumers.
- `examples/first_agent_demo.py`: Runnable demonstration prompting the agent to calculate `12 × 250` via `calculate_total`.
- `tests/test_runtime_unit.py`: Deterministic unit tests (no network or live inference).
- `tests/test_live_vllm.py`: Opt-in live integration test (`pytest -m live`) targeting the local vLLM endpoint.

#### Execution Flow

1. `load_model_config()` reads `HARNESS_MODEL_BASE_URL`, `HARNESS_MODEL_NAME`, and `HARNESS_MODEL_API_KEY` from the environment (optionally loading `.env`), falling back to local development defaults only when those variables are absent.
2. `create_chat_model()` constructs a `langchain_openai.ChatOpenAI` instance configured for the OpenAI-compatible Chat Completions API (`use_responses_api=False`, `temperature=0.0`).
3. `create_runtime_agent(model=model, tools=...)` calls `deepagents.create_deep_agent(model=..., tools=[calculate_total], system_prompt=...)`, compiling a LangGraph `CompiledStateGraph` with Deep Agents' built-in tools plus `calculate_total`.
4. `execute_task(prompt, model=model)` invokes the compiled LangGraph graph with `{"messages": [{"role": "user", "content": prompt}]}`, records latency, extracts tool calls/results and token usage into `metadata`, and redacts any non-placeholder credentials from errors.

### Dependencies and Versions

Managed via `uv` (`pyproject.toml` and `uv.lock`) on Python 3.11 (`3.11.9` in `.venv`):

| Package | Installed Version | Role |
|---|---|---|
| `deepagents` | `0.7.48` | Agent runtime (`create_deep_agent`) |
| `langgraph` | `1.3.1` | Underlying graph orchestration |
| `langchain` | `1.5.3` | Agent middleware and abstractions |
| `langchain-core` | `1.9.3` | `BaseChatModel`, `@tool`, messages |
| `langchain-openai` | `1.8.8` | `ChatOpenAI` OpenAI-compatible client |
| `openai` | `3.66.0` | Underlying OpenAI HTTP SDK |
| `pydantic` | `2.14.4` | Schema validation and `SecretStr` |
| `python-dotenv` | `1.2.4` | Optional `.env` loading |
| `pytest` | `9.2.0` (dev) | Unit and live integration test runner |

`langchain-openrouter` was removed via `uv remove langchain-openrouter`.

### Environment Configuration

See `.env.example`:

```dotenv
HARNESS_MODEL_BASE_URL=http://localhost:8000/v1
HARNESS_MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct-AWQ
HARNESS_MODEL_API_KEY=EMPTY
```

- When these environment variables are absent, `load_model_config()` defaults to:
  - `base_url`: `http://localhost:8000/v1`
  - `model`: `Qwen/Qwen2.5-1.5B-Instruct-AWQ`
  - `api_key`: `EMPTY`
- When any of these variables is explicitly set to an empty/whitespace value, `load_model_config()` raises `ConfigurationError` without leaking secrets.
- `.env` is listed in `.gitignore` and is never committed.

### How to Run the Demonstration

Ensure the local vLLM server is running on `http://localhost:8000/v1` with tool-choice parsing enabled and `--max-model-len >= 4096`, then run:

```powershell
uv run python examples/first_agent_demo.py
```

Run tests:

```powershell
# Deterministic unit tests (no live inference)
uv run pytest -v

# Live local vLLM integration test
uv run pytest -m live -v
```

### Validation & Test Results

#### 1. Local vLLM Endpoint & Direct Inference

- **`GET http://localhost:8000/v1/models`**: Reachable from Windows; returned model ID `Qwen/Qwen2.5-1.5B-Instruct-AWQ` with `max_model_len: 4096`.
- **Direct `ChatOpenAI` inference**: `ChatOpenAI(...).invoke("Say hello in 3 words.")` succeeded and returned `"Hello there!"` (`input_tokens=36, output_tokens=4, total_tokens=40`).

#### 2. Live Agent Demonstration (`uv run python examples/first_agent_demo.py`)

Exit code: `0`

```text
Prompt: Calculate the total cost of 12 items priced at 250 each. Use the registered calculate_total tool and report the exact result.
Response: The total cost for 12 items priced at 250 each is **$3000**.
Execution metadata:
{
  "model": "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
  "elapsed_ms": 3523.27,
  "message_count": 4,
  "tool_invoked": true,
  "invoked_tool_names": [
    "calculate_total"
  ],
  "tool_calls": [
    {
      "id": "chatcmpl-tool-b9ba3e3d3ee3a5ad",
      "name": "calculate_total",
      "args": {
        "unit_price": 250,
        "quantity": 12
      }
    }
  ],
  "tool_results": [
    {
      "tool_call_id": "chatcmpl-tool-b9ba3e3d3ee3a5ad",
      "name": "calculate_total",
      "content": "{\"total\": 3000}"
    }
  ],
  "token_usage": {
    "input_tokens": 5704,
    "output_tokens": 55,
    "total_tokens": 5759
  }
}
```

#### 3. Deterministic Unit Tests (`uv run pytest -v`)

- **19 passed, 1 deselected (`live`)** (`tests/test_runtime_unit.py`):
  - Default and overridden environment configuration loading
  - Clear `ConfigurationError` on empty environment variables with secret redaction
  - `ChatOpenAI` instantiation (`base_url`, `model`, `api_key="EMPTY"`, `temperature=0.0`, `use_responses_api=False`)
  - `calculate_total` exact integer (`250 × 12 -> {"total": 3000}`), decimal (`19.99 × 3 -> {"total": 59.97}`), zero, and invalid input rejection
  - `calculate_total` registration inside `create_deep_agent`'s `ToolNode`
  - Full `execute_task` LangGraph tool-call loop using deterministic `ScriptedToolChatModel`

#### 4. Live vLLM Integration Test (`uv run pytest -m live -v`)

- **1 passed, 19 deselected** (`tests/test_live_vllm.py::test_live_vllm_agent_invokes_calculate_total`).

### Known Limitations (P0)

- **vLLM server requirements**: Deep Agents binds 9 tools by default (`ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`, `task`, `calculate_total`), consuming ~2,852 input tokens per model turn. The local vLLM server must be started with tool-call parsing enabled (e.g., `--enable-auto-tool-choice --tool-call-parser hermes`) and `--max-model-len >= 4096` (initial run at `2048` without tool-call flags failed with HTTP 400).
- **No P1 gateway yet**: Only direct single-provider configuration (`ChatOpenAI` in `runtime/deep-agents/config.py`) is implemented in P0.
- **Hyphenated runtime directory**: Because `runtime/deep-agents/` contains a hyphen, Python imports it via the `runtime/__init__.py` bridge as `runtime.deep_agents`.

---

<a id="phase-0--execution-trace--agent-lifecycle-observability"></a>
## Phase 0 — Execution Trace & Agent Lifecycle Observability

> Source: [`docs/P0_EXECUTION_TRACE.md`](docs/P0_EXECUTION_TRACE.md) · Tag: `p0-complete`

### Overview

This document explains how the P0 Deep Agents + LangGraph + local vLLM runtime is instrumented to make its end-to-end execution lifecycle observable without introducing external tracing platforms, databases, or a second agent implementation.

All instrumentation attaches directly to the existing `execute_task()` entrypoint in `runtime/deep-agents/adapter.py` via `LifecycleTraceCallback` and `ExecutionTrace` in `runtime/deep-agents/tracing.py`.

### Execution Lifecycle Sequence (Mermaid)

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

### How the Instrumentation Works

#### 1. Callback-Based Observation (`LifecycleTraceCallback`)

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

#### 2. Distinguishing Model Decisions from Python Execution

A core goal of harness observability is proving that a tool actually executed rather than trusting assistant prose:

- `tool_call_decision_detected` carries `"source": "model_decision"` and captures the structured `AIMessage.tool_calls` request emitted by the model.
- `tool_execution_started` and `tool_execution_completed` carry `"source": "python_tool_execution"` and fire only when LangGraph's `ToolNode` actually invokes the Python function `calculate_total`.
- `tool_result_appended` fires when the `tools` node returns its `ToolMessage` state update to LangGraph, strictly before the second `model_invocation_started` event.

#### 3. Secret Redaction & Error Safety

Every recorded prompt, tool payload, response preview, and exception message passes through `redact_secrets()` (from `runtime/deep-agents/config.py`), ensuring non-placeholder credentials (`HARNESS_MODEL_API_KEY`) never appear in `ExecutionTrace.events`, terminal output, metadata, or HTML timelines.

### Captured Live Execution Trace (Qwen2.5-1.5B-Instruct-AWQ)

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

#### Timing Breakdown Observed in the Live Run

- **First model invocation** (`model_invocation_started` #1 -> `model_response_received`): `2663.02 ms` (`2824` input tokens including the Deep Agents system prompt and 9 tool schemas; `30` output tokens).
- **Python tool execution** (`calculate_total(250, 12)`): `0.33 ms` (`tool_result={"total": 3000}`).
- **Second model invocation** (`model_invocation_started` #2 -> `model_response_received`): `253.26 ms` (`2880` input tokens with the appended `ToolMessage`; `25` output tokens — fast due to vLLM prefix caching of the shared prompt + tool schemas).
- **Total graph execution**: `2930.55 ms` (`2964.68 ms` end-to-end from request receipt).

### HTML Execution Timeline & Test Verification

Running `examples/trace_first_agent.py` also generates a self-contained HTML execution timeline from the captured `ExecutionTrace` events at [`docs/P0_EXECUTION_TRACE.html`](docs/P0_EXECUTION_TRACE.html) (use `--no-html` to skip or `--html <path>` to customize).

- **Deterministic unit tests (`uv run pytest -v`)**: `21 passed, 1 deselected` in `1.18s` (covers the full 12-event chronological sequence, `model_decision` vs `python_tool_execution` separation, error capture, secret redaction, and HTML rendering).
- **Live local vLLM integration test (`uv run pytest -m live -v`)**: `1 passed, 21 deselected` in `3.96s` (verifies `model_invocation_count == 2`, `tool_invocation_count == 1`, `tool_result_appended` strictly before the second `model_invocation_started`, and `graph_execution_completed`).

---

<a id="phase-1--model-gateway-architecture--handover"></a>
## Phase 1 — Model Gateway Architecture & Handover

> Source: [`docs/P1_MODEL_GATEWAY.md`](docs/P1_MODEL_GATEWAY.md) · Tag: `p1-complete`

### 1. Architecture & Component Overview

The P1 **Model Gateway** (`gateway/`) sits between the existing P0 Deep Agents + LangGraph runtime (`runtime/deep-agents/`) and external/local model providers (`local_vllm`, `openrouter`), allowing the exact same agent and tool logic to execute across providers via configuration and routing policies.

```mermaid
flowchart TD
    User["User / Caller Task + TaskRequirements"] --> GW["ModelGateway (gateway/gateway.py)"]
    GW --> Probe["probe_providers() (GET /models, 0 calls)"]
    GW --> Router{"Routing Strategy"}

    Router -->|deterministic| Det["DeterministicRouter"]
    Router -->|semantic| Sem["SemanticRouter (advisory)"]
    Router -->|hybrid| Hyb["HybridRouter"]

    Hyb --> Cls["SemanticClassifier (local Qwen default)"]
    Sem --> Cls
    Cls -->|"Validated SemanticClassification JSON"| Hyb
    Hyb -->|"Merge hard constraints + semantic signals"| Det

    Det --> Reg["ModelRegistry (Source of Truth)"]
    Det -->|"RoutingDecision (model + rationale + rejections)"| ProvReg["ProviderRegistry"]

    ProvReg --> VLLM["LocalVLLMProvider (ChatOpenAI -> localhost:8000/v1)"]
    ProvReg --> OR["OpenRouterProvider (ChatOpenAI -> openrouter.ai/api/v1)"]

    VLLM --> P0["P0 execute_task() + LifecycleTraceCallback"]
    OR --> P0
    P0 --> Obs["GatewayCallbackHandler + GenerationBudget + GatewayExecutionRecord"]
```

#### Key Modules

| Module | Responsibility |
|---|---|
| `gateway/registry.py` | In-memory `ModelRegistry`, `ModelSpec`, `ModelPricing`, `HealthStatus`, `ToolCallingStatus`, and `build_default_registry()`. |
| `gateway/providers.py` | `BaseModelProvider` interface, `ProviderRegistry`, `LocalVLLMProvider`, `OpenRouterProvider`, and non-generative `/models` health probing (`ProviderHealthReport`). |
| `gateway/routing.py` | `TaskRequirements`, `RoutingDecision`, `DeterministicRouter`, `SemanticClassifier` (`SemanticClassification` Pydantic schema), `SemanticRouter`, and `HybridRouter`. |
| `gateway/observability.py` | Thread-safe `GenerationBudget` call cap, `GatewayCallbackHandler`, and structured `GatewayExecutionRecord`. |
| `gateway/errors.py` | `ErrorCategory`, `GatewayError` hierarchy (`ProviderExecutionError`, `RoutingError`, `ClassificationError`, `BudgetExceededError`), `classify_provider_exception()`, and `redact_gateway_secrets()`. |
| `gateway/gateway.py` | `ModelGateway` orchestration (`probe_providers`, `route`, `invoke_direct`, `run_agent`) delegating execution directly to P0 `runtime.deep_agents.execute_task()`. |
| `src/harness_lab/gateway.py` | Package convenience loader `load_gateway()`. |

### 2. Provider Interface & Adapters

All providers implement `BaseModelProvider` (`gateway/providers.py`):

- `build_chat_model(spec, *, temperature=0.0, timeout=None, **model_kwargs) -> BaseChatModel`
- `check_health(timeout=5.0) -> ProviderHealthReport`

Implemented providers:

1. **`LocalVLLMProvider` (`provider_name="local_vllm"`)**:
   - Reads `HARNESS_MODEL_BASE_URL` (default `http://localhost:8000/v1`) and `HARNESS_MODEL_API_KEY` (default `EMPTY`).
   - Does **not** require `OPENROUTER_API_KEY`.
   - Configures `ChatOpenAI` with `max_retries=0`, explicit `timeout`, `use_responses_api=False`, and optional `spec.max_tokens`.
2. **`OpenRouterProvider` (`provider_name="openrouter"`)**:
   - Reads `OPENROUTER_API_KEY` (and optional `OPENROUTER_BASE_URL`, default `https://openrouter.ai/api/v1`).
   - Fails explicitly with `ErrorCategory.AUTH` if `OPENROUTER_API_KEY` is missing when building an OpenRouter model.
   - Configures `ChatOpenAI` with `max_retries=0`, explicit `timeout`, `use_responses_api=False`, and `spec.max_tokens=1024`.

Additional providers (e.g., Anthropic, Ollama, or a remote proxy) only require registering a new `BaseModelProvider` subclass in `ProviderRegistry`.

### 3. Model Registry Structure

`ModelRegistry` stores `ModelSpec` entries with:

- `model_key`, `provider`, `model_id`
- `capabilities` (`frozenset[str]`)
- `context_window`
- `supports_tools` and `tool_calling_status` (`VERIFIED`, `UNVERIFIED`, `UNSUPPORTED`) — distinguishing API-advertised capability from live-validated tool execution
- `pricing` (`ModelPricing(input_per_1m_usd, output_per_1m_usd)`)
- `available`, `health_status` (`HEALTHY`, `DEGRADED`, `UNHEALTHY`, `UNKNOWN`)
- `timeout_seconds`, `max_tokens`, `estimated_latency_ms`, `constraints`, `last_error`, `last_checked_at`

Default registered models (`build_default_registry()`):

| `model_key` | Provider | `model_id` | Context | Tool Status | Pricing ($/1M in / out) |
|---|---|---|---|---|---|
| `local-vllm/qwen2.5-1.5b-awq` | `local_vllm` | `Qwen/Qwen2.5-1.5B-Instruct-AWQ` | 4,096 | `verified` | $0.00 / $0.00 |
| `openrouter/gpt-4.1-nano` | `openrouter` | `openai/gpt-4.1-nano` | 1,047,576 | `verified` | $0.10 / $0.40 |
| `openrouter/gemini-2.5-flash-lite` | `openrouter` | `google/gemini-2.5-flash-lite` | 1,048,576 | `verified` | $0.10 / $0.40 |
| `openrouter/gemma-4-26b-a4b-free` | `openrouter` | `google/gemma-4-26b-a4b-it:free` | 262,144 | `unverified` | $0.00 / $0.00 |
| `openrouter/gemma-4-31b-free` | `openrouter` | `google/gemma-4-31b-it:free` | 262,144 | `unverified` | $0.00 / $0.00 |

### 4. Routing Strategies

#### A. Deterministic Routing (`DeterministicRouter`)

Filters all registry models via `evaluate_eligibility()` against hard `TaskRequirements`:
- Availability & `health_status != UNHEALTHY`
- `allowed_providers`
- `requires_tools` and optional `require_verified_tools`
- `required_capabilities`
- `context_window >= max(min_context_window, estimated_input_tokens)`
- `max_latency_ms` and `max_cost_per_1m_usd`

Scores eligible models reproducibly (health, `preferred_provider`, `prefer_local`, `task_category` match, `VERIFIED` tool bonus, cost, latency) and records both `rationale` and `rejected_models`. Raises `RoutingError` if zero models are eligible.

#### B. Semantic Routing (`SemanticClassifier` + `SemanticRouter`)

`SemanticClassifier` invokes a configurable classifier `BaseChatModel` (defaulting to local `Qwen/Qwen2.5-1.5B-Instruct-AWQ` so external credits are not spent on classification) and validates output against the Pydantic `SemanticClassification` schema (`task_category`, `complexity`, `reasoning_required`, `tools_required`, `estimated_context_tokens`, `preferred_capability`, `confidence`, `rationale`). Malformed JSON, schema mismatches, or provider errors raise `ClassificationError`. `SemanticRouter` produces an advisory recommendation only.

#### C. Hybrid Routing (`HybridRouter`)

1. Runs `SemanticClassifier.classify(task)` (optional explicit deterministic fallback only when `allow_deterministic_fallback=True`).
2. Merges semantic signals with caller `TaskRequirements` **without letting semantic outputs weaken hard constraints** (`requires_tools = hard.requires_tools or classification.tools_required`, `estimated_input_tokens = max(hard.estimated_input_tokens, classification.estimated_context_tokens)`).
3. Filters unavailable, unhealthy, incompatible, and over-budget models through `DeterministicRouter`.
4. Ranks eligible models using deterministic scores + semantic alignment bonuses.
5. Raises `RoutingError` if no model is eligible; never silently selects an incompatible model.

### 5. Configuration Example

See `.env.example`:

```dotenv
HARNESS_MODEL_BASE_URL=http://localhost:8000/v1
HARNESS_MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct-AWQ
HARNESS_MODEL_API_KEY=EMPTY

OPENROUTER_API_KEY=your-openrouter-api-key-here
```

Custom registries can also be loaded via `ModelRegistry.from_dicts([...])`.

### 6. Automated Test Results (Offline + P0 Regression)

Command:

```powershell
uv run pytest -v
```

Result: **34 passed, 1 deselected (`live`) in 1.28s**:
- `tests/test_gateway_unit.py` (13 passed): registry validation, provider config/auth isolation, deterministic filtering/reproducibility, semantic classifier JSON/schema validation & failure handling, hybrid hard-constraint precedence & explicit fallback, multi-provider Deep Agents execution switching, timeout/health tracking without silent fallback, error categorization (`401`, `402`, `429`, `500`, connection, timeout), secret redaction, and `GenerationBudget` enforcement.
- `tests/test_runtime_unit.py` (21 passed): all P0 runtime, tool, and execution-trace tests remain green with `runtime/deep-agents/` unmodified.

### 7. Live Model Validation Results & Call Budget

Standardized benchmark prompt:
`"Calculate the total cost of 12 items priced at 250 each. Use the registered calculate_total tool and report the exact result."` (expected tool call: `calculate_total(unit_price=250, quantity=12)` -> `{"total": 3000}`).

#### Provider Connectivity Probes (0 generation calls)
- `local_vllm` (`GET http://localhost:8000/v1/models`): `reachable=True`, `2043.45 ms`, `models_count=1` (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`).
- `openrouter` (`GET https://openrouter.ai/api/v1/models`): `reachable=True`, `1158.05 ms`, `models_count=438`.

#### Live Generation Calls Summary

**Total functional model-generation calls used: 7 / 10** (plus 4 fast-failed pre-generation HTTP rejections documented below):

| Provider & Model ID | Phase / Strategy | Outcome / HTTP Status | Latency (ms) | Functional Calls | Valid Response | Tool Call Emitted & Executed | Notes |
|---|---|---|---|---|---|---|---|
| `openrouter` / `google/gemma-4-26b-a4b-it:free` | Responsiveness (`invoke_direct`) | Error (`429` `rate_limit`) | - | 0 (HTTP 429) | No | Not tested | Upstream `:free` pool rate-limited |
| `openrouter` / `google/gemma-4-31b-it:free` | Responsiveness (`invoke_direct`) | Error (`429` `rate_limit`) | - | 0 (HTTP 429) | No | Not tested | Upstream `:free` pool rate-limited |
| `local_vllm` / `Qwen/Qwen2.5-1.5B-Instruct-AWQ` | Hybrid E2E (`1` classifier + `2` agent) | Success (`200`) | 616.19 (agent) | 3 | Yes (`**$3000**`) | Yes (`calculate_total(250, 12) -> {"total": 3000}`) | Classifier returned `tools_required=false`; HybridRouter still enforced hard `requires_tools=True`; 12 trace events captured |
| `openrouter` / `openai/gpt-4.1-nano` | Initial probe without `max_tokens` | Error (`402` `budget`) | - | 0 (HTTP 402) | No | No | Rejected default 65,536 `max_tokens` vs ~45k credit cap |
| `openrouter` / `google/gemini-2.5-flash-lite` | Initial probe without `max_tokens` | Error (`402` `budget`) | - | 0 (HTTP 402) | No | No | Rejected default 65,535 `max_tokens` vs ~45k credit cap |
| `openrouter` / `openai/gpt-4.1-nano` | Agent tool run (`max_tokens=1024`, deterministic) | Success (`200`) | 4537.41 | 2 | Yes (`$3000`) | Yes (`calculate_total(250, 12) -> {"total": 3000}`) | `4349` in / `39` out (`4388` total tokens); 12 trace events |
| `openrouter` / `google/gemini-2.5-flash-lite` | Agent tool run (`max_tokens=1024`, deterministic) | Success (`200`) | 2259.37 | 2 | Yes (`3000`) | Yes (`calculate_total(250, 12) -> {"total": 3000}`) | `5093` in / `47` out (`5140` total tokens); 12 trace events |

### 8. Known Limitations & Unsupported Capabilities (P1)

- **OpenRouter `:free` models rate-limited (`429`)**: Both `google/gemma-4-26b-a4b-it:free` and `google/gemma-4-31b-it:free` returned HTTP 429 during live validation, so their tool-calling status remains `unverified` in the registry.
- **Explicit `max_tokens` required for low-credit OpenRouter accounts**: Without `max_tokens`, OpenRouter rejects requests defaulting to full completion limits (65k tokens) with HTTP `402`; `ModelSpec.max_tokens=1024` resolves this.
- **No P2/production infrastructure**: Registry and health tracking are in-memory (`ModelRegistry`); no database persistence, distributed health polling, automatic load balancing, or automatic cross-provider retries are included in P1.

### 9. Commands to Run the Gateway & Routing Strategies

```powershell
# 1. Run all offline P0 + P1 deterministic tests
uv run pytest -v

# 2. Deterministic routing (local vLLM)
uv run python examples/gateway_demo.py --strategy deterministic --provider local_vllm

# 3. Deterministic routing (external OpenRouter)
uv run python examples/gateway_demo.py --strategy deterministic --provider openrouter

# 4. Semantic routing (advisory recommendation via local Qwen classifier)
uv run python examples/gateway_demo.py --strategy semantic

# 5. Hybrid routing (local Qwen semantic classification + deterministic hard constraints)
uv run python examples/gateway_demo.py --strategy hybrid --prefer-local

# 6. Budget-capped live validation suite (<= 10 calls)
uv run python examples/validate_p1_live.py
```

---

<a id="phase-2--api-foundation-architecture--handover"></a>
## Phase 2 — API Foundation Architecture & Handover

> Source: [`docs/P2_API_FOUNDATION.md`](docs/P2_API_FOUNDATION.md) · Tag: `p2-complete`

### 1. Architecture & Request Lifecycle

The P2 HTTP API layer (`api/`) exposes the P1 Model Gateway (`gateway/`) and P0 Deep Agents runtime (`runtime/deep-agents/`) over FastAPI without embedding routing or model-provider logic inside HTTP handlers.

```mermaid
flowchart LR
    Client["API Client"] --> MW["FastAPI Middleware (X-Request-ID + Structured JSON Logs)"]
    MW --> Routes["API Routes (api/routes.py)"]
    Routes -->|"Pydantic Validation (422 on invalid)"| Service["AgentAPIService (api/service.py)"]
    Service -->|"asyncio.wait_for timeout (504)"| GW["ModelGateway (gateway/gateway.py)"]
    GW --> Runtime["Deep Agents Runtime (runtime/deep-agents/)"]
    Runtime --> Provider["Local vLLM / OpenRouter"]
    GW -.->|"GatewayError / RoutingError / ProviderExecutionError"| ErrMap["map_exception_to_http() (api/errors.py)"]
    ErrMap -.->|"422 / 429 / 502 / 503 / 504 / 500 + X-Request-ID"| Client
```

#### Synchronous Gateway Execution & Timeout Behavior

`ModelGateway.run_agent()` is **synchronous** (`execute_task()` -> LangGraph `agent.invoke(...)` -> blocking OpenAI/httpx client calls). To avoid blocking FastAPI's asyncio event loop:

- `AgentAPIService.run_agent()` executes `gateway.run_agent(...)` in a worker thread via `asyncio.to_thread(...)`, bounded by `asyncio.wait_for(..., timeout=settings.request_timeout_seconds)`.
- The same `settings.request_timeout_seconds` value is also forwarded to `gateway.run_agent(..., timeout=timeout_s)` -> `ChatOpenAI(..., timeout=timeout_s)` so underlying HTTP requests enforce provider-level socket timeouts.
- **When a request exceeds the API timeout**: `asyncio.wait_for` stops waiting and FastAPI immediately returns `504 Gateway Timeout` (`code="request_timeout"`) to the HTTP client. However, cancelling the awaited `asyncio.to_thread` future **does not forcibly terminate the Python worker thread** — the underlying synchronous work inside that worker thread can continue running in the background until its own provider-level socket timeout expires or the call returns.

#### Error Propagation & Status Mapping

All exceptions raised inside the service layer or Model Gateway are intercepted by `api/errors.py` (`map_exception_to_http()`), sanitized with `redact_gateway_secrets()`, and returned as a consistent `ErrorResponse` envelope carrying `request_id` (and `X-Request-ID` header), with zero raw stack traces or credentials exposed:

| Condition / Exception | HTTP Status | Error Code |
|---|---|---|
| Request schema / `ValueError` validation failure | `422` | `validation_error` |
| `GenerationBudget` exhausted or provider `429` rate limit | `429` | `generation_budget_exhausted` / `provider_rate_limited` |
| `ClassificationError` or upstream `5xx` / connection / invalid request | `502` | `semantic_classification_failed` / `provider_unavailable` / `provider_rejected_request` |
| `RoutingError` (no eligible model) / `ServiceNotReadyError` / provider auth or `402` quota | `503` | `no_eligible_model` / `service_unavailable` / `provider_auth_error` / `provider_quota_exceeded` |
| `APIRequestTimeoutError` or provider timeout | `504` | `request_timeout` / `provider_timeout` |
| Unexpected internal exception | `500` | `internal_server_error` |

### 2. Project File Structure (P2)

```text
api/
├── __init__.py       # Package exports (app, create_app, APISettings, schemas, service)
├── __main__.py       # CLI entrypoint (`uv run python -m api`)
├── app.py            # FastAPI factory, lifespan, request-ID & JSON logging middleware, exception handlers
├── config.py         # Environment-driven APISettings (`load_api_settings`)
├── errors.py         # Gateway-to-HTTP mapping and secret redaction
├── routes.py         # Thin HTTP routes (/health, /health/ready, /v1/agent/run)
└── schemas.py        # Pydantic v2 request, response, health, and error models with OpenAPI examples
src/harness_lab/api.py
tests/test_api_unit.py
docs/P2_API_FOUNDATION.md
```

### 3. Endpoint Documentation

OpenAPI documentation is enabled on the running server:
- **Swagger UI**: `GET /docs`
- **ReDoc**: `GET /redoc`
- **OpenAPI JSON**: `GET /openapi.json`

#### A. `GET /health`

Basic application liveness check. Independent of gateway or provider availability.

```json
{
  "status": "ok",
  "app_name": "Harness Lab API",
  "version": "0.2.0",
  "environment": "development"
}
```

#### B. `GET /health/ready`

Checks API initialization, `ModelGateway` initialization, and registered provider availability via non-generative `/models` probes (`0` generation calls). Returns `200` (`ready` when all providers reachable, `degraded` when at least one provider is reachable) or `503` (`not_ready` when API, gateway, or all providers are down).

```json
{
  "status": "ready",
  "request_id": "req-2db5c4240243",
  "components": {
    "api": {"status": "healthy", "details": {"environment": "development"}},
    "gateway": {
      "status": "healthy",
      "details": {
        "registered_models": 5,
        "registered_providers": ["local_vllm", "openrouter"]
      }
    },
    "provider:local_vllm": {
      "status": "healthy",
      "details": {"reachable": true, "models_count": 1, "latency_ms": 2051.01}
    },
    "provider:openrouter": {
      "status": "healthy",
      "details": {"reachable": true, "models_count": 438, "latency_ms": 1377.21}
    }
  }
}
```

#### C. `POST /v1/agent/run`

Validates the request, delegates routing and execution to `ModelGateway.run_agent()`, enforces an API-level wall-clock timeout, and returns sanitized execution output and metadata.

Request Example:

```json
{
  "input": "Calculate the total cost of 12 items priced at 250 each. Use the registered calculate_total tool and report the exact result.",
  "strategy": "deterministic",
  "provider": "local_vllm",
  "requires_tools": true,
  "max_output_tokens": 256,
  "metadata": {"trace_demo": "p2-live-e2e"}
}
```

Response Example (`200 OK`):

```json
{
  "request_id": "p2-live-e2e-001",
  "status": "completed",
  "output": "The total cost for 12 items priced at 250 each is **$3000**.",
  "selected_provider": "local_vllm",
  "selected_model": "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
  "routing_strategy": "deterministic",
  "execution_duration_ms": 3075.28,
  "metadata": {
    "model_invocation_count": 2,
    "tool_invocation_count": 1,
    "tool_invoked": true,
    "invoked_tool_names": ["calculate_total"],
    "tool_calls": [
      {
        "id": "chatcmpl-tool-ad718a94888b3fff",
        "name": "calculate_total",
        "args": {"unit_price": 250, "quantity": 12}
      }
    ],
    "tool_results": [
      {
        "tool_call_id": "chatcmpl-tool-ad718a94888b3fff",
        "name": "calculate_total",
        "content": "{\"total\": 3000}"
      }
    ],
    "token_usage": {
      "input_tokens": 5704,
      "output_tokens": 55,
      "total_tokens": 5759
    },
    "routing_rationale": [
      "Evaluated 5 models; 1 eligible, 4 rejected.",
      "Selected local-vllm/qwen2.5-1.5b-awq (score=78.5): +20 healthy, +25 preferred_provider=local_vllm, +15 verified_tool_calling, +10 zero_cost, +8.50 latency_score."
    ],
    "rejected_models": {
      "openrouter/gemma-4-26b-a4b-free": ["provider='openrouter' not in allowed_providers=['local_vllm']"],
      "openrouter/gemma-4-31b-free": ["provider='openrouter' not in allowed_providers=['local_vllm']"],
      "openrouter/gpt-4.1-nano": ["provider='openrouter' not in allowed_providers=['local_vllm']"],
      "openrouter/gemini-2.5-flash-lite": ["provider='openrouter' not in allowed_providers=['local_vllm']"]
    },
    "fallback_used": false,
    "request_metadata": {"trace_demo": "p2-live-e2e"}
  }
}
```

Error Example (`503 Service Unavailable`):

```json
{
  "request_id": "req-91e4f0b2c810",
  "error": {
    "code": "no_eligible_model",
    "category": "routing",
    "message": "Requested model 'nonexistent/model' is not registered.",
    "details": {
      "rejected_models": {}
    }
  }
}
```

### 4. Test Results (P2)

#### Offline Automated Test Suite (`uv run pytest -v`)

- **46 passed, 1 deselected (`live`) in 2.16s** (expanded to 47 passed during the P2 audit):
  - `tests/test_api_unit.py`: settings validation, FastAPI lifespan startup/shutdown, `/health`, `/health/ready` (`ready`, `degraded`, `503 not_ready`), OpenAPI `/openapi.json` & `/docs`, `POST /v1/agent/run` across `deterministic`, `semantic`, and `hybrid` strategies, provider/model preference, `422` payload validation, `502`/`503`/`504`/`500` error mapping, API-level timeout (`504`), event-loop non-blocking, `X-Request-ID` propagation, and secret/exception redaction.
  - `tests/test_gateway_unit.py` (`13` passed): P1 Model Gateway regression suite.
  - `tests/test_runtime_unit.py` (`21` passed): P0 Deep Agents runtime & tracing regression suite.

#### Live End-to-End API Execution (Uvicorn + Local vLLM)

Started `uvicorn api.app:app --host 127.0.0.1 --port 8080` and executed live HTTP calls:
- `GET /health` → `200 OK` (`0.4 ms`, `X-Request-ID: req-e8c3aeb13cdc`)
- `GET /health/ready` → `200 OK` (`3431.24 ms`, `provider:local_vllm` reachable with `1` model, `provider:openrouter` reachable with `438` models)
- `GET /openapi.json` → `200 OK` (`['/health', '/health/ready', '/v1/agent/run']`)
- `POST /v1/agent/run` (`X-Request-ID: p2-live-e2e-001`) → `200 OK` (`3075.28 ms`), routed to `local_vllm` (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`), invoked `calculate_total(unit_price=250, quantity=12)` → `{"total": 3000}`, and returned `**$3000**`.

Captured Uvicorn structured logs:

```text
{"event": "api_startup", "app_name": "Harness Lab API", "version": "0.2.0", "environment": "development"}
{"event": "http_request", "request_id": "req-e8c3aeb13cdc", "method": "GET", "path": "/health", "status_code": 200, "duration_ms": 0.4}
{"event": "http_request", "request_id": "req-2db5c4240243", "method": "GET", "path": "/health/ready", "status_code": 200, "duration_ms": 3431.24}
{"event": "http_request", "request_id": "req-ba3391bf73f6", "method": "GET", "path": "/openapi.json", "status_code": 200, "duration_ms": 16.79}
HTTP Request: POST http://localhost:8000/v1/chat/completions "HTTP/1.1 200 OK"
HTTP Request: POST http://localhost:8000/v1/chat/completions "HTTP/1.1 200 OK"
{"event": "http_request", "request_id": "p2-live-e2e-001", "method": "POST", "path": "/v1/agent/run", "status_code": 200, "duration_ms": 3076.57}
{"event": "api_shutdown"}
```

### 5. Commands to Start and Test the API

```powershell
# Run all offline P0, P1, and P2 tests
uv run pytest -v

# Start the FastAPI server (defaults to 127.0.0.1:8080 via .env / APISettings)
uv run python -m api
# or:
uv run uvicorn api.app:app --host 127.0.0.1 --port 8080

# Call endpoints from PowerShell
Invoke-RestMethod -Uri "http://127.0.0.1:8080/health"
Invoke-RestMethod -Uri "http://127.0.0.1:8080/health/ready"
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8080/v1/agent/run" `
  -ContentType "application/json" `
  -Body '{"input":"Calculate the total cost of 12 items priced at 250 each using calculate_total.","strategy":"deterministic","provider":"local_vllm","requires_tools":true}'
```

### 6. Known Limitations (P2)

- **Synchronous request/response only**: No streaming/SSE, WebSockets, or background job execution in P2.
- **Stateless requests**: No conversation persistence, database storage, user authentication, or rate-limiting middleware at the HTTP layer yet (all deferred to later milestones).
- **In-memory gateway registry**: `/health/ready` updates the in-memory `ModelRegistry` health state during probes; multi-worker Uvicorn setups would each maintain independent in-memory registry state.

---

<a id="phase-3--conversation-management-architecture--handover"></a>
## Phase 3 — Conversation Management Architecture & Handover

> Source: [`docs/P3_CONVERSATION_MANAGEMENT.md`](docs/P3_CONVERSATION_MANAGEMENT.md) · Tag: `p3-complete`

### 1. Architecture & Data Model

P3 adds persistent, multi-turn conversation management on top of the existing P0 Deep Agents runtime (`runtime/deep-agents/`), P1 Model Gateway (`gateway/`), and P2 FastAPI layer (`api/`).

```mermaid
flowchart TD
    Client["API Client"] --> Routes["FastAPI Routes (api/routes.py)"]
    Routes --> Service["AgentAPIService (api/service.py)"]
    Service --> Lock["ConversationLockManager (per conversation_id)"]
    Lock --> Repo["ConversationRepository (db/repository.py)"]
    Repo --> DB[("SQLite / PostgreSQL via SQLAlchemy 2.x + Alembic")]
    Service -->|"history=[user/assistant...] + current prompt"| GW["ModelGateway.run_agent()"]
    GW --> P0["P0 execute_task(history=...)"]
    P0 --> Provider["Local vLLM / OpenRouter"]
```

#### Entity Relationship Diagram

```mermaid
erDiagram
    CONVERSATIONS ||--o{ MESSAGES : contains
    CONVERSATIONS {
        string id PK
        string title
        string status "active | archived"
        json metadata_json
        datetime created_at
        datetime updated_at
        datetime last_message_at
    }
    MESSAGES {
        string id PK
        string conversation_id FK
        string role "user | assistant"
        text content
        string status "completed | failed"
        int sequence_number "unique per conversation_id"
        datetime created_at
        json metadata_json
    }
```

#### Multi-Turn Execution & Failure Semantics

1. `AgentAPIService.send_message()` runs inside `asyncio.to_thread()` bounded by `asyncio.wait_for(..., timeout=settings.request_timeout_seconds)`.
2. Inside the worker thread, `ConversationLockManager.acquire(conversation_id)` serializes concurrent turns for the same conversation without blocking other conversations.
3. `ConversationRepository.begin_user_turn()` verifies the conversation exists (`404` otherwise) and is `active` (`409` if archived), loads all prior `completed` messages in `sequence_number ASC` order, enforces `HARNESS_CONVERSATION_MAX_HISTORY_MESSAGES` (`422 context_limit_exceeded` if reached — **never silently discarding messages**), and persists the incoming user message initially with `status="failed"` so a mid-flight crash cannot pollute future context.
4. `ModelGateway.run_agent(..., history=history_payload)` passes the reconstructed `[user, assistant, ...]` history plus the current user prompt to `execute_task()`, which slices turn-local messages (`messages[input_message_count:]`) when extracting `response`, `tool_calls`, and `tool_results`.
5. **On success**: `complete_user_turn()` atomically promotes the user message to `status="completed"`, inserts the assistant message (`status="completed"`), and updates `updated_at` and `last_message_at`.
6. **On failure**: `fail_user_turn()` preserves the user message with `status="failed"` and redacted `execution_error` metadata, creates **no** fabricated assistant reply, preserves all earlier messages, and excludes the failed turn from future `completed` context.

### 2. Database Schema & Migrations

- **ORM & Driver**: SQLAlchemy 2.x (`db/models.py`, `db/session.py`, `db/repository.py`), enabling `PRAGMA foreign_keys=ON` and `WAL` mode on SQLite connections while keeping business logic decoupled behind `ConversationRepository` for PostgreSQL migration.
- **Migrations**: Alembic (`alembic.ini`, `migrations/env.py`, `migrations/versions/0001_initial_conversations.py`).
- **Constraints & Indexes**:
  - `messages.conversation_id` -> `conversations.id` (`ON DELETE CASCADE`)
  - `UniqueConstraint("conversation_id", "sequence_number")` guaranteeing deterministic chronological ordering even when timestamps match
  - Indexes on `conversations(status)`, `conversations(last_message_at, created_at)`, and `messages(conversation_id, status, sequence_number)`.

#### Migration Commands

```powershell
# Apply migrations manually against HARNESS_DATABASE_URL (default sqlite:///data/harness_lab.db)
uv run alembic upgrade head

# Check current schema revision
uv run alembic current
```

When `HARNESS_DB_AUTO_MIGRATE=true` (default), FastAPI also runs `alembic upgrade head` automatically during application startup.

### 3. API Endpoints & Examples

| Endpoint | Purpose |
|---|---|
| `POST /v1/conversations` | Create a new conversation (`201 Created`). |
| `GET /v1/conversations` | Paginated conversation summaries ordered by recent activity (`limit`, `offset`, `status`). |
| `GET /v1/conversations/{conversation_id}` | Conversation metadata + `message_count` / `completed_message_count` (`404` if unknown). |
| `GET /v1/conversations/{conversation_id}/messages` | Paginated chronological message history (`sequence_number ASC`, `404` if unknown). |
| `POST /v1/conversations/{conversation_id}/messages` | Append user message, inject prior completed history, execute agent via Model Gateway, and persist response. |

### 4. Live Multi-Turn & Restart Verification (Local Qwen)

Executed against a real Uvicorn server (`127.0.0.1:8081`), SQLite (`sqlite:///data/harness_lab.db`), and local vLLM (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`):

#### Turn 1 (`POST /v1/conversations/conv-7e1535597135/messages`)

- Input: `"Calculate the cost of 12 items at 250 each."` (`history_messages_used: 0`)
- Tool call: `calculate_total(unit_price=250, quantity=12)` → `{"total": 3000}` (`5728` tokens, `2910.63 ms`)
- Output: `"The total cost for 12 items at $250 each is $3000."`

#### Turn 2 (`POST /v1/conversations/conv-7e1535597135/messages`)

- Input: `"What if the quantity becomes 20?"` (`history_messages_used: 2`)
- Tool call: `calculate_total(unit_price=250, quantity=20)` → `{"total": 5000}` (`5808` tokens, `583.01 ms`)
- Output: `"The total cost for 20 items at $250 each is $5000."`

#### Restart Persistence Evidence

After terminating Uvicorn process #1 and starting fresh Uvicorn process #2 against `sqlite:///data/harness_lab.db`:

- `GET /v1/conversations/conv-7e1535597135` returned `200 OK` (`status="active"`, `message_count=4`, `completed_message_count=4`).
- `GET /v1/conversations/conv-7e1535597135/messages` returned `200 OK` with all 4 messages in strict chronological order:
  1. `seq=1`, `role="user"`, `status="completed"`: `"Calculate the cost of 12 items at 250 each."`
  2. `seq=2`, `role="assistant"`, `status="completed"`: `"The total cost for 12 items at $250 each is $3000."`
  3. `seq=3`, `role="user"`, `status="completed"`: `"What if the quantity becomes 20?"`
  4. `seq=4`, `role="assistant"`, `status="completed"`: `"The total cost for 20 items at $250 each is $5000."`

### 5. Automated Test Results (`uv run pytest -v`)

- **54 passed, 1 deselected (`live`) in 4.52s** (0 warnings):
  - `tests/test_conversations_unit.py` (`7` passed): Alembic migrations + SQLite FK enforcement, conversation CRUD + activity ordering + pagination + `404`s, multi-turn history reconstruction + tool calls + conversation isolation, archived (`409`) & context limit (`422`) enforcement, failed execution preservation + secret redaction + exclusion from future context, concurrent requests serialized cleanly via per-conversation lock, and persistence across API restarts.
  - `tests/test_api_unit.py` (`13` passed): P2 API regression suite.
  - `tests/test_gateway_unit.py` (`13` passed): P1 Model Gateway regression suite.
  - `tests/test_runtime_unit.py` (`21` passed): P0 Deep Agents runtime & tracing regression suite.

### 6. Known Limitations (P3)

- **Hard context-limit cutoff**: When completed history reaches `HARNESS_CONVERSATION_MAX_HISTORY_MESSAGES` (default `50`), new turns return `422 context_limit_exceeded` instead of truncating or summarizing messages (summarization/compression is deferred to later milestones).
- **Single-process locking**: `ConversationLockManager` uses in-process `threading.Lock` objects per `conversation_id`; multi-process horizontal scaling will require a shared database/distributed lock later.
- **No auth or streaming**: Multi-user authorization, RAG, long-term memory, and SSE/WebSocket streaming remain out of scope for P3.

### 7. Startup & Testing Commands (P3)

```powershell
# Run Alembic database migrations
uv run alembic upgrade head

# Run all P0, P1, P2, and P3 offline unit tests
uv run pytest -v

# Start the FastAPI server (defaults to 127.0.0.1:8080 and sqlite:///data/harness_lab.db)
uv run python -m api
```

---

<a id="phase-4--initial-context-management-architecture--handover"></a>
## Phase 4 — Initial Context Management Architecture & Handover

> Source: [`docs/P4_CONTEXT_MANAGEMENT.md`](docs/P4_CONTEXT_MANAGEMENT.md) · Tag: `p4-complete`

### 1. Context Architecture

P4 introduces a dedicated, HTTP-independent **Context Management Layer** (`context/`) between persistent conversation history (`db/`), the P1 Model Gateway (`gateway/`), and the P0 Deep Agents runtime (`runtime/deep-agents/`).

```mermaid
flowchart TD
    Req["POST /v1/conversations/{id}/messages"] --> Repo["Load prior completed messages (db/repository.py)"]
    Repo --> Step1["Step 1: ModelGateway.resolve_decision() -> ModelSpec"]
    Step1 -->|"ModelSpec.context_window & max_tokens"| Step2["Step 2: ContextManager.assemble()"]
    Step2 -->|"Reserve output + safety margin"| Budget["Compute effective input budget"]
    Budget -->|"Estimate system + tools + current input"| Fixed["Subtract fixed overhead"]
    Fixed -->|"Select contiguous recent (user, assistant) pairs"| Hist["Selected History + Excluded Diagnostics"]
    Hist -->|"history_payload + fixed RoutingDecision"| Step3["Step 3: ModelGateway.run_agent(decision=..., history=...)"]
    Step3 --> P0["P0 execute_task() -> Local vLLM / OpenRouter"]
```

#### Key Modules

| Module | Responsibility |
|---|---|
| `context/estimator.py` | `TokenEstimator`, `TokenEstimate` (`tiktoken` `o200k_base` / `cl100k_base` with conservative `chars / 3.5` fallback). |
| `context/manager.py` | `ContextManager`, `ContextBudgetConfig`, `ContextAssembly`, `ContextMessage`, `ExcludedMessage`, `ContextBudgetError`. |
| `context/__init__.py` | Public exports for the context layer. |
| `src/harness_lab/context.py` | Convenience package bridge (`load_context()`). |

### 2. Token-Budget Calculation

For a selected `ModelSpec` from the P1 Model Registry:

1. **Output reservation**:
   - Uses `requested_output_tokens` if supplied, otherwise `min(default_output_reserve_tokens, model_spec.max_tokens)` when `model_spec.max_tokens` is configured, else `default_output_reserve_tokens` (`512`).
   - Caps reservation at `model_spec.max_tokens` with an explicit warning if the caller asks for more.
2. **Effective input budget**:
   ```text
   available_input_from_model = model_spec.context_window - reserved_output_tokens - safety_margin_tokens
   effective_input_budget     = min(available_input_from_model, max_input_token_budget)   # if max_input_token_budget is set
   ```
3. **Fixed non-history overhead**:
   ```text
   fixed_required_tokens = priming_tokens (3) + system_prompt_tokens + tool_schema_tokens + current_input_tokens
   ```
   - When invoked via the Deep Agents API service, `tool_schema_tokens` accounts for Deep Agents' built-in tools + default toolset (`DEFAULT_DEEP_AGENTS_BUILTIN_TOOL_OVERHEAD_TOKENS = 2900`).
   - If `fixed_required_tokens > effective_input_budget`, `ContextManager.assemble()` raises `ContextBudgetError` (`422 context_budget_exceeded`) rather than truncating system instructions or the current user prompt.
4. **Remaining history budget**:
   ```text
   remaining_for_history = effective_input_budget - fixed_required_tokens
   ```
5. **Approximation provenance**: All cross-model `tiktoken` counts and heuristic fallback counts explicitly set `tokens_approximate = True` and report `estimation_method` (e.g., `"tiktoken:cl100k_base"`, `"tiktoken:o200k_base"`, or `"heuristic:chars_per_3.5"`).

### 3. History-Selection Algorithm

`ContextManager.assemble()` executes a deterministic, reproducible selection sequence:

1. **Chronological normalization & status filtering**:
   - Sorts input messages by `sequence_number ASC`.
   - Excludes any message where `status != "completed"`, content is blank, or role is unsupported (`reason="incomplete_or_failed_status"`).
2. **Coherent interaction-pair grouping**:
   - Groups adjacent `(user, assistant)` pairs into atomic units via `_group_coherent_units()` so pruning older history never leaves an orphaned assistant response without its user prompt.
3. **Most-recent contiguous suffix selection**:
   - Iterates interaction units from **newest to oldest** (`reversed(units)`).
   - Selects each unit if it fits within `remaining_for_history` (and `HARNESS_CONTEXT_MAX_HISTORY_MESSAGES` if configured).
   - Once a unit exceeds the budget, stops selecting older units (`exceeds_token_budget` / `exceeds_max_history_messages`, then `older_than_budget_cutoff` for all earlier units) so retained history always remains a contiguous recent tail.
4. **Chronological re-assembly & privacy-safe diagnostics**:
   - Reverses selected units back into strict `sequence_number ASC` order.
   - Emits `excluded_messages` with `{id, role, sequence_number, estimated_tokens, reason}` and `warnings` — never silently dropping history and never logging full private message bodies in diagnostics.

### 4. Configuration

Environment variables (defaults tuned for local `Qwen/Qwen2.5-1.5B-Instruct-AWQ`, `context_window=4096`):

- `HARNESS_CONTEXT_SAFETY_MARGIN=256`
- `HARNESS_CONTEXT_OUTPUT_RESERVE=512`
- `HARNESS_CONTEXT_MAX_INPUT_TOKENS=` (optional hard input cap)
- `HARNESS_CONTEXT_MAX_HISTORY_MESSAGES=` (optional soft selection cap)
- `HARNESS_CONTEXT_TOKEN_ESTIMATION_MODE=auto` (`auto`, `tiktoken`, or `heuristic`)

### 5. Live Execution Evidence (Local Qwen Context Selection)

Executed a 4-turn conversation (`conv-0fd754265b2e`) through Uvicorn against `Qwen/Qwen2.5-1.5B-Instruct-AWQ` (`context_window=4096`, `max_output_tokens=256`, `safety_margin=256`, `effective_input_budget=3584`):

| Turn | Prompt Summary | Available History | Selected | Excluded | Est. Input Tokens (Utilization) | Outcome |
|---|---|---|---|---|---|---|
| Turn 1 | Long archive note alpha (`~336` tokens) | 0 | 0 | 0 | `3294` (`91.91%`) | `"Acknowledged."` |
| Turn 2 | Long archive note beta (`~336` tokens) | 2 | 0 | 2 (`seq 1, 2` `exceeds_token_budget`) | `3294` (`91.91%`) | `"Acknowledged."` |
| Turn 3 | `"Calculate the cost of 12 items at 250 each using calculate_total."` | 4 | 2 (`Turn 2` retained) | 2 (`Turn 1` `exceeds_token_budget`) | `3322` (`92.69%`) | Invoked `calculate_total(250, 12)` → `"The total cost for 12 items at $250 each is $3000."` |
| Turn 4 | `"What if the quantity becomes 20? Use calculate_total."` | 6 | 4 (`Turns 2 & 3` retained) | 2 (`Turn 1` `msg-2174954efda8` + `msg-7d98f4fadd5a`, `exceeds_token_budget`) | `3360` (`93.75%`) | Used Turn 3 retained context → `"The total cost for 20 items at $250 each is $5000."` |

Captured Turn 4 `metadata.context` payload:

```json
{
  "conversation_id": "conv-0fd754265b2e",
  "selected_provider": "local_vllm",
  "selected_model": "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
  "context_window": 4096,
  "total_context_budget": 4096,
  "estimated_input_tokens": 3360,
  "reserved_output_tokens": 256,
  "safety_margin_tokens": 256,
  "remaining_token_capacity": 224,
  "context_utilization_pct": 93.75,
  "history_messages_available": 6,
  "history_messages_selected": 4,
  "history_messages_excluded": 2,
  "excluded_messages": [
    {
      "id": "msg-2174954efda8",
      "role": "user",
      "sequence_number": 1,
      "estimated_tokens": 336,
      "reason": "exceeds_token_budget"
    },
    {
      "id": "msg-7d98f4fadd5a",
      "role": "assistant",
      "sequence_number": 2,
      "estimated_tokens": 8,
      "reason": "exceeds_token_budget"
    }
  ],
  "tokens_approximate": true,
  "estimation_method": "tiktoken:cl100k_base",
  "warnings": [
    "Excluded 2 older history message(s) to fit model context budget."
  ]
}
```

### 6. Test Results (`uv run pytest -v`)

- **61 passed, 1 deselected (`live`) in 5.52s** across all P0–P4 suites:
  - `tests/test_context_unit.py` (`7` passed): token estimator (`tiktoken` `cl100k_base`/`o200k_base` & `heuristic` fallback), P4 config validation, output reservation & tool-schema overhead, model-specific context windows (`500` vs `32000`), coherent pair preservation & failed message exclusion, oversized current input (`ContextBudgetError`), and end-to-end API context selection + `422 context_budget_exceeded`.
  - `tests/test_conversations_unit.py` (`7` passed): P3 regression.
  - `tests/test_api_unit.py` (`13` passed): P2 regression.
  - `tests/test_gateway_unit.py` (`13` passed): P1 regression.
  - `tests/test_runtime_unit.py` (`21` passed): P0 regression.

### 7. Known Limitations (P4)

- **Approximate token counts for non-OpenAI models**: `tiktoken:cl100k_base` is used as a close conservative estimator for Qwen/Gemini models rather than bundling model-specific HuggingFace tokenizers (`tokens_approximate=True`).
- **Contiguous recency pruning only**: Older excluded turns are not summarized, compressed, or retrieved semantically (deferred to later milestones).
- **Fixed Deep Agents tool overhead estimate in API service**: When invoking Deep Agents through `AgentAPIService`, `DEFAULT_DEEP_AGENTS_BUILTIN_TOOL_OVERHEAD_TOKENS` (`2900`) is used as a constant overhead estimate rather than re-compiling the graph per request.

### 8. Startup & Testing Commands (P4)

```powershell
# Run database migrations
uv run alembic upgrade head

# Run all P0, P1, P2, P3, and P4 offline tests
uv run pytest -v

# Start the FastAPI server
uv run python -m api
```

---

<a id="phase-5--projects--workspace-management-architecture--handover"></a>
## Phase 5 — Projects & Workspace Management Architecture & Handover

> Source: [`docs/P5_PROJECTS_WORKSPACES.md`](docs/P5_PROJECTS_WORKSPACES.md) · Tag: `p5-complete`

### 1. Architecture & Hierarchy

P5 adds persistent workspaces and projects above P3/P4 conversations while preserving full backwards compatibility for standalone conversations:

- **Hierarchy:** `Workspace` (`ws-default` or user-created `ws-...`) → `Project` (`proj-...`, with persistent `instructions` & `shared_context`) → `Conversation` (`conv-...`, optional `project_id`) → `Messages`.
- **Workspace Isolation:** Enforced as application- and database-level data scoping (`workspace_id` FKs and composite `fk_conversations_project_same_workspace` constraint preventing cross-workspace conversation-to-project links). Authentication and multi-user access control remain deferred to later milestones.
- **Strictly Read-Only Project Archival:** `POST /v1/projects/{id}/archive` sets `status="archived"` and `archived_at`. Archived projects reject edits (`PATCH`), new associations (`PUT`), and new conversation turns (`POST .../messages`) with `409 project_archived`, while preserving readable history and allowing conversation disassociation (`DELETE .../project`) to continue standalone.

### 2. Database Migration (`0001 -> 0002`)

- [`migrations/versions/0002_workspaces_and_projects.py`](migrations/versions/0002_workspaces_and_projects.py) creates `workspaces` and `projects`, seeds `ws-default`, backfills existing conversations to `workspace_id='ws-default'` and `project_id=None`, and preserves existing `conversations` and `messages` rows.
- [`migrations/env.py`](migrations/env.py) disables SQLite `PRAGMA foreign_keys=OFF` outside `context.begin_transaction()`, runs `PRAGMA foreign_key_check` after commit, and restores `PRAGMA foreign_keys=ON` inside `try ... finally`.

### 3. Context & Inference Integration

- [`context/manager.py`](context/manager.py) provides `compose_system_prompt()`, appending delimited `## Project Context`, `### Project Instructions`, and `### Shared Context` sections below verbatim `DEFAULT_SYSTEM_PROMPT`.
- `ConversationRepository.begin_user_turn_snapshot()` snapshots `ProjectDTO` inside the per-conversation turn lock and transaction so token budgeting in `ContextManager` and runtime execution in `ModelGateway.run_agent(..., system_prompt=...)` always see the exact same prompt string (`effective_system_prompt`).
- Oversized composed prompts raise `ContextBudgetError` (`422 context_budget_exceeded`) without silently truncating project instructions or bypassing context windows.

### 4. API Endpoints Added

- `GET /v1/workspaces` · `POST /v1/workspaces` · `GET /v1/workspaces/{workspace_id}`
- `POST /v1/projects` · `GET /v1/projects` · `GET /v1/projects/{project_id}` · `PATCH /v1/projects/{project_id}` · `POST /v1/projects/{project_id}/archive` · `GET /v1/projects/{project_id}/conversations`
- `PUT /v1/conversations/{conversation_id}/project` · `DELETE /v1/conversations/{conversation_id}/project`
- Updated `POST /v1/conversations` (`workspace_id`, `project_id`) & `GET /v1/conversations` (`workspace_id`, `project_id` query filters).

### 5. Test Results & Live Verification

- **Offline Suite:** `70 passed, 1 deselected` (`tests/test_projects_workspaces_unit.py`: `9` passed + all `61` P0–P4 regression tests).
- **Live Local vLLM Verification (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`):** Project `proj-7319f26d8107` (`Shared Context: "Widget-X unit price is 250."`, `project_context_tokens=55`) supplied shared pricing across two isolated conversations (`conv-a936517b60e4` → `3000`, `conv-3b8f547ef6cf` → `1000`) and persisted cleanly across API restart (`conv-a936517b60e4` Turn 2 → `5000`).

### 6. Startup & Testing Commands (P5)

```powershell
# Apply P5 database migrations
uv run alembic upgrade head

# Run complete P0-P5 offline test suite
uv run pytest -v

# Start the FastAPI server
uv run python -m api
```

---

<a id="phase-6--persistent-memory-engine-architecture--handover"></a>
## Phase 6 — Persistent Memory Engine Architecture & Handover

> Source: [`docs/P6_PERSISTENT_MEMORY.md`](docs/P6_PERSISTENT_MEMORY.md) · Tag: `p6-complete`

### 1. Architecture & Memory Model

P6 adds an independent [`memory/`](memory/__init__.py) persistence, extraction, retrieval, and curation layer integrated into the P4/P5 context pipeline:

- **Schema & Migration (`0003_persistent_memory`):** Adds `memories`, `memory_versions`, `memory_extraction_runs`, and SQLite FTS5 virtual table `memories_fts`, preserving all P0–P5 data cleanly and passing `PRAGMA foreign_key_check`.
- **Scopes & Isolation:** Supports `global` (explicit-only), `workspace`, `project` (default inside projects), and `conversation` (default standalone), enforced with database composite FKs and SQL scope predicates so unrelated projects/workspaces cannot leak memories.
- **Extraction (`DeterministicMemoryExtractor` default + optional `ModelAssistedMemoryExtractor`):** Extracts durable facts, preferences, confirmed decisions, goals, technical notes, and workflow state while rejecting assistant suggestions and isolating extraction failures from turn success.
- **Lifecycle:** Exact deduplication (`content_hash`), canonical-key updates & contradiction supersession (`superseded_by_id`), manual corrections (`PATCH`), and idempotent soft deletion (`DELETE`) with immediate `memories_fts` removal.
- **Retrieval & Bounded Budgeting:** SQLite FTS5 BM25 + portable lexical fallback behind `MemoryRetriever`; `ContextManager` bounds small local models at `min(256, remaining_before_memory // 2)` and preserves `DEFAULT_SYSTEM_PROMPT` > current input > P5 project context > advisory memories.

### 2. API Endpoints Added

- `GET /v1/memories` · `POST /v1/memories` · `GET /v1/memories/{memory_id}` · `PATCH /v1/memories/{memory_id}` · `DELETE /v1/memories/{memory_id}` · `GET /v1/memories/{memory_id}/provenance`

### 3. Test Results & Live Verification

- **Offline Suite:** `80 passed, 1 deselected` (`tests/test_memory_unit.py`: `10` passed + all `70` P0–P5 regression tests).
- **Live Local vLLM Verification (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`):** Stored project memory `mem-f98d18c9a580` (`standard unit price for Widget-Z is 320.`) in Conversation 1, isolated Project B's `999`, restarted FastAPI, and resolved Conversation 3 cleanly (`calculate_total(320, 5) = 1600`, `memory_tokens=52`, `1,031.08 ms`).

### 4. Startup & Testing Commands (P6)

```powershell
# Apply P6 database migrations (adds memories + SQLite memories_fts)
uv run alembic upgrade head

# Run complete P0-P6 offline test suite
uv run pytest -v

# Start the FastAPI server
uv run python -m api
```

---

<a id="phase-7--retrieval-infrastructure-architecture--handover"></a>
## Phase 7 — Retrieval Infrastructure Architecture & Handover

> Source: [`docs/P7_RETRIEVAL_INFRASTRUCTURE.md`](docs/P7_RETRIEVAL_INFRASTRUCTURE.md) · Tag: `p7-complete` *(pending approval)*

### 1. Architecture & Components

P7 adds an independent [`retrieval/`](retrieval/__init__.py) RAG pipeline separated from P6 persistent memory (`memory/`):

- **Schema & Migration (`0004_retrieval_infrastructure`):** Adds `knowledge_documents`, `document_chunks`, `chunk_embeddings` (packed float32 BLOBs), `retrieval_ingestion_runs`, and SQLite FTS5 `document_chunks_fts` with composite scope foreign keys preventing cross-workspace/cross-project leakage.
- **Parsing & Structure-Aware Chunking (`parsers.py`, `chunker.py`):** Stdlib parsers for Text, Markdown (fenced-code-safe headings), JSON/JSONL, CSV, HTML, and Code, plus optional `pypdf` PDF page extraction (`uv sync --extra pdf`) preserving exact `page_number`, `section_path`, `char_start`, `char_end`, and token counts.
- **Embeddings, Fusion & Deterministic Reranking (`embeddings.py`, `engine.py`, `reranker.py`):** Explicit distinction between offline `DeterministicHashEmbeddingProvider` (`is_neural=False`) and configurable `OpenAICompatibleEmbeddingProvider` (`/v1/embeddings`); SQL-first scope filtering feeds FTS5 BM25 + float32 cosine search combined with Reciprocal Rank Fusion (`rrf_k=60`) and `DeterministicSignalReranker`.
- **Context Safety & Citations (`context/manager.py`):** Retrieval defaults strictly to `use_retrieval=False` (opt-in per request), frames retrieved chunks explicitly as untrusted reference excerpts below system/project instructions, enforces model-aware token caps, and persists traceable `citations` in `ContextDiagnostics`, `AgentExecutionMetadata`, and `assistant_message.metadata_json`.

### 2. API Endpoints Added

- `POST /v1/documents` · `POST /v1/documents/upload` · `GET /v1/documents` · `GET /v1/documents/{document_id}` · `GET /v1/documents/{document_id}/chunks` · `POST /v1/documents/{document_id}/reindex` · `DELETE /v1/documents/{document_id}` · `POST /v1/retrieval/search`

### 3. Test Results & Live Verification

- **Offline Suite:** `86 passed, 1 deselected` (`tests/test_retrieval_unit.py`: `6` passed + all `80` P0–P6 regression tests; hybrid IR benchmark meets `Recall@3 >= 0.90` & `MRR >= 0.75`).
- **Live Local vLLM Verification (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`):** Ingested `Valkyrie-7X Spec` in Project A (`doc-ac2e7846a661`), isolated Project B distractor, verified `use_retrieval=False` default (`chunks_selected=0`), then queried with `use_retrieval=True` to produce cited answer `"The maintenance code for the Valkyrie-7X is VK-908, and its warranty period is 42 months. [S1]"` (`retrieval_tokens=143`, `estimated_input_tokens=3159`) with persisted `citations` verified after simulated restart.

### 4. Startup & Testing Commands (P7)

```powershell
# Apply P7 database migrations (adds knowledge_documents, chunks, embeddings & FTS5)
uv run alembic upgrade head

# Run complete P0-P7 offline test suite
uv run pytest -v

# Start the FastAPI server
uv run python -m api
```
