# P0 First Working AI Agent (Local vLLM)

## Overview

This document describes the P0 agent runtime implementation in `harness-lab` using **Deep Agents** (`deepagents`), **LangGraph** (`langgraph`), and a local **vLLM** OpenAI-compatible Chat Completions server via `langchain-openai` (`ChatOpenAI`).

---

## Architecture and Execution Flow

### Directory Layout

- `runtime/deep-agents/config.py`: Isolated model provider configuration (`ModelConfig`, `load_model_config`, `create_chat_model`, `ConfigurationError`, `redact_secrets`). All provider-specific logic lives here so another provider (e.g., OpenRouter or a P1 gateway) can be swapped in without modifying agent orchestration.
- `runtime/deep-agents/tools.py`: Deterministic tool definitions (`calculate_total`, `get_default_tools`).
- `runtime/deep-agents/adapter.py`: Deep Agents runtime adapter (`create_runtime_agent`, `execute_task`, `AgentExecutionResult`). Accepts any `BaseChatModel` instance, registers tools through `deepagents.create_deep_agent`, and returns both the final assistant response and structured execution metadata.
- `runtime/deep-agents/__init__.py` & `runtime/__init__.py`: Package exports and import bridge for the hyphenated `runtime/deep-agents/` directory (`from runtime.deep_agents import ...`).
- `src/harness_lab/runtime.py`: Convenience loader `load_deep_agents_runtime()` for installed package consumers.
- `examples/first_agent_demo.py`: Runnable demonstration prompting the agent to calculate `12 × 250` via `calculate_total`.
- `tests/test_runtime_unit.py`: Deterministic unit tests (no network or live inference).
- `tests/test_live_vllm.py`: Opt-in live integration test (`pytest -m live`) targeting the local vLLM endpoint.

### Execution Flow

1. `load_model_config()` reads `HARNESS_MODEL_BASE_URL`, `HARNESS_MODEL_NAME`, and `HARNESS_MODEL_API_KEY` from the environment (optionally loading `.env`), falling back to local development defaults only when those variables are absent.
2. `create_chat_model()` constructs a `langchain_openai.ChatOpenAI` instance configured for the OpenAI-compatible Chat Completions API (`use_responses_api=False`, `temperature=0.0`).
3. `create_runtime_agent(model=model, tools=...)` calls `deepagents.create_deep_agent(model=..., tools=[calculate_total], system_prompt=...)`, compiling a LangGraph `CompiledStateGraph` with Deep Agents' built-in tools plus `calculate_total`.
4. `execute_task(prompt, model=model)` invokes the compiled LangGraph graph with `{"messages": [{"role": "user", "content": prompt}]}`, records latency, extracts tool calls/results and token usage into `metadata`, and redacts any non-placeholder credentials from errors.

---

## Dependencies and Versions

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

---

## Environment Configuration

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

---

## How to Run the Demonstration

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

---

## Validation & Test Results

### 1. Local vLLM Endpoint & Direct Inference

- **`GET http://localhost:8000/v1/models`**: Reachable from Windows; returned model ID `Qwen/Qwen2.5-1.5B-Instruct-AWQ` with `max_model_len: 4096`.
- **Direct `ChatOpenAI` inference**: `ChatOpenAI(...).invoke("Say hello in 3 words.")` succeeded and returned `"Hello there!"` (`input_tokens=36, output_tokens=4, total_tokens=40`).

### 2. Live Agent Demonstration (`uv run python examples/first_agent_demo.py`)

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

### 3. Deterministic Unit Tests (`uv run pytest -v`)

- **19 passed, 1 deselected (`live`)** (`tests/test_runtime_unit.py`):
  - Default and overridden environment configuration loading
  - Clear `ConfigurationError` on empty environment variables with secret redaction
  - `ChatOpenAI` instantiation (`base_url`, `model`, `api_key="EMPTY"`, `temperature=0.0`, `use_responses_api=False`)
  - `calculate_total` exact integer (`250 × 12 -> {"total": 3000}`), decimal (`19.99 × 3 -> {"total": 59.97}`), zero, and invalid input rejection
  - `calculate_total` registration inside `create_deep_agent`'s `ToolNode`
  - Full `execute_task` LangGraph tool-call loop using deterministic `ScriptedToolChatModel`

### 4. Live vLLM Integration Test (`uv run pytest -m live -v`)

- **1 passed, 19 deselected** (`tests/test_live_vllm.py::test_live_vllm_agent_invokes_calculate_total`).

---

## Known Limitations

- **vLLM server requirements**: Deep Agents binds 9 tools by default (`ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`, `task`, `calculate_total`), consuming ~2,852 input tokens per model turn. The local vLLM server must be started with tool-call parsing enabled (e.g., `--enable-auto-tool-choice --tool-call-parser hermes`) and `--max-model-len >= 4096` (initial run at `2048` without tool-call flags failed with HTTP 400).
- **No P1 gateway yet**: Only direct single-provider configuration (`ChatOpenAI` in `runtime/deep-agents/config.py`) is implemented in P0.
- **Hyphenated runtime directory**: Because `runtime/deep-agents/` contains a hyphen, Python imports it via the `runtime/__init__.py` bridge as `runtime.deep_agents`.
