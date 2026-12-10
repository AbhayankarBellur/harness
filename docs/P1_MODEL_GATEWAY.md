# P1 — Model Gateway Architecture & Handover

## 1. Architecture & Component Overview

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

### Key Modules

| Module | Responsibility |
|---|---|
| `gateway/registry.py` | In-memory `ModelRegistry`, `ModelSpec`, `ModelPricing`, `HealthStatus`, `ToolCallingStatus`, and `build_default_registry()`. |
| `gateway/providers.py` | `BaseModelProvider` interface, `ProviderRegistry`, `LocalVLLMProvider`, `OpenRouterProvider`, and non-generative `/models` health probing (`ProviderHealthReport`). |
| `gateway/routing.py` | `TaskRequirements`, `RoutingDecision`, `DeterministicRouter`, `SemanticClassifier` (`SemanticClassification` Pydantic schema), `SemanticRouter`, and `HybridRouter`. |
| `gateway/observability.py` | Thread-safe `GenerationBudget` call cap, `GatewayCallbackHandler`, and structured `GatewayExecutionRecord`. |
| `gateway/errors.py` | `ErrorCategory`, `GatewayError` hierarchy (`ProviderExecutionError`, `RoutingError`, `ClassificationError`, `BudgetExceededError`), `classify_provider_exception()`, and `redact_gateway_secrets()`. |
| `gateway/gateway.py` | `ModelGateway` orchestration (`probe_providers`, `route`, `invoke_direct`, `run_agent`) delegating execution directly to P0 `runtime.deep_agents.execute_task()`. |
| `src/harness_lab/gateway.py` | Package convenience loader `load_gateway()`. |

---

## 2. Provider Interface & Adapters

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

---

## 3. Model Registry Structure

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

---

## 4. Routing Strategies

### A. Deterministic Routing (`DeterministicRouter`)

Filters all registry models via `evaluate_eligibility()` against hard `TaskRequirements`:
- Availability & `health_status != UNHEALTHY`
- `allowed_providers`
- `requires_tools` and optional `require_verified_tools`
- `required_capabilities`
- `context_window >= max(min_context_window, estimated_input_tokens)`
- `max_latency_ms` and `max_cost_per_1m_usd`

Scores eligible models reproducibly (health, `preferred_provider`, `prefer_local`, `task_category` match, `VERIFIED` tool bonus, cost, latency) and records both `rationale` and `rejected_models`. Raises `RoutingError` if zero models are eligible.

### B. Semantic Routing (`SemanticClassifier` + `SemanticRouter`)

`SemanticClassifier` invokes a configurable classifier `BaseChatModel` (defaulting to local `Qwen/Qwen2.5-1.5B-Instruct-AWQ` so external credits are not spent on classification) and validates output against the Pydantic `SemanticClassification` schema (`task_category`, `complexity`, `reasoning_required`, `tools_required`, `estimated_context_tokens`, `preferred_capability`, `confidence`, `rationale`). Malformed JSON, schema mismatches, or provider errors raise `ClassificationError`. `SemanticRouter` produces an advisory recommendation only.

### C. Hybrid Routing (`HybridRouter`)

1. Runs `SemanticClassifier.classify(task)` (optional explicit deterministic fallback only when `allow_deterministic_fallback=True`).
2. Merges semantic signals with caller `TaskRequirements` **without letting semantic outputs weaken hard constraints** (`requires_tools = hard.requires_tools or classification.tools_required`, `estimated_input_tokens = max(hard.estimated_input_tokens, classification.estimated_context_tokens)`).
3. Filters unavailable, unhealthy, incompatible, and over-budget models through `DeterministicRouter`.
4. Ranks eligible models using deterministic scores + semantic alignment bonuses.
5. Raises `RoutingError` if no model is eligible; never silently selects an incompatible model.

---

## 5. Configuration Example

See `.env.example`:

```dotenv
HARNESS_MODEL_BASE_URL=http://localhost:8000/v1
HARNESS_MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct-AWQ
HARNESS_MODEL_API_KEY=EMPTY

OPENROUTER_API_KEY=your-openrouter-api-key-here
```

Custom registries can also be loaded via `ModelRegistry.from_dicts([...])`.

---

## 6. Automated Test Results (Offline + P0 Regression)

Command:

```powershell
uv run pytest -v
```

Result: **34 passed, 1 deselected (`live`) in 1.28s**:
- `tests/test_gateway_unit.py` (13 passed): registry validation, provider config/auth isolation, deterministic filtering/reproducibility, semantic classifier JSON/schema validation & failure handling, hybrid hard-constraint precedence & explicit fallback, multi-provider Deep Agents execution switching, timeout/health tracking without silent fallback, error categorization (`401`, `402`, `429`, `500`, connection, timeout), secret redaction, and `GenerationBudget` enforcement.
- `tests/test_runtime_unit.py` (21 passed): all P0 runtime, tool, and execution-trace tests remain green with `runtime/deep-agents/` unmodified.

---

## 7. Live Model Validation Results & Call Budget

Standardized benchmark prompt:
`"Calculate the total cost of 12 items priced at 250 each. Use the registered calculate_total tool and report the exact result."` (expected tool call: `calculate_total(unit_price=250, quantity=12)` -> `{"total": 3000}`).

### Provider Connectivity Probes (0 generation calls)
- `local_vllm` (`GET http://localhost:8000/v1/models`): `reachable=True`, `2043.45 ms`, `models_count=1` (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`).
- `openrouter` (`GET https://openrouter.ai/api/v1/models`): `reachable=True`, `1158.05 ms`, `models_count=438`.

### Live Generation Calls Summary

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

---

## 8. Known Limitations & Unsupported Capabilities

- **OpenRouter `:free` models rate-limited (`429`)**: Both `google/gemma-4-26b-a4b-it:free` and `google/gemma-4-31b-it:free` returned HTTP 429 during live validation, so their tool-calling status remains `unverified` in the registry.
- **Explicit `max_tokens` required for low-credit OpenRouter accounts**: Without `max_tokens`, OpenRouter rejects requests defaulting to full completion limits (65k tokens) with HTTP `402`; `ModelSpec.max_tokens=1024` resolves this.
- **No P2/production infrastructure**: Registry and health tracking are in-memory (`ModelRegistry`); no database persistence, distributed health polling, automatic load balancing, or automatic cross-provider retries are included in P1.

---

## 9. Commands to Run the Gateway & Routing Strategies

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
