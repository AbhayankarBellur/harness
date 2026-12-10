# P4 — Initial Context Management Architecture & Handover

## 1. Context Architecture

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

### Key Modules

| Module | Responsibility |
|---|---|
| `context/estimator.py` | `TokenEstimator`, `TokenEstimate` (`tiktoken` `o200k_base` / `cl100k_base` with conservative `chars / 3.5` fallback). |
| `context/manager.py` | `ContextManager`, `ContextBudgetConfig`, `ContextAssembly`, `ContextMessage`, `ExcludedMessage`, `ContextBudgetError`. |
| `context/__init__.py` | Public exports for the context layer. |
| `src/harness_lab/context.py` | Convenience package bridge (`load_context()`). |

---

## 2. Token-Budget Calculation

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

---

## 3. History-Selection Algorithm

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

---

## 4. Configuration

Environment variables (defaults tuned for local `Qwen/Qwen2.5-1.5B-Instruct-AWQ`, `context_window=4096`):

- `HARNESS_CONTEXT_SAFETY_MARGIN=256`
- `HARNESS_CONTEXT_OUTPUT_RESERVE=512`
- `HARNESS_CONTEXT_MAX_INPUT_TOKENS=` (optional hard input cap)
- `HARNESS_CONTEXT_MAX_HISTORY_MESSAGES=` (optional soft selection cap)
- `HARNESS_CONTEXT_TOKEN_ESTIMATION_MODE=auto` (`auto`, `tiktoken`, or `heuristic`)

---

## 5. Live Execution Evidence (Local Qwen Context Selection)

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

---

## 6. Test Results (`uv run pytest -v`)

- **61 passed, 1 deselected (`live`) in 5.52s** across all P0–P4 suites:
  - `tests/test_context_unit.py` (`7` passed): token estimator (`tiktoken` `cl100k_base`/`o200k_base` & `heuristic` fallback), P4 config validation, output reservation & tool-schema overhead, model-specific context windows (`500` vs `32000`), coherent pair preservation & failed message exclusion, oversized current input (`ContextBudgetError`), and end-to-end API context selection + `422 context_budget_exceeded`.
  - `tests/test_conversations_unit.py` (`7` passed): P3 regression.
  - `tests/test_api_unit.py` (`13` passed): P2 regression.
  - `tests/test_gateway_unit.py` (`13` passed): P1 regression.
  - `tests/test_runtime_unit.py` (`21` passed): P0 regression.

---

## 7. Known Limitations

- **Approximate token counts for non-OpenAI models**: `tiktoken:cl100k_base` is used as a close conservative estimator for Qwen/Gemini models rather than bundling model-specific HuggingFace tokenizers (`tokens_approximate=True`).
- **Contiguous recency pruning only**: Older excluded turns are not summarized, compressed, or retrieved semantically (deferred to later milestones).
- **Fixed Deep Agents tool overhead estimate in API service**: When invoking Deep Agents through `AgentAPIService`, `DEFAULT_DEEP_AGENTS_BUILTIN_TOOL_OVERHEAD_TOKENS` (`2900`) is used as a constant overhead estimate rather than re-compiling the graph per request.

---

## 8. Startup & Testing Commands

```powershell
# Run database migrations
uv run alembic upgrade head

# Run all P0, P1, P2, P3, and P4 offline tests
uv run pytest -v

# Start the FastAPI server
uv run python -m api
```
