# P2 — API Foundation Architecture & Handover

## 1. Architecture & Request Lifecycle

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

### Synchronous Gateway Execution & Timeout Behavior

`ModelGateway.run_agent()` is **synchronous** (`execute_task()` -> LangGraph `agent.invoke(...)` -> blocking OpenAI/httpx client calls). To avoid blocking FastAPI's asyncio event loop:

- `AgentAPIService.run_agent()` executes `gateway.run_agent(...)` in a worker thread via `asyncio.to_thread(...)`, bounded by `asyncio.wait_for(..., timeout=settings.request_timeout_seconds)`.
- The same `settings.request_timeout_seconds` value is also forwarded to `gateway.run_agent(..., timeout=timeout_s)` -> `ChatOpenAI(..., timeout=timeout_s)` so underlying HTTP requests enforce provider-level socket timeouts.
- **When a request exceeds the API timeout**: `asyncio.wait_for` stops waiting and FastAPI immediately returns `504 Gateway Timeout` (`code="request_timeout"`) to the HTTP client. However, cancelling the awaited `asyncio.to_thread` future **does not forcibly terminate the Python worker thread** — the underlying synchronous work inside that worker thread can continue running in the background until its own provider-level socket timeout expires or the call returns.

### Error Propagation & Status Mapping

All exceptions raised inside the service layer or Model Gateway are intercepted by `api/errors.py` (`map_exception_to_http()`), sanitized with `redact_gateway_secrets()`, and returned as a consistent `ErrorResponse` envelope carrying `request_id` (and `X-Request-ID` header), with zero raw stack traces or credentials exposed:

| Condition / Exception | HTTP Status | Error Code |
|---|---|---|
| Request schema / `ValueError` validation failure | `422` | `validation_error` |
| `GenerationBudget` exhausted or provider `429` rate limit | `429` | `generation_budget_exhausted` / `provider_rate_limited` |
| `ClassificationError` or upstream `5xx` / connection / invalid request | `502` | `semantic_classification_failed` / `provider_unavailable` / `provider_rejected_request` |
| `RoutingError` (no eligible model) / `ServiceNotReadyError` / provider auth or `402` quota | `503` | `no_eligible_model` / `service_unavailable` / `provider_auth_error` / `provider_quota_exceeded` |
| `APIRequestTimeoutError` or provider timeout | `504` | `request_timeout` / `provider_timeout` |
| Unexpected internal exception | `500` | `internal_server_error` |

---

## 2. Project File Structure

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

---

## 3. Endpoint Documentation

OpenAPI documentation is enabled on the running server:
- **Swagger UI**: `GET /docs`
- **ReDoc**: `GET /redoc`
- **OpenAPI JSON**: `GET /openapi.json`

### A. `GET /health`

Basic application liveness check. Independent of gateway or provider availability.

Response (`200 OK`):

```json
{
  "status": "ok",
  "app_name": "Harness Lab API",
  "version": "0.2.0",
  "environment": "development"
}
```

### B. `GET /health/ready`

Checks API initialization, `ModelGateway` initialization, and registered provider availability via non-generative `/models` probes (`0` generation calls). Returns `200` (`ready` when all providers reachable, `degraded` when at least one provider is reachable) or `503` (`not_ready` when API, gateway, or all providers are down).

Response (`200 OK`):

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

### C. `POST /v1/agent/run`

Validates the request, delegates routing and execution to `ModelGateway.run_agent()`, enforces an API-level wall-clock timeout, and returns sanitized execution output and metadata.

#### Request Example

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

#### Response Example (`200 OK`)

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

#### Error Example (`503 Service Unavailable`)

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

---

## 4. Test Results

### Offline Automated Test Suite (`uv run pytest -v`)

- **46 passed, 1 deselected (`live`) in 2.16s**:
  - `tests/test_api_unit.py` (`12` passed): settings validation, FastAPI lifespan startup/shutdown, `/health`, `/health/ready` (`ready`, `degraded`, `503 not_ready`), OpenAPI `/openapi.json` & `/docs`, `POST /v1/agent/run` across `deterministic`, `semantic`, and `hybrid` strategies, provider/model preference, `422` payload validation, `502`/`503`/`504`/`500` error mapping, API-level timeout (`504`), `X-Request-ID` propagation, and secret/exception redaction.
  - `tests/test_gateway_unit.py` (`13` passed): P1 Model Gateway regression suite.
  - `tests/test_runtime_unit.py` (`21` passed): P0 Deep Agents runtime & tracing regression suite.

### Live End-to-End API Execution (Uvicorn + Local vLLM)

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

---

## 5. Commands to Start and Test the API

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

---

## 6. Known Limitations

- **Synchronous request/response only**: No streaming/SSE, WebSockets, or background job execution in P2.
- **Stateless requests**: No conversation persistence, database storage, user authentication, or rate-limiting middleware at the HTTP layer yet (all deferred to later milestones).
- **In-memory gateway registry**: `/health/ready` updates the in-memory `ModelRegistry` health state during probes; multi-worker Uvicorn setups would each maintain independent in-memory registry state.
