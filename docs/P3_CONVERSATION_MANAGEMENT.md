# P3 — Conversation Management Architecture & Handover

## 1. Architecture & Data Model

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

### Entity Relationship Diagram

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

### Multi-Turn Execution & Failure Semantics

1. `AgentAPIService.send_message()` runs inside `asyncio.to_thread()` bounded by `asyncio.wait_for(..., timeout=settings.request_timeout_seconds)`.
2. Inside the worker thread, `ConversationLockManager.acquire(conversation_id)` serializes concurrent turns for the same conversation without blocking other conversations.
3. `ConversationRepository.begin_user_turn()` verifies the conversation exists (`404` otherwise) and is `active` (`409` if archived), loads all prior `completed` messages in `sequence_number ASC` order, enforces `HARNESS_CONVERSATION_MAX_HISTORY_MESSAGES` (`422 context_limit_exceeded` if reached — **never silently discarding messages**), and persists the incoming user message initially with `status="failed"` so a mid-flight crash cannot pollute future context.
4. `ModelGateway.run_agent(..., history=history_payload)` passes the reconstructed `[user, assistant, ...]` history plus the current user prompt to `execute_task()`, which slices turn-local messages (`messages[input_message_count:]`) when extracting `response`, `tool_calls`, and `tool_results`.
5. **On success**: `complete_user_turn()` atomically promotes the user message to `status="completed"`, inserts the assistant message (`status="completed"`), and updates `updated_at` and `last_message_at`.
6. **On failure**: `fail_user_turn()` preserves the user message with `status="failed"` and redacted `execution_error` metadata, creates **no** fabricated assistant reply, preserves all earlier messages, and excludes the failed turn from future `completed` context.

---

## 2. Database Schema & Migrations

- **ORM & Driver**: SQLAlchemy 2.x (`db/models.py`, `db/session.py`, `db/repository.py`), enabling `PRAGMA foreign_keys=ON` and `WAL` mode on SQLite connections while keeping business logic decoupled behind `ConversationRepository` for PostgreSQL migration.
- **Migrations**: Alembic (`alembic.ini`, `migrations/env.py`, `migrations/versions/0001_initial_conversations.py`).
- **Constraints & Indexes**:
  - `messages.conversation_id` -> `conversations.id` (`ON DELETE CASCADE`)
  - `UniqueConstraint("conversation_id", "sequence_number")` guaranteeing deterministic chronological ordering even when timestamps match
  - Indexes on `conversations(status)`, `conversations(last_message_at, created_at)`, and `messages(conversation_id, status, sequence_number)`.

### Migration Commands

```powershell
# Apply migrations manually against HARNESS_DATABASE_URL (default sqlite:///data/harness_lab.db)
uv run alembic upgrade head

# Check current schema revision
uv run alembic current
```

When `HARNESS_DB_AUTO_MIGRATE=true` (default), FastAPI also runs `alembic upgrade head` automatically during application startup.

---

## 3. API Endpoints & Examples

| Endpoint | Purpose |
|---|---|
| `POST /v1/conversations` | Create a new conversation (`201 Created`). |
| `GET /v1/conversations` | Paginated conversation summaries ordered by recent activity (`limit`, `offset`, `status`). |
| `GET /v1/conversations/{conversation_id}` | Conversation metadata + `message_count` / `completed_message_count` (`404` if unknown). |
| `GET /v1/conversations/{conversation_id}/messages` | Paginated chronological message history (`sequence_number ASC`, `404` if unknown). |
| `POST /v1/conversations/{conversation_id}/messages` | Append user message, inject prior completed history, execute agent via Model Gateway, and persist response. |

---

## 4. Live Multi-Turn & Restart Verification (Local Qwen)

Executed against a real Uvicorn server (`127.0.0.1:8081`), SQLite (`sqlite:///data/harness_lab.db`), and local vLLM (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`):

### Turn 1 (`POST /v1/conversations/conv-7e1535597135/messages`)

- Input: `"Calculate the cost of 12 items at 250 each."` (`history_messages_used: 0`)
- Tool call: `calculate_total(unit_price=250, quantity=12)` → `{"total": 3000}` (`5728` tokens, `2910.63 ms`)
- Output: `"The total cost for 12 items at $250 each is $3000."`

### Turn 2 (`POST /v1/conversations/conv-7e1535597135/messages`)

- Input: `"What if the quantity becomes 20?"` (`history_messages_used: 2`)
- Tool call: `calculate_total(unit_price=250, quantity=20)` → `{"total": 5000}` (`5808` tokens, `583.01 ms`)
- Output: `"The total cost for 20 items at $250 each is $5000."`

### Restart Persistence Evidence

After terminating Uvicorn process #1 and starting fresh Uvicorn process #2 against `sqlite:///data/harness_lab.db`:

- `GET /v1/conversations/conv-7e1535597135` returned `200 OK` (`status="active"`, `message_count=4`, `completed_message_count=4`).
- `GET /v1/conversations/conv-7e1535597135/messages` returned `200 OK` with all 4 messages in strict chronological order:
  1. `seq=1`, `role="user"`, `status="completed"`: `"Calculate the cost of 12 items at 250 each."`
  2. `seq=2`, `role="assistant"`, `status="completed"`: `"The total cost for 12 items at $250 each is $3000."`
  3. `seq=3`, `role="user"`, `status="completed"`: `"What if the quantity becomes 20?"`
  4. `seq=4`, `role="assistant"`, `status="completed"`: `"The total cost for 20 items at $250 each is $5000."`

---

## 5. Automated Test Results (`uv run pytest -v`)

- **54 passed, 1 deselected (`live`) in 4.52s** (0 warnings):
  - `tests/test_conversations_unit.py` (`7` passed): Alembic migrations + SQLite FK enforcement, conversation CRUD + activity ordering + pagination + `404`s, multi-turn history reconstruction + tool calls + conversation isolation, archived (`409`) & context limit (`422`) enforcement, failed execution preservation + secret redaction + exclusion from future context, concurrent requests serialized cleanly via per-conversation lock, and persistence across API restarts.
  - `tests/test_api_unit.py` (`13` passed): P2 API regression suite.
  - `tests/test_gateway_unit.py` (`13` passed): P1 Model Gateway regression suite.
  - `tests/test_runtime_unit.py` (`21` passed): P0 Deep Agents runtime & tracing regression suite.

---

## 6. Known Limitations

- **Hard context-limit cutoff**: When completed history reaches `HARNESS_CONVERSATION_MAX_HISTORY_MESSAGES` (default `50`), new turns return `422 context_limit_exceeded` instead of truncating or summarizing messages (summarization/compression is deferred to later milestones).
- **Single-process locking**: `ConversationLockManager` uses in-process `threading.Lock` objects per `conversation_id`; multi-process horizontal scaling will require a shared database/distributed lock later.
- **No auth or streaming**: Multi-user authorization, RAG, long-term memory, and SSE/WebSocket streaming remain out of scope for P3.

---

## 7. Startup & Testing Commands

```powershell
# Run Alembic database migrations
uv run alembic upgrade head

# Run all P0, P1, P2, and P3 offline unit tests
uv run pytest -v

# Start the FastAPI server (defaults to 127.0.0.1:8080 and sqlite:///data/harness_lab.db)
uv run python -m api
```
