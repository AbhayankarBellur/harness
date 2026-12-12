# P5 — Projects & Workspace Management

This document records the architecture, database schema, migration mechanics, API contracts, context integration, test evidence, and live validation for **P5** in Harness Lab.

---

## 1. Overview & Hierarchy

P5 extends P3/P4's persistence and budgeting layers with an explicit multi-level hierarchy:

```text
Workspace (data-scoping boundary)
  └── Project (persistent instructions + shared context + lifecycle)
        └── Conversation (independent message thread; optional project link)
              └── Messages (chronological completed/failed turns)
```

> **Isolation boundary note:** Workspaces in P5 provide application- and database-level data scoping (`workspace_id` foreign keys and repository filters). They are **not** authenticated multi-user security boundaries; identity, authentication, and authorization belong to later milestones.

---

## 2. Database Schema & Non-Destructive Migration

### ORM Models ([`db/models.py`](../db/models.py))

1. **`WorkspaceORM` (`workspaces`)**
   - `id` (`ws-default` for seeded default workspace, else `ws-<12hex>`), `slug` (`UNIQUE`, indexed), `name`, `description`, `status` (`active` | `archived`), `is_default`, `metadata_json`, `created_at`, `updated_at`.
2. **`ProjectORM` (`projects`)**
   - `id` (`proj-<12hex>`), `workspace_id` (`FK -> workspaces.id ON DELETE RESTRICT`), `name`, `description`, `instructions`, `shared_context`, `status` (`active` | `archived`), `metadata_json`, `created_at`, `updated_at`, `archived_at`.
   - Enforces `UniqueConstraint("workspace_id", "name", name="uq_projects_workspace_name")` across **both active and archived** projects in the same workspace, plus `UniqueConstraint("workspace_id", "id", name="uq_projects_workspace_id")`.
3. **`ConversationORM` (`conversations` extensions)**
   - Adds `workspace_id` (`NOT NULL`, `FK -> workspaces.id ON DELETE RESTRICT`, default `ws-default`) and `project_id` (nullable).
   - Adds composite `ForeignKeyConstraint(["project_id", "workspace_id"], ["projects.id", "projects.workspace_id"], name="fk_conversations_project_same_workspace", ondelete="RESTRICT")`, preventing cross-workspace conversation-to-project links at both the application and SQLite/PostgreSQL database layers.

```mermaid
erDiagram
    WORKSPACES ||--o{ PROJECTS : owns
    WORKSPACES ||--o{ CONVERSATIONS : scopes
    PROJECTS ||--o{ CONVERSATIONS : "groups (optional)"
    CONVERSATIONS ||--o{ MESSAGES : contains
```

### Alembic Migration Strategy ([`migrations/env.py`](../migrations/env.py) & [`0002_workspaces_and_projects.py`](../migrations/versions/0002_workspaces_and_projects.py))

- SQLite ignores `PRAGMA foreign_keys` changes inside an active transaction. Because `migrations/env.py` opens `with context.begin_transaction():` around `run_migrations()`, running `PRAGMA foreign_keys=OFF` inside a migration script would be a no-op if foreign keys were enabled beforehand.
- In `migrations/env.py`, SQLite connections execute `PRAGMA foreign_keys=OFF` (and commit any implicit pysqlite transaction) **before** `with context.begin_transaction():`, run `batch_alter_table("conversations")` safely without triggering cascade deletion of `messages`, commit, execute `PRAGMA foreign_key_check` (raising immediately on any violation), and restore `PRAGMA foreign_keys=ON` inside a `try ... finally` block after any rollback.
- Revision `0002_workspaces_and_projects` creates `workspaces` & `projects`, seeds `ws-default`, backfills existing P3/P4 `conversations` to `workspace_id = 'ws-default'` and `project_id = NULL`, and preserves 100% of existing conversations and messages.

---

## 3. Repository, Service & API Contract

### New Endpoints ([`api/routes.py`](../api/routes.py), [`api/schemas.py`](../api/schemas.py))

| Method | Path | Purpose | Error Codes |
|---|---|---|---|
| `GET` | `/v1/workspaces` | List paginated workspaces (default first) | `422`, `503` |
| `POST` | `/v1/workspaces` | Create a workspace | `409` (`workspace_slug_conflict`), `422` |
| `GET` | `/v1/workspaces/{workspace_id}` | Retrieve workspace (`default` resolves default workspace) | `404` (`workspace_not_found`) |
| `POST` | `/v1/projects` | Create a project in a workspace (`ws-default` default) | `404`, `409` (`project_name_conflict`, `workspace_archived`) |
| `GET` | `/v1/projects` | List projects filtered by `workspace_id` / `status` | `422` |
| `GET` | `/v1/projects/{project_id}` | Retrieve project details and conversation counts | `404` (`project_not_found`) |
| `PATCH` | `/v1/projects/{project_id}` | Partially update name, description, instructions, context (`null` clears optional fields) | `404`, `409` (`project_archived`, `project_name_conflict`), `422` |
| `POST` | `/v1/projects/{project_id}/archive` | Archive a project idempotently (`archived_at` recorded; conversations preserved) | `404` |
| `GET` | `/v1/projects/{project_id}/conversations` | List conversations belonging to a project (works on archived projects) | `404` |
| `PUT` | `/v1/conversations/{conversation_id}/project` | Associate conversation with active project in same workspace | `404`, `409` (`conversation_archived`, `project_archived`, `cross_workspace_mismatch`) |
| `DELETE` | `/v1/conversations/{conversation_id}/project` | Disassociate conversation from project while keeping workspace & history | `404`, `409` (`conversation_archived`) |

- Existing `POST /v1/conversations` accepts optional `workspace_id` and `project_id`; when omitted it creates a standalone conversation in `ws-default`.
- Existing `GET /v1/conversations` supports optional `workspace_id` and `project_id` query filters.
- `POST /v1/conversations/{conversation_id}/messages` returns **`409 project_archived`** if the conversation belongs to an archived project; disassociating via `DELETE .../project` lets the user resume the conversation independently.

---

## 4. Context & Prompt Composition Integration

- **Preserving `DEFAULT_SYSTEM_PROMPT`**: `compose_system_prompt()` in [`context/manager.py`](../context/manager.py) keeps `DEFAULT_SYSTEM_PROMPT` verbatim at the top and appends delimited `## Project Context (<name>)`, `### Project Instructions`, and `### Shared Context` sections only when present. Standalone conversations (`project_id=None`) pass `system_prompt=None` cleanly and preserve P4 behavior byte-for-byte.
- **Exact prompt-to-budget parity**: `ContextManager.assemble()` token-counts the **exact composed system prompt string** (`effective_system_prompt`) sent to `ModelGateway.run_agent(..., system_prompt=...)` → `execute_task()` → `create_deep_agent()`.
- **Turn snapshot atomicity**: `ConversationRepository.begin_user_turn_snapshot()` inside `ConversationLockManager.acquire(conversation_id)` captures `ProjectDTO` inside the same database transaction as loading history and writing the incoming turn, guaranteeing instructions used for budgeting match instructions used for execution.
- **Oversized project context**: When composed prompt + tool overhead + current message exceeds `effective_input_budget`, `ContextBudgetError` raises and maps to **HTTP `422 context_budget_exceeded`**, marking the incoming turn `failed` without silently dropping instructions or bypassing context limits.
- **Privacy-safe diagnostics**: `ContextDiagnostics` (`metadata.context`) reports `workspace_id`, `project_id`, `project_context_included`, and `project_context_tokens` without logging raw project instructions or shared context bodies.

---

## 5. Automated & Live Verification

### Offline Test Suite

Executed after all code changes: `uv run pytest -v` (or `.\.venv\Scripts\pytest.exe -v`)
- Result: **`70 passed, 1 deselected`** (`tests/test_live_vllm.py` deselected by default).
- Includes `9` tests in [`tests/test_projects_workspaces_unit.py`](../tests/test_projects_workspaces_unit.py) covering `0001 -> 0002` data-preserving migration + `PRAGMA foreign_key_check` + failure `finally` PRAGMA restoration, SQLite composite FK enforcement, workspace/project CRUD & uniqueness, strict read-only archive + disassociation, cross-project history isolation with shared project context, concurrent in-flight turn snapshot isolation vs. `PATCH`, exact prompt budgeting & oversized `422` rejection, pagination & workspace cross-filters, and persistence across API restarts, plus all `61` P0–P4 regression tests.

### Live Local vLLM Validation (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`)

Validated end-to-end against local WSL2 vLLM (`max_model_len=4096`, Hermes tool parser) on a temporary SQLite DB with zero mention of price `250` in any user message:
- **Project (`proj-7319f26d8107`)**: `Shared Context: "Widget-X unit price is 250."` (`project_context_tokens=55`, composed system prompt `110` tokens).
- **Conversation A Turn 1** (`"Calculate the total cost of 12 units of Widget-X."`): invoked `calculate_total(unit_price=250, quantity=12)` → `"The total cost for 12 units of Widget-X is 3000."` (`5,909.17 ms`, `3,030` estimated input tokens, `91.05%` utilization).
- **Conversation B Turn 1** (`"Calculate the total cost of 4 units of Widget-X."`, separate thread in same project): read shared context `250`, invoked `calculate_total(unit_price=250, quantity=4)` without seeing Conversation A's turns (`history_messages_available=0`) → `"The total cost for 4 units of Widget-X is 1000."` (`831.29 ms`).
- **App Restart + Conversation A Turn 2** (`"What if the quantity of Widget-X becomes 20?"`): reloaded project (`conversation_count=2`) + 2 prior turns (`history_messages_used=2`, `3,066` estimated input tokens) → `"The total cost for 20 units of Widget-X is 5000."` (`408.25 ms`).

---

## 6. Known Limitations & Out of Scope for P5

- Workspaces enforce data-scoping boundaries only; multi-user authentication, sessions, and authorization arrive in later milestones.
- `ConversationLockManager` provides in-process locking per conversation; multi-process worker deployments will require external coordination.
- No RAG, vector search, embeddings, file/document attachments, or automatic project memory extraction are implemented yet (scheduled for P6–P9).
- Small 1.5B local models (`Qwen2.5-1.5B-Instruct-AWQ`) reliably pick up factual values and tool calls from shared context, though strict formatting tags in secondary instructions may occasionally be omitted under small parameter counts.
