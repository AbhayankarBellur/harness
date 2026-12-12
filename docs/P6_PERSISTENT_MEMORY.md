# P6 — Persistent Memory Engine

This document covers the architecture, schema, extraction reliability rules, SQLite FTS5 + portable lexical retrieval, bounded context integration, HTTP API contract, test evidence, and live cross-conversation validation for **P6** in Harness Lab.

---

## 1. Architecture Overview

P6 introduces an independent **`memory/` subsystem** separated cleanly from P5 Project Context:

- **Project Context (`projects.instructions`, `projects.shared_context`)**: Human-authored project directives and shared reference notes.
- **Persistent Memory (`memory/` + `memories`)**: Structured, provenance-backed knowledge automatically extracted (or manually curated) across conversations, deduplicated, versioned, and retrieved selectively within bounded token budgets.

```mermaid
flowchart TD
    Routes["FastAPI Routes (api/routes.py)\n/v1/conversations/.../messages & /v1/memories/*"] --> Service["AgentAPIService"]
    Service --> Lock["ConversationLockManager + TurnStartSnapshot"]
    Service -->|"Step 1: resolve_decision()"| GW["ModelGateway (gateway/)"]
    Service -->|"Step 2a: retrieve_for_turn(scope, query)"| MemEngine["MemoryEngine (memory/)"]
    MemEngine --> Retriever["MemoryRetriever (SQL Scope + FTS5 BM25 / Portable Fallback)"]
    Retriever --> MemDB[("SQLite DB\nmemories + memory_versions + memories_fts")]
    Service -->|"Step 2b: assemble(project, memories, history)"| CtxMgr["ContextManager + TokenEstimator (context/)"]
    CtxMgr -->|"Step 3: run_agent(effective_system_prompt, history)"| GW
    GW --> Runtime["Deep Agents / LangGraph (runtime/deep-agents/)"]
    Service -->|"Step 4 (post-turn): extract_and_store_turn()"| MemEngine
    MemEngine --> Extractors["DeterministicMemoryExtractor (default)\n+ Optional ModelAssistedMemoryExtractor"]
    Extractors --> MemRepo["MemoryRepository (dedup / supersede / soft-delete / FTS sync)"]
    MemRepo --> MemDB
```

---

## 2. Database Schema & Migration (`0002 -> 0003`)

Migration [`migrations/versions/0003_persistent_memory.py`](../migrations/versions/0003_persistent_memory.py) adds:

1. **`memories` (`MemoryORM`)**:
   - `id` (`mem-<12hex>`), `category` (`durable_fact`, `user_preference`, `decision`, `goal_project`, `technical_knowledge`, `workflow_state`), `scope` (`global`, `workspace`, `project`, `conversation`).
   - Scope foreign keys: `workspace_id`, `project_id`, `conversation_id`, composite FK `["project_id", "workspace_id"] -> projects(id, workspace_id)`, and `ck_memories_scope_targets` check constraint.
   - `owner_user_id` (reserved nullable column for future authentication — unused in P6).
   - `canonical_key`, `content_hash`, `confidence`, `status` (`active` | `superseded` | `deleted`), `superseded_by_id`, `version`, `source_type` (`deterministic` | `model_extracted` | `manual`), `source_conversation_id`, `source_message_id`, `expires_at`, `deleted_at`.
2. **`memory_versions` (`MemoryVersionORM`)**:
   - Immutable revision snapshots (`extracted`, `updated`, `manual_correction`, `superseded`, `deleted`) uniquely indexed by `(memory_id, version)`.
3. **`memory_extraction_runs` (`MemoryExtractionRunORM`)**:
   - Turn idempotency ledger keyed uniquely by `(assistant_message_id, extractor_mode)`.
4. **`memories_fts` (SQLite FTS5 Virtual Table)**:
   - Synchronized atomically inside the repository transaction on create, update, supersession, and soft deletion.

---

## 3. Extraction, Scope & Lifecycle Policies

### Extraction Modes & Epistemic Rules
- **Default extraction mode:** `HARNESS_MEMORY_EXTRACTION_MODE=deterministic` (configurable: `deterministic`, `hybrid`, `model`, `off`).
- **Distinguishing signal sources:** `DeterministicMemoryExtractor` and `ModelAssistedMemoryExtractor` extract only durable user assertions, user preferences, and explicitly confirmed decisions. Unconfirmed assistant suggestions (`"I suggest..."`, `"You could try..."`, `signal_type="assistant_suggestion"`) are never automatically persisted as confirmed facts.
- **Failure isolation & idempotency:** Post-turn extraction executes only after `complete_user_turn()` commits. Extraction timeouts, malformed JSON, or `BudgetExceededError` record `status="failed"` in `memory_extraction_runs` without failing or invalidating the `200 OK` conversation turn.

### Scope Isolation & Automatic Promotion
- **Project-scoped conversation:** Default extracted scope is `project`.
- **Standalone conversation:** Default extracted scope is `conversation`.
- **Workspace scope:** Assigned only on explicit workspace-level phrasing or manual creation (`POST /v1/memories`).
- **Global scope:** Never assigned automatically; created/promoted explicitly only.
- SQL queries enforce strict boundary filtering (`Project A` cannot retrieve `Project B`; `Workspace A` cannot retrieve `Workspace B`; `conversation` memories stay pinned to one conversation).

### Lifecycle, Dedup, Contradictions & Deletion
- **Exact duplicate:** Same active `(scope, target_ids, content_hash)` refreshes timestamps without duplicate rows.
- **Contradictions & canonical updates:** Active memories matching `(scope, target_ids, canonical_key)` with new values default to superseding the old row (`status="superseded"`, `superseded_by_id -> new.id`, removing old from `memories_fts`, recording `superseded` version) or updating in place when explicitly requested.
- **Soft deletion:** `DELETE /v1/memories/{memory_id}` sets `status="deleted"`, `deleted_at`, appends a `deleted` version snapshot, immediately removes the entry from `memories_fts`, and returns `200 OK` idempotently on repeats.

---

## 4. Retrieval & Context Budgeting

- `MemoryRetriever` combines strict SQL eligibility (`status='active'`, non-expired, scope-compatible) with **SQLite FTS5 BM25** (`sqlite_fts5_bm25`) and a **tested portable Python lexical BM25 fallback** (`portable_lexical_bm25`). Zero vector databases or embeddings are introduced.
- **Precedence policy:** `DEFAULT_SYSTEM_PROMPT` > Current turn input & recent conversation history > P5 Project Context (`instructions` & `shared_context`) > P6 Retrieved Persistent Memory (`## Relevant Persistent Memory`, advisory).
- **Model-aware memory budget (`ContextManager.assemble`):**
  - Default `HARNESS_MEMORY_MAX_TOKENS=256`, capped for small local models (`context_window <= 8192`) at `256` tokens and bounded further by `remaining_before_memory // 2`.
  - Memories never starve current input, P5 project context, Deep Agents tool overhead (`2,900` tokens), or `reserved_output_tokens`.
  - Exact `effective_system_prompt` used for `TokenEstimator` is passed verbatim into `ModelGateway.run_agent(..., system_prompt=...)`.

---

## 5. HTTP Memory Management API ([`api/routes.py`](../api/routes.py))

- `GET /v1/memories` — Filter by `scope`, `workspace_id`, `project_id`, `conversation_id`, `category`, `status`, `include_expired`, `query` (FTS search), `limit`, `offset`.
- `POST /v1/memories` — Create/manually curate a scoped memory (`source_type="manual"`).
- `GET /v1/memories/{memory_id}` — Retrieve single memory metadata and status (`404 memory_not_found`).
- `PATCH /v1/memories/{memory_id}` — Manual correction incrementing `version` and updating `memories_fts` immediately (`409` on deleted/superseded).
- `DELETE /v1/memories/{memory_id}` — Idempotent soft delete (`status="deleted"`, immediate FTS removal).
- `GET /v1/memories/{memory_id}/provenance` — Complete ordered `MemoryVersionORM` audit history, `source_conversation_id`, `source_message_id`, and `superseded_memories`.

---

## 6. Verification Evidence

### Offline Suite (`pytest -v`)
- **`80 passed, 1 deselected`** (`tests/test_live_vllm.py` deselected by default).
- Includes `10` new tests in [`tests/test_memory_unit.py`](../tests/test_memory_unit.py) plus all `70` P0–P5 regression tests:
  - Migration `0002 -> 0003` data preservation + `memories_fts` + `PRAGMA foreign_key_check == []`.
  - Assistant suggestions rejected by extractors; user-confirmed decisions stored.
  - Model-assisted extraction schema validation, `BudgetExceededError`/timeout isolation leaving conversation turns `200 OK`.
  - Dedup, canonical-key updates, contradiction supersession, expiration, manual correction, soft deletion + immediate FTS5 removal, portable BM25 fallback, and turn idempotency.
  - Token budgeting bounds (`256` & half-remaining headroom cap) preventing output/input starvation.
  - Cross-conversation **6-thread acceptance scenario** spanning 5 source conversations + API restart + isolated Project B / Workspace 2 retrieval.
  - Standalone P4/P5 backward compatibility & explicit-only global memory verification.

### Live Local vLLM Validation (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`)
- Configured `memory_extraction_mode="deterministic"`, `memory_max_tokens=256`, `max_model_len=4096`, Hermes tool parser.
- **Conversation 1** (Project A): User stated *"Remember that standard unit price for Widget-Z is 320."* → stored `mem-f98d18c9a580` (`scope="project"`, `memories_created=1`).
- **Conversation 2** (Project B): Stored competing Project B price `999`.
- **API Restart + Fresh Conversation 3** (Project A, `conv-c82a15a2fd7c`, `0` prior turns): User asked *"Calculate the total cost of 5 units of Widget-Z using calculate_total."* without repeating `320`.
- Gateway retrieved `mem-f98d18c9a580` (`memory_tokens=52`, `memories_selected=1`), injected it cleanly into system context (`estimated_input_tokens=3030`), invoked `calculate_total(unit_price=320, quantity=5)` → `{"total": 1600}`, and returned `"The total cost for 5 units of Widget-Z is 1600."` in `1,031.08 ms` (with Project B's `999` completely excluded).

---

## 7. Known Limitations

- Deterministic rules intentionally favor high precision over broad recall; enable `HARNESS_MEMORY_EXTRACTION_MODE=hybrid` or `model` once local/hosted extraction latency is benchmarked for your workload.
- No embedding/vector search or semantic clustering yet (SQLite FTS5 + lexical BM25 covers P6 cleanly).
- Multi-user identity isolation relies on future auth populating the reserved `owner_user_id` column.
