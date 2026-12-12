# P7 — Retrieval Infrastructure

This document covers the architecture, database schema, stdlib & optional `pypdf` parsers, structure-aware chunking, offline hash vs. OpenAI-compatible embeddings, hybrid RRF fusion, deterministic reranking, model-aware context budgeting, structured citations, and live validation for **P7** in Harness Lab.

---

## 1. Architecture Overview

P7 adds an independent **`retrieval/` subsystem** cleanly separated from P6 Persistent Memory (`memory/`):

- **P6 Persistent Memory (`memories`):** Conversationally extracted facts, user preferences, and decisions.
- **P7 Retrieval Infrastructure (`knowledge_documents` + `document_chunks` + `chunk_embeddings` + `document_chunks_fts`):** Explicitly ingested external reference documents, parsed with structural provenance, indexed lexically and densely, ranked transparently, and injected strictly as **untrusted reference material** only when opted in (`use_retrieval=True`).

```mermaid
flowchart TB
    API["FastAPI Routes (api/routes.py)\n/v1/documents/*, /v1/retrieval/search,\n/v1/conversations/{id}/messages, /v1/agent/run"] --> Svc["AgentAPIService"]
    Svc -->|"Ingest / Upload / Reindex / Delete"| Engine["RetrievalEngine (retrieval/)"]
    Engine --> Parsers["ParserRegistry\n(Stdlib MD/Text/JSON/CSV/HTML/Code + optional pypdf)"]
    Parsers --> Chunker["StructureAwareChunker\n(Headings, Page Numbers, Exact Char Offsets)"]
    Chunker --> Emb["BaseEmbeddingProvider\n(DeterministicHash [non-neural] | OpenAI-Compatible)"]
    Emb --> Repo["RetrievalRepository\n(SQLAlchemy + SQLite FTS5 + Packed Float32 BLOBs)"]
    Repo --> DB[("SQLite DB\nknowledge_documents, document_chunks,\nchunk_embeddings, retrieval_ingestion_runs,\ndocument_chunks_fts")]

    Svc -->|"Query (opt-in use_retrieval=True)"| Engine
    Engine -->|"Lexical FTS5/BM25 + Cosine Vector -> RRF -> DeterministicSignalReranker"| Ctx["ContextManager (context/manager.py)"]
    Ctx -->|"Priority Budget + Untrusted Reference Framing + [S1] Citations"| GW["ModelGateway -> Deep Agents / LangGraph"]
```

---

## 2. Database Schema & Migration (`0003 -> 0004`)

Migration [`migrations/versions/0004_retrieval_infrastructure.py`](../migrations/versions/0004_retrieval_infrastructure.py) preserves all P0–P6 tables cleanly and adds:

1. **`knowledge_documents` (`KnowledgeDocumentORM`)**:
   - Scopes: `global` (explicit-only), `workspace`, `project`, `conversation`.
   - Enforces DB-level composite FK `fk_docs_project_same_workspace` and `ck_knowledge_documents_scope_targets`, plus NULL-safe `scope_key_hash` for `(external_source_key, content_hash)` idempotency and versioned updates (`active_version`, `status`: `active` | `indexing` | `failed` | `deleted`, `tags_json`, `metadata_json`).
2. **`document_chunks` (`DocumentChunkORM`)**:
   - Stores `chunk_index`, `document_version`, `content`, `content_hash`, `token_count`, `char_start`, `char_end`, `page_number`, `section_path`, `source_type`, `tags_json`, `metadata_json`, and `is_active`, guarded by composite scope FKs (`fk_chunks_project_same_workspace`) and `ck_document_chunks_scope_targets`.
3. **`chunk_embeddings` (`ChunkEmbeddingORM`)**:
   - Stores packed little-endian `float32` vector BLOBs (`array('f')`) plus precomputed `vector_norm` keyed uniquely by `(chunk_id, embedding_model_key)`, enabling zero-C-extension cosine search in SQLite and clean swap-out for `sqlite-vec` or `pgvector` later.
4. **`retrieval_ingestion_runs` (`RetrievalIngestionRunORM`)**:
   - Append-only audit ledger tracking `created`, `updated_reindexed`, `skipped_unchanged`, `reindexed_vectors`, duration, chunk counts, and embedding counts.
5. **`document_chunks_fts` (SQLite FTS5 Virtual Table)**:
   - `fts5(chunk_id UNINDEXED, document_id UNINDEXED, title, section_path, content, tokenize='porter unicode61')`, atomically updated on ingest/reindex and purged inside the same transaction on version replacement or soft deletion.

---

## 3. Parsers, Embeddings, Hybrid Ranking & Context Safety

- **Parsers ([`retrieval/parsers.py`](../retrieval/parsers.py))**: Mandatory standard-library parsers for Text (`\f` page-aware), Markdown (heading hierarchy ignoring `#` inside fenced code blocks), JSON/JSONL, CSV, HTML (`html.parser` stripping scripts/styles), and Code; **`pypdf`** added as an optional `[pdf]` extra in [`pyproject.toml`](../pyproject.toml) preserving 1-indexed `page_number`; DOCX kept optional via pluggable parser hook (`415 unsupported_media_type` when absent).
- **Embeddings ([`retrieval/embeddings.py`](../retrieval/embeddings.py))**:
  - **Offline default:** `DeterministicHashEmbeddingProvider` (`local-hash/sha256-ngram-256d`) sets `is_neural = False` and emits explicit warnings so deterministic feature-hashing similarity is never misrepresented as neural semantic similarity.
  - **Configured neural backend:** `OpenAICompatibleEmbeddingProvider` calls `/v1/embeddings` when `HARNESS_EMBEDDING_BASE_URL` and `HARNESS_EMBEDDING_MODEL` are configured, keeping chat inference (`Qwen/Qwen2.5-1.5B-Instruct-AWQ` on RTX 3050 6 GB) independent of embedding deployment.
- **Hybrid Fusion & Reranking ([`retrieval/engine.py`](../retrieval/engine.py), [`retrieval/reranker.py`](../retrieval/reranker.py))**:
  - Runs SQL-first scope & metadata eligibility checks (`list_eligible_chunks_for_scope`) before both FTS5 BM25 (+ stopword-safe query sanitization and smoothed-IDF portable fallback blend) and float32 vector cosine scoring.
  - Combines lexical & vector rankings via **Reciprocal Rank Fusion** (`rrf_k=60`) and refines ordering with **`DeterministicSignalReranker`** (zero GPU overhead; boosts exact phrase match, title/`section_path` overlap, keyword coverage, scope specificity, and enforces per-document diversity).
- **Explicit Opt-In & Untrusted Prompt Framing ([`context/manager.py`](../context/manager.py))**:
  - `use_retrieval` defaults strictly to **`False`** on both `POST /v1/conversations/{id}/messages` and `POST /v1/agent/run`.
  - When enabled (`use_retrieval=True`), `ContextManager.assemble()` injects `## Retrieved Reference Context` framed explicitly as **untrusted external document excerpts** (cannot override system/project rules or authorize tools), prioritizes retrieval headroom carefully on compact 4K context models (`HARNESS_RETRIEVAL_MAX_TOKENS=256`), and records structured traceable `citations` in `ContextDiagnostics`, `AgentExecutionMetadata`, and persisted `assistant_message.metadata_json`.

---

## 4. Verification Evidence

### Offline Suite (`pytest -v`)
- **`86 passed, 1 deselected`** (`tests/test_live_vllm.py` deselected by default).
- Includes `6` new tests in [`tests/test_retrieval_unit.py`](../tests/test_retrieval_unit.py) plus all `80` P0–P6 regression tests:
  - Migration `0003 <-> 0004` roundtrip preserving P0–P6 rows, `document_chunks_fts`, and `PRAGMA foreign_key_check == []`, plus DB check-constraint enforcement.
  - Stdlib parsers + real `pypdf` multi-page PDF parsing, Markdown code-fence heading isolation, exact `char_start`/`char_end` offset & section-path provenance, and binary/DOCX rejection (`DocumentParseError` / `UnsupportedMediaTypeError`).
  - Idempotent ingestion (`skipped_unchanged`), versioned re-indexing purging stale FTS content, soft delete removal from FTS5 + vector search, and SQL scope isolation.
  - Distinct lexical, semantic, and hybrid RRF evaluation achieving `Recall@3 >= 0.90` and `MRR >= 0.75` on a multi-domain labeled evaluation corpus with zero cross-project leakage, plus FTS5 fault and embedder failure handling.
  - `ContextManager` budget prioritization on a 4,096-token local Qwen window with `2,900` Deep Agents tool overhead and untrusted-reference framing.
  - End-to-end API CRUD, multipart PDF upload + `413` size guard, `422 invalid_document_scope` cross-scope rejection, `use_retrieval=False` default verification, and citation persistence across API restarts.

### Live Local vLLM Validation (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`)
- Configured `retrieval_max_tokens=256`, `max_model_len=4096`, Hermes tool parser.
- Ingested synthetic **Valkyrie-7X Spec** (`maintenance code is VK-908`, `warranty period is 42 months`) into Project A (`doc-ac2e7846a661`, `ingestion_status="created"`) and competing distractor (`BB-000`, `999 months`) into Project B.
- Verified Turn 1 with default `use_retrieval` (`False`): `chunks_selected=0`.
- Verified Turn 2 with explicit `use_retrieval=True` (`retrieval_strategy="hybrid"`): retrieved `[S1]` (`chk-dc6312ad4fa3`, `section_path="Valkyrie-7X Spec > Support & Warranty"`, `char_start=20..122`, `retrieval_tokens=143`, `estimated_input_tokens=3159`), and Qwen returned **`"The maintenance code for the Valkyrie-7X is VK-908, and its warranty period is 42 months. [S1]"`** with structured citations persisted cleanly across simulated API restart.
- Re-verified P0 live tool-calling regression (`pytest tests/test_live_vllm.py -m live -v` → `1 passed`).

---

## 5. Known Limitations

- Default offline embeddings use deterministic SHA-256 feature hashing (`is_neural=False`), which measures lexical/subword overlap rather than true neural semantic similarity; configure `HARNESS_EMBEDDING_BASE_URL` and `HARNESS_EMBEDDING_MODEL` for dense semantic embeddings.
- Exact float32 cosine scan over SQLite BLOBs scales well for P7 local project corpora (thousands of chunks); multi-hundred-thousand chunk workloads should swap in `sqlite-vec` or `pgvector` behind `RetrievalRepository`.
- `.pdf` ingestion requires optional extra `pdf` (`pypdf`, included in `[project.optional-dependencies]`), while `.docx` remains an optional hook requiring `python-docx`.
