"""Offline deterministic unit & integration tests for P6 Persistent Memory."""

from __future__ import annotations

import logging
import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from sqlalchemy import text

from api import APISettings, create_app
from context import ContextManager, ContextMemoryItem, TokenEstimator, compose_system_prompt
from db import create_db_engine, create_session_factory, run_migrations
from db.models import utc_now
from gateway import (
    BaseModelProvider,
    GenerationBudget,
    ModelGateway,
    ModelPricing,
    ModelRegistry,
    ModelSpec,
    ProviderHealthReport,
    ProviderRegistry,
    ToolCallingStatus,
)
from memory import (
    DeterministicMemoryExtractor,
    MemoryEngine,
    MemoryRepository,
    MemoryRetriever,
    MemoryScopeError,
    ModelAssistedMemoryExtractor,
    SignalClassification,
)
from runtime import deep_agents as deep_agents_runtime


class PromptCapturingChatModel(BaseChatModel):
    """Fake BaseChatModel capturing full system + message payloads across turns."""

    responses: list[AIMessage] = []
    errors_by_call: dict[int, Any] = {}
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    recorded_calls: list[list[tuple[str, str]]] = []
    _cursor: int = 0
    _call_idx: int = 0
    _lock: Any = None

    def model_post_init(self, __context: Any) -> None:
        self._lock = threading.Lock()

    @property
    def _llm_type(self) -> str:
        return "memory-test-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> PromptCapturingChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        with self._lock:
            snapshot = [(m.type, str(m.content)) for m in messages]
            self.recorded_calls.append(snapshot)
            idx = self._call_idx
            self._call_idx += 1
            if idx in self.errors_by_call:
                raise self.errors_by_call[idx]
            if self._cursor >= len(self.responses):
                raise IndexError("PromptCapturingChatModel exhausted responses.")
            reply = self.responses[self._cursor]
            self._cursor += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])


class MockProvider(BaseModelProvider):
    provider_name = "local_vllm"

    def __init__(self, chat_model: BaseChatModel) -> None:
        self.chat_model = chat_model

    def build_chat_model(
        self,
        spec: ModelSpec,
        *,
        temperature: float = 0.0,
        timeout: float | None = None,
        **model_kwargs: Any,
    ) -> BaseChatModel:
        return self.chat_model

    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        return ProviderHealthReport(
            provider=self.provider_name,
            reachable=True,
            models_found=("Qwen/Qwen2.5-1.5B-Instruct-AWQ",),
            latency_ms=1.0,
        )


def _make_gateway(
    chat_model: BaseChatModel,
    *,
    context_window: int = 4096,
    max_calls: int | None = None,
) -> ModelGateway:
    registry = ModelRegistry(
        [
            ModelSpec(
                model_key="local-vllm/qwen2.5-1.5b-awq",
                provider="local_vllm",
                model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                capabilities=frozenset({"chat", "tool_calling", "general"}),
                context_window=context_window,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(0.0, 0.0),
            )
        ]
    )
    budget = GenerationBudget(max_calls=max_calls) if max_calls is not None else None
    return ModelGateway(
        registry=registry,
        providers=ProviderRegistry([MockProvider(chat_model)]),
        budget=budget,
    )


def _make_settings(
    db_path: Path,
    *,
    extraction_mode: str = "deterministic",
    memory_max_tokens: int = 256,
) -> APISettings:
    return APISettings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        db_auto_migrate=True,
        context_safety_margin_tokens=256,
        context_output_reserve_tokens=512,
        memory_extraction_mode=extraction_mode,
        memory_max_tokens=memory_max_tokens,
    )


# ---------------------------------------------------------------------------
# 1. Migration 0002 -> 0003 preservation, FTS5, and FK check
# ---------------------------------------------------------------------------


def test_migration_0002_to_0003_preserves_p5_records_and_fts5(tmp_path: Path) -> None:
    db_path = tmp_path / "mig_p6.db"
    url = f"sqlite:///{db_path.as_posix()}"

    cfg = Config("alembic.ini")
    cfg.set_main_option("script_location", "migrations")
    cfg.attributes["sqlalchemy_url"] = url

    command.upgrade(cfg, "0002_workspaces_and_projects")
    eng0 = sa.create_engine(url)
    with eng0.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO projects (id, workspace_id, name, description, instructions, shared_context, status, metadata_json, created_at, updated_at, archived_at) "
                "VALUES ('proj-legacy', 'ws-default', 'Legacy Proj', NULL, 'Stay sharp.', NULL, 'active', '{}', '2026-12-12 00:00:00', '2026-12-12 00:00:00', NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO conversations (id, workspace_id, project_id, title, status, metadata_json, created_at, updated_at, last_message_at) "
                "VALUES ('conv-p5', 'ws-default', 'proj-legacy', 'Prior Chat', 'active', '{}', '2026-12-12 00:00:00', '2026-12-12 00:00:00', NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO messages (id, conversation_id, role, content, status, sequence_number, created_at, metadata_json) "
                "VALUES ('msg-p5', 'conv-p5', 'user', 'Existing msg', 'completed', 1, '2026-12-12 00:00:00', '{}')"
            )
        )
    eng0.dispose()

    run_migrations(url)

    eng = create_db_engine(url)
    try:
        with eng.connect() as conn:
            assert conn.execute(text("PRAGMA foreign_key_check")).fetchall() == []
            assert (
                conn.execute(
                    text("SELECT name FROM sqlite_master WHERE name='memories_fts'")
                ).scalar_one()
                == "memories_fts"
            )
            assert conn.execute(text("SELECT id FROM projects")).fetchall() == [("proj-legacy",)]
            assert conn.execute(text("SELECT id FROM conversations")).fetchall() == [("conv-p5",)]
            assert conn.execute(text("SELECT id FROM messages")).fetchall() == [("msg-p5",)]
    finally:
        eng.dispose()


# ---------------------------------------------------------------------------
# 2. Extraction reliability: user assertions vs assistant suggestions, model failure isolation
# ---------------------------------------------------------------------------


def test_deterministic_extractor_ignores_assistant_suggestions_and_accepts_confirmed_decisions() -> None:
    extractor = DeterministicMemoryExtractor()

    # Assistant suggestion alone MUST NEVER become stored memory; scratch prompt ignored
    rejected = extractor.extract(
        user_content="Calculate the total cost of 12 items priced at 250 each.",
        assistant_content="I suggest using 15% discount and switching default currency to EUR. Maybe consider caching results.",
    )
    assert rejected == []

    # User-confirmed decision + durable fact + preference are extracted
    accepted = extractor.extract(
        user_content=(
            "Remember that standard unit price of Widget-Z is 320. "
            "I prefer responses rounded to whole numbers. "
            "Agreed, we decided to switch Widget-Z discount tier from 5% to 10%."
        ),
        assistant_content="Option A or B could work.",
    )
    categories = {c.category.value for c in accepted}
    assert {"durable_fact", "user_preference", "decision"} <= categories
    assert all(c.scope is None for c in accepted)


def test_model_extractor_validation_budget_timeout_and_failure_isolation(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "model_ext.db"

    # Model-assisted extractor rejects assistant suggestions & malformed JSON raises cleanly
    bad_json_model = PromptCapturingChatModel(
        responses=[AIMessage(content="not valid json at all")]
    )
    extractor_bad = ModelAssistedMemoryExtractor(model=bad_json_model)
    with pytest.raises(ValueError, match="invalid JSON"):
        extractor_bad.extract(user_content="Remember deployment uses Docker.")

    mixed_model = PromptCapturingChatModel(
        responses=[
            AIMessage(
                content="""```json
{"memories":[
  {"category":"decision","signal_type":"assistant_suggestion","canonical_key":"decision:bad","content":"Maybe try Redis.","confidence":0.95,"workspace_scoped":false},
  {"category":"durable_fact","signal_type":"user_assertion","canonical_key":"fact:sku_alpha","content":"SKU Alpha price is 450.","confidence":0.90,"workspace_scoped":true}
]}
```"""
            )
        ]
    )
    extractor_ok = ModelAssistedMemoryExtractor(model=mixed_model)
    extracted = extractor_ok.extract(user_content="Workspace fact: SKU Alpha price is 450.")
    assert len(extracted) == 1
    assert extracted[0].canonical_key == "fact:sku_alpha"

    # End-to-end API: if model extractor hits GenerationBudget / Timeout during post-turn extraction,
    # the completed user turn STILL succeeds with 200 OK and failure recorded safely!
    turn_chat_model = PromptCapturingChatModel(
        responses=[AIMessage(content="Turn completed normally.")],
    )
    failing_ext_model = PromptCapturingChatModel(
        responses=[],
        errors_by_call={0: TimeoutError("extractor timeout")},
    )
    gw = _make_gateway(turn_chat_model, max_calls=2)
    settings = _make_settings(db_path, extraction_mode="model")
    app_setup = create_app(settings=settings, gateway=gw)
    with TestClient(app_setup) as _:
        pass

    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    mem_repo = MemoryRepository(session_factory)
    # Build custom engine where model extractor runs over exhausted gateway budget (max_calls=0)
    exhausted_gw = _make_gateway(failing_ext_model, max_calls=1)
    exhausted_gw.budget.consume(purpose="prior", provider="local_vllm", model_id="qwen")  # type: ignore[union-attr]
    mem_engine = MemoryEngine(
        mem_repo,
        model_extractor=ModelAssistedMemoryExtractor(gateway=exhausted_gw, timeout_seconds=1.0),
        default_extraction_mode="model",
    )
    app = create_app(settings=settings, gateway=gw, memory_engine=mem_engine)
    with TestClient(app) as client:
        conv_id = client.post("/v1/conversations", json={"title": "Failure Isolation"}).json()["id"]
        r = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Please note API endpoint uses port 9000."},
        )
        assert r.status_code == 200
        assert r.json()["output"] == "Turn completed normally."
        ext_meta = r.json()["metadata"]["memory_extraction"]
        assert ext_meta["status"] == "failed"
        assert ext_meta["error_category"] in ("budget", "timeout")
    engine.dispose()


# ---------------------------------------------------------------------------
# 3. Dedup, updates, contradiction supersession, idempotency, soft-delete, FTS5 & portable fallback
# ---------------------------------------------------------------------------


def test_dedup_supersession_manual_correction_soft_delete_and_expiration(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "lifecycle.db"
    chat_model = PromptCapturingChatModel(responses=[])
    settings = _make_settings(db_path)
    app = create_app(settings=settings, gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        proj_id = client.post("/v1/projects", json={"name": "Pricing Rules"}).json()["id"]

        # Create initial decision
        m1 = client.post(
            "/v1/memories",
            json={
                "category": "decision",
                "scope": "project",
                "project_id": proj_id,
                "canonical_key": "decision:discount_tier",
                "content": "Widget-Z discount tier is 5%.",
            },
        ).json()

        # Duplicate exact content -> deduplicated (returns existing id without creating second active record)
        m1_dup = client.post(
            "/v1/memories",
            json={
                "category": "decision",
                "scope": "project",
                "project_id": proj_id,
                "canonical_key": "decision:discount_tier",
                "content": "Widget-Z discount tier is 5%.",
            },
        ).json()
        assert m1_dup["id"] == m1["id"]

        # Contradiction on same canonical_key -> supersedes old row & removes old from active retrieval
        m2 = client.post(
            "/v1/memories",
            json={
                "category": "decision",
                "scope": "project",
                "project_id": proj_id,
                "canonical_key": "decision:discount_tier",
                "content": "Widget-Z discount tier is 10%.",
            },
        ).json()
        assert m2["id"] != m1["id"]
        assert client.get(f"/v1/memories/{m1['id']}").json()["status"] == "superseded"
        assert client.get(f"/v1/memories/{m1['id']}").json()["superseded_by_id"] == m2["id"]

        prov = client.get(f"/v1/memories/{m2['id']}/provenance").json()
        assert m1["id"] in prov["superseded_memories"]

        # Manual correction updates FTS immediately
        corrected = client.patch(
            f"/v1/memories/{m2['id']}",
            json={"content": "Widget-Z verified discount tier is 12%."},
        )
        assert corrected.status_code == 200
        assert corrected.json()["version"] == 2
        search_12 = client.get(f"/v1/memories?project_id={proj_id}&query=verified").json()
        assert search_12["total"] == 1
        assert search_12["items"][0]["id"] == m2["id"]

        # Expired memory never retrieved in active queries
        past_ts = (utc_now() - timedelta(days=2)).isoformat()
        exp_mem = client.post(
            "/v1/memories",
            json={
                "category": "workflow_state",
                "scope": "project",
                "project_id": proj_id,
                "content": "Temporary outage window expired.",
                "expires_at": past_ts,
            },
        ).json()
        active_list = client.get(f"/v1/memories?project_id={proj_id}").json()
        assert exp_mem["id"] not in {m["id"] for m in active_list["items"]}

        # Soft delete -> removed from FTS and retrieval immediately; provenance kept; repeat delete idempotent
        del1 = client.delete(f"/v1/memories/{m2['id']}")
        assert del1.status_code == 200
        assert del1.json()["status"] == "deleted"
        del2 = client.delete(f"/v1/memories/{m2['id']}")
        assert del2.status_code == 200

        # Cannot edit deleted or superseded memories (409)
        assert (
            client.patch(
                f"/v1/memories/{m2['id']}", json={"content": "Resurrect"}
            ).status_code
            == 409
        )
        assert (
            client.patch(
                f"/v1/memories/{m1['id']}", json={"content": "Edit old"}
            ).status_code
            == 409
        )

        # Provenance preserved even after deletion
        prov_after_del = client.get(f"/v1/memories/{m2['id']}/provenance")
        assert prov_after_del.status_code == 200
        assert [v["change_reason"] for v in prov_after_del.json()["versions"]] == [
            "manual",
            "manual_correction",
            "deleted",
        ]

    # Verify FTS5 table directly has zero active entries for deleted/superseded IDs and portable fallback works
    eng = create_db_engine(settings.database_url)
    try:
        with eng.connect() as conn:
            fts_rows = conn.execute(
                text("SELECT memory_id FROM memories_fts")
            ).fetchall()
            fts_ids = {r[0] for r in fts_rows}
            assert m1["id"] not in fts_ids
            assert m2["id"] not in fts_ids

        sf = create_session_factory(eng)
        mem_repo = MemoryRepository(sf)
        _, outcome = mem_repo.upsert_memory(
            category="durable_fact",
            scope="project",
            project_id=proj_id,
            canonical_key="fact:update_test",
            content="Initial value 100.",
        )
        assert outcome == "created"
        updated_dto, outcome2 = mem_repo.upsert_memory(
            category="durable_fact",
            scope="project",
            project_id=proj_id,
            canonical_key="fact:update_test",
            content="Refined value 110.",
            conflict_mode="update_in_place",
        )
        assert outcome2 == "updated"
        assert updated_dto.version == 2

        portable_ret = MemoryRetriever(mem_repo, use_fts=False)
        res = portable_ret.retrieve(
            query="Refined value",
            workspace_id="ws-default",
            project_id=proj_id,
            conversation_id="conv-any",
        )
        assert [s.memory.id for s in res.selected] == [updated_dto.id]
        assert res.method == "portable_lexical_bm25"

        # Idempotent extraction run check
        mem_engine = MemoryEngine(mem_repo, retriever=portable_ret)
        conv_id_dummy = "conv-idem-check"
        with sf.begin() as s:
            s.execute(
                text(
                    "INSERT INTO conversations (id, workspace_id, project_id, title, status, metadata_json, created_at, updated_at) "
                    f"VALUES ('{conv_id_dummy}', 'ws-default', '{proj_id}', 'Idem', 'active', '{{}}', '2026-12-12 00:00:00', '2026-12-12 00:00:00')"
                )
            )
            s.execute(
                text(
                    "INSERT INTO messages (id, conversation_id, role, content, status, sequence_number, created_at, metadata_json) "
                    f"VALUES ('msg-u1', '{conv_id_dummy}', 'user', 'Remember unit price of Gadget-K is 500.', 'completed', 1, '2026-12-12 00:00:00', '{{}}'), "
                    f"('msg-a1', '{conv_id_dummy}', 'assistant', 'Noted.', 'completed', 2, '2026-12-12 00:00:00', '{{}}')"
                )
            )
        run1 = mem_engine.extract_and_store_turn(
            workspace_id="ws-default",
            project_id=proj_id,
            conversation_id=conv_id_dummy,
            user_message_id="msg-u1",
            assistant_message_id="msg-a1",
            user_content="Remember unit price of Gadget-K is 500.",
            assistant_content="Noted.",
        )
        run2 = mem_engine.extract_and_store_turn(
            workspace_id="ws-default",
            project_id=proj_id,
            conversation_id=conv_id_dummy,
            user_message_id="msg-u1",
            assistant_message_id="msg-a1",
            user_content="Remember unit price of Gadget-K is 500.",
            assistant_content="Noted.",
        )
        assert run1.status == "completed" and run1.memories_created == 1
        assert run2.status == "skipped_idempotent"
    finally:
        eng.dispose()


# ---------------------------------------------------------------------------
# 4. Context budgeting, precedence, no output/input starvation, and restart persistence
# ---------------------------------------------------------------------------


def test_memory_token_budget_never_starves_input_or_output() -> None:
    cm = ContextManager(estimator=TokenEstimator(mode="auto"))
    small_spec = ModelSpec(
        model_key="local-vllm/qwen2.5-1.5b-awq",
        provider="local_vllm",
        model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        capabilities=frozenset({"chat"}),
        context_window=4096,
        supports_tools=True,
    )
    many_memories = [
        ContextMemoryItem(
            id=f"mem-{i}",
            scope="project",
            category="durable_fact",
            content=f"Fact number {i} with padding detail " + ("tokenword " * 18),
        )
        for i in range(10)
    ]
    assembly = cm.assemble(
        current_input="Calculate price for Widget-Z.",
        model_spec=small_spec,
        system_prompt=deep_agents_runtime.DEFAULT_SYSTEM_PROMPT,
        tool_schema_tokens=2900,
        memories=many_memories,
    )
    # 4096 - 512 - 256 = 3328; base overhead ~2965 => ~363 remaining => half <= 181 tokens
    assert assembly.memory_tokens <= 181
    assert assembly.memories_selected < len(many_memories)
    assert assembly.memories_excluded > 0
    assert assembly.reserved_output_tokens == 512
    assert assembly.estimated_input_tokens <= (4096 - 512 - 256)
    assert assembly.final_messages[0]["content"] == assembly.effective_system_prompt
    assert deep_agents_runtime.DEFAULT_SYSTEM_PROMPT in assembly.effective_system_prompt


# ---------------------------------------------------------------------------
# 5. Cross-conversation 6-conversation acceptance scenario + restart persistence
# ---------------------------------------------------------------------------


def test_cross_conversation_six_thread_memory_acceptance_and_restart_isolation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_path = tmp_path / "acceptance_p6.db"
    chat_model_1 = PromptCapturingChatModel(
        responses=[AIMessage(content="Reply")] * 6
    )
    settings = _make_settings(db_path, extraction_mode="deterministic")
    app_1 = create_app(settings=settings, gateway=_make_gateway(chat_model_1))

    with caplog.at_level(logging.INFO, logger="harness_lab.api"):
        with TestClient(app_1) as client_1:
            ws2 = client_1.post(
                "/v1/workspaces", json={"name": "Second Workspace"}
            ).json()["id"]
            proj_a = client_1.post(
                "/v1/projects",
                json={"name": "Project A — Widget Commerce", "instructions": "Be exact."},
            ).json()["id"]
            proj_b = client_1.post(
                "/v1/projects",
                json={"name": "Project B — Unrelated Secret"},
            ).json()["id"]

            # Seed an old 5% discount rule on Project A that Conv 3 will contradict/supersede
            old_disc = client_1.post(
                "/v1/memories",
                json={
                    "category": "decision",
                    "scope": "project",
                    "project_id": proj_a,
                    "canonical_key": "decision:widget_z_discount_tier",
                    "content": "Widget-Z discount tier is 5%.",
                },
            ).json()

            # Conversation 1 (Project A): preferences & technical knowledge
            c1 = client_1.post("/v1/conversations", json={"title": "C1", "project_id": proj_a}).json()["id"]
            assert (
                client_1.post(
                    f"/v1/conversations/{c1}/messages",
                    json={
                        "content": (
                            "I prefer responses concise and noting tax-exempt status. "
                            "vLLM server requires hermes tool parser."
                        )
                    },
                ).status_code
                == 200
            )

            # Conversation 2 (Project A): durable pricing fact
            c2 = client_1.post("/v1/conversations", json={"title": "C2", "project_id": proj_a}).json()["id"]
            assert (
                client_1.post(
                    f"/v1/conversations/{c2}/messages",
                    json={"content": "Remember that standard unit price for Widget-Z is 320."},
                ).status_code
                == 200
            )

            # Conversation 3 (Project A): user-confirmed update contradicting 5% -> 10%
            c3 = client_1.post("/v1/conversations", json={"title": "C3", "project_id": proj_a}).json()["id"]
            assert (
                client_1.post(
                    f"/v1/conversations/{c3}/messages",
                    json={
                        "content": "Confirmed: switch widget_z_discount_tier from 5% to 10%."
                    },
                ).status_code
                == 200
            )
            assert client_1.get(f"/v1/memories/{old_disc['id']}").json()["status"] == "superseded"

            # Conversation 4 (Project B — unrelated): secret must NEVER leak to Project A
            c4 = client_1.post("/v1/conversations", json={"title": "C4", "project_id": proj_b}).json()["id"]
            assert (
                client_1.post(
                    f"/v1/conversations/{c4}/messages",
                    json={"content": "Remember that Project B secret code is ORION-99."},
                ).status_code
                == 200
            )

            # Conversation 5 (Workspace 1 standalone): explicit workspace rule + standalone conv-only secret
            c5 = client_1.post("/v1/conversations", json={"title": "C5 Standalone"}).json()["id"]
            assert (
                client_1.post(
                    f"/v1/conversations/{c5}/messages",
                    json={
                        "content": (
                            "Workspace rule: deployment target uses WSL2 Ubuntu 24.04. "
                            "Remember that standalone private note is CONV5-ONLY-TOKEN."
                        )
                    },
                ).status_code
                == 200
            )

            # Also seed an unrelated Workspace 2 memory proving workspace SQL isolation
            proj_ws2 = client_1.post(
                "/v1/projects", json={"workspace_id": ws2, "name": "WS2 Proj"}
            ).json()["id"]
            client_1.post(
                "/v1/memories",
                json={
                    "category": "durable_fact",
                    "scope": "workspace",
                    "workspace_id": ws2,
                    "content": "WS2 confidential Widget-Z override is WS2-LEAK.",
                },
            )
            assert proj_ws2

    # Simulated backend restart before starting Conversation 6!
    chat_model_2 = PromptCapturingChatModel(
        responses=[AIMessage(content="Conversation 6 answer using retrieved memories.")]
    )
    app_2 = create_app(settings=settings, gateway=_make_gateway(chat_model_2))
    with TestClient(app_2) as client_2:
        c6 = client_2.post(
            "/v1/conversations", json={"title": "C6 Retrieval", "project_id": proj_a}
        ).json()["id"]
        r6 = client_2.post(
            f"/v1/conversations/{c6}/messages",
            json={
                "content": (
                    "What is the Widget-Z unit price, discount tier, and WSL2 deployment target?"
                )
            },
        )
        assert r6.status_code == 200
        ctx6 = r6.json()["metadata"]["context"]
        assert ctx6["memories_selected"] >= 3
        assert ctx6["memory_tokens"] > 0

    sys_c6 = [t for r, t in chat_model_2.recorded_calls[0] if r == "system"][0]
    assert "Widget-Z is 320" in sys_c6
    assert "10%" in sys_c6
    assert "WSL2 Ubuntu 24.04" in sys_c6
    assert "5%." not in sys_c6
    assert "ORION-99" not in sys_c6
    assert "CONV5-ONLY-TOKEN" not in sys_c6
    assert "WS2-LEAK" not in sys_c6
    assert "Relevant Persistent Memory" in sys_c6
    assert deep_agents_runtime.DEFAULT_SYSTEM_PROMPT in sys_c6

    # Raw memory texts must never appear in server logs
    assert "ORION-99" not in caplog.text
    assert "Widget-Z is 320" not in caplog.text



def test_global_memory_explicit_only_and_standalone_backward_compat(tmp_path: Path) -> None:
    db_path = tmp_path / "global_compat.db"
    chat_model = PromptCapturingChatModel(
        responses=[
            AIMessage(content="Reply 1"),
            AIMessage(content="Reply 2"),
        ]
    )
    settings = _make_settings(db_path)
    app = create_app(settings=settings, gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        # Standalone conversation with empty memory store keeps exact DEFAULT_SYSTEM_PROMPT
        standalone = client.post("/v1/conversations", json={"title": "Bare"}).json()["id"]
        r1 = client.post(
            f"/v1/conversations/{standalone}/messages",
            json={"content": "Compute 2 + 2.", "use_memory": False},
        )
        assert r1.status_code == 200
        assert r1.json()["metadata"]["context"]["memory_tokens"] == 0
        assert (
            [t for r, t in chat_model.recorded_calls[0] if r == "system"][0]
            == deep_agents_runtime.DEFAULT_SYSTEM_PROMPT
        )

        # Explicitly created global memory is rejected if workspace_id also set (422)
        bad_global = client.post(
            "/v1/memories",
            json={
                "category": "user_preference",
                "scope": "global",
                "workspace_id": "ws-default",
                "content": "Global note with bad scope target.",
            },
        )
        assert bad_global.status_code == 422

        good_global = client.post(
            "/v1/memories",
            json={
                "category": "technical_knowledge",
                "scope": "global",
                "content": "Harness global benchmark tool uses Decimal precision.",
            },
        )
        assert good_global.status_code == 201

        ws2 = client.post("/v1/workspaces", json={"name": "WS2"}).json()["id"]
        c_ws2 = client.post(
            "/v1/conversations", json={"workspace_id": ws2, "title": "WS2 Thread"}
        ).json()["id"]
        r2 = client.post(
            f"/v1/conversations/{c_ws2}/messages",
            json={"content": "Does the harness benchmark tool use Decimal precision?"},
        )
        assert r2.status_code == 200
        assert r2.json()["metadata"]["context"]["memories_selected"] == 1

    sys_ws2 = [t for r, t in chat_model.recorded_calls[1] if r == "system"][0]
    assert "Decimal precision" in sys_ws2


# ---------------------------------------------------------------------------
# 10. Pre-commit audit hardening tests (scope guards, provenance, fallback)
# ---------------------------------------------------------------------------


def test_single_memory_scope_guard_blocks_cross_project_and_cross_workspace(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "single_scope_guard.db"
    chat_model = PromptCapturingChatModel(responses=[AIMessage(content="ok")])
    settings = _make_settings(db_path)
    app = create_app(settings=settings, gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        ws2 = client.post("/v1/workspaces", json={"name": "Second WS"}).json()["id"]
        proj_a = client.post(
            "/v1/projects",
            json={"workspace_id": "ws-default", "name": "Alpha"},
        ).json()["id"]
        proj_b = client.post(
            "/v1/projects",
            json={"workspace_id": "ws-default", "name": "Beta"},
        ).json()["id"]

        mem_a = client.post(
            "/v1/memories",
            json={
                "category": "durable_fact",
                "scope": "project",
                "workspace_id": "ws-default",
                "project_id": proj_a,
                "content": "Alpha project uses port 9100.",
            },
        )
        assert mem_a.status_code == 201
        mem_id = mem_a.json()["id"]

        # Same project succeeds
        assert (
            client.get(
                f"/v1/memories/{mem_id}",
                params={"workspace_id": "ws-default", "project_id": proj_a},
            ).status_code
            == 200
        )

        # Cross-project read, provenance, update, and delete are all rejected at repo boundary (422)
        for method, kwargs in (
            ("GET", {"url": f"/v1/memories/{mem_id}", "params": {"project_id": proj_b}}),
            (
                "GET",
                {
                    "url": f"/v1/memories/{mem_id}/provenance",
                    "params": {"project_id": proj_b},
                },
            ),
            (
                "PATCH",
                {
                    "url": f"/v1/memories/{mem_id}",
                    "params": {"project_id": proj_b},
                    "json": {"content": "Tampered cross-project value."},
                },
            ),
            (
                "DELETE",
                {"url": f"/v1/memories/{mem_id}", "params": {"project_id": proj_b}},
            ),
            # Cross-workspace attempts must also fail
            ("GET", {"url": f"/v1/memories/{mem_id}", "params": {"workspace_id": ws2}}),
            ("DELETE", {"url": f"/v1/memories/{mem_id}", "params": {"workspace_id": ws2}}),
        ):
            resp = client.request(method, **kwargs)
            assert resp.status_code == 422
            assert resp.json()["error"]["code"] == "invalid_memory_scope"

        # Verify original memory was untouched after rejected mutations
        still_intact = client.get(f"/v1/memories/{mem_id}").json()
        assert still_intact["status"] == "active"
        assert still_intact["content"] == "Alpha project uses port 9100."

        # Also test direct repository call raises MemoryScopeError
        repo = app.state.service.memory_engine.repository
        with pytest.raises(MemoryScopeError):
            repo.update_memory(
                mem_id,
                updates={"content": "Should fail"},
                workspace_id=ws2,
            )


def test_accepted_assistant_proposal_and_tool_verified_classification(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "proposal_and_tool.db"
    chat_model = PromptCapturingChatModel(
        responses=[
            AIMessage(content="I suggest we standardize on PostgreSQL 16 for production."),
            AIMessage(content="Understood, proceeding with PostgreSQL 16."),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate_total",
                        "args": {"unit_price": 125.0, "quantity": 4},
                        "id": "call-tool-mem-1",
                    }
                ],
            ),
            AIMessage(content="The verified total is 500."),
        ]
    )
    settings = _make_settings(db_path)
    app = create_app(settings=settings, gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        proj = client.post(
            "/v1/projects",
            json={"workspace_id": "ws-default", "name": "PropToolProj"},
        ).json()["id"]
        conv = client.post(
            "/v1/conversations",
            json={"workspace_id": "ws-default", "project_id": proj, "title": "Proposal Flow"},
        ).json()["id"]

        # Turn 1: Assistant makes an unconfirmed suggestion -> must NOT be stored yet
        t1 = client.post(
            f"/v1/conversations/{conv}/messages",
            json={"content": "What database should we consider?"},
        )
        assert t1.status_code == 200
        assert t1.json()["metadata"]["memory_extraction"]["memories_created"] == 0

        # Turn 2: User explicitly accepts prior assistant proposal -> stored with provenance
        t2 = client.post(
            f"/v1/conversations/{conv}/messages",
            json={"content": "Yes, agreed, let's use that."},
        )
        assert t2.status_code == 200
        assert t2.json()["metadata"]["memory_extraction"]["memories_created"] == 1

        # Turn 3: Tool-verified calculation user asks to save -> retains tool_verified_fact & tool_name
        t3 = client.post(
            f"/v1/conversations/{conv}/messages",
            json={"content": "Calculate total for 4 units at 125 and remember the verified total."},
        )
        assert t3.status_code == 200
        assert t3.json()["metadata"]["tool_invoked"] is True
        assert t3.json()["metadata"]["memory_extraction"]["memories_created"] == 1

        listed = client.get(
            "/v1/memories",
            params={"workspace_id": "ws-default", "project_id": proj},
        ).json()["items"]
        contents_by_signal = {
            item["metadata"].get("signal_type"): item for item in listed
        }
        assert SignalClassification.USER_CONFIRMED_DECISION.value in contents_by_signal
        prop_item = contents_by_signal[SignalClassification.USER_CONFIRMED_DECISION.value]
        assert "PostgreSQL 16 for production" in prop_item["content"]
        assert prop_item["metadata"]["accepted_from_assistant_proposal"] is True

        assert SignalClassification.TOOL_VERIFIED_FACT.value in contents_by_signal
        tool_item = contents_by_signal[SignalClassification.TOOL_VERIFIED_FACT.value]
        assert tool_item["metadata"]["tool_name"] == "calculate_total"
        assert "500" in tool_item["content"]


def test_fts5_retrieval_failure_falls_back_cleanly_within_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "fts_fallback.db"
    url = f"sqlite:///{db_path.as_posix()}"
    run_migrations(url)
    eng = create_db_engine(url)
    session_factory = create_session_factory(eng)
    repo = MemoryRepository(session_factory)
    retriever = MemoryRetriever(repo)

    with eng.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO workspaces (id, name, slug, is_default, status, metadata_json, created_at, updated_at) "
                "VALUES ('ws-a', 'A', 'a', 0, 'active', '{}', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z'), "
                "('ws-b', 'B', 'b', 0, 'active', '{}', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO projects (id, workspace_id, name, description, instructions, shared_context, status, metadata_json, created_at, updated_at) "
                "VALUES ('proj-a', 'ws-a', 'PA', '', '', '', 'active', '{}', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z'), "
                "('proj-b', 'ws-b', 'PB', '', '', '', 'active', '{}', '2026-12-12T00:00:00Z', '2026-12-12T00:00:00Z')"
            )
        )

    repo.upsert_memory(
        category="durable_fact",
        scope="project",
        workspace_id="ws-a",
        project_id="proj-a",
        canonical_key="port_a",
        content="Alpha target deployment port is 9443.",
        confidence=0.95,
    )
    repo.upsert_memory(
        category="durable_fact",
        scope="project",
        workspace_id="ws-b",
        project_id="proj-b",
        canonical_key="port_b",
        content="Beta secret deployment port is 9999.",
        confidence=0.99,
    )

    def _boom(*args: Any, **kwargs: Any) -> dict[str, float]:
        raise RuntimeError("simulated FTS5 syntax corruption")

    monkeypatch.setattr(repo, "fts_rank_candidates", _boom)

    res = retriever.retrieve(
        query="What is the deployment port?",
        workspace_id="ws-a",
        project_id="proj-a",
        conversation_id=None,
        limit=5,
    )
    assert res.method == "portable_lexical_bm25"
    assert any("FTS5 retrieval failed" in w for w in res.warnings)
    assert len(res.selected) == 1
    assert "9443" in res.selected[0].memory.content
    assert all(item.memory.workspace_id == "ws-a" for item in res.selected)
