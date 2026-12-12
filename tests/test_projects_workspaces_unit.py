"""Offline deterministic unit & integration tests for P5 Workspaces & Projects."""

from __future__ import annotations

import logging
import threading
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
from sqlalchemy.exc import IntegrityError

from api import APISettings, create_app
from context import ContextManager, TokenEstimator, compose_system_prompt
from db import (
    DEFAULT_WORKSPACE_ID,
    ConversationORM,
    ProjectORM,
    create_db_engine,
    create_session_factory,
    run_migrations,
)
from gateway import (
    BaseModelProvider,
    ModelGateway,
    ModelPricing,
    ModelRegistry,
    ModelSpec,
    ProviderHealthReport,
    ProviderRegistry,
    ToolCallingStatus,
)
from runtime import deep_agents as deep_agents_runtime


class PromptCapturingChatModel(BaseChatModel):
    """Fake BaseChatModel capturing full system + history messages sent on each call."""

    responses: list[AIMessage] = []
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    recorded_calls: list[list[tuple[str, str]]] = []
    _cursor: int = 0
    _lock: Any = None

    def model_post_init(self, __context: Any) -> None:
        self._lock = threading.Lock()

    @property
    def _llm_type(self) -> str:
        return "prompt-capturing-chat-model"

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
            if self._cursor >= len(self.responses):
                raise IndexError("PromptCapturingChatModel ran out of responses.")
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
    return ModelGateway(
        registry=registry,
        providers=ProviderRegistry([MockProvider(chat_model)]),
    )


def _make_settings(
    db_path: Path,
    *,
    max_input_tokens: int | None = None,
) -> APISettings:
    return APISettings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        db_auto_migrate=True,
        context_safety_margin_tokens=256,
        context_output_reserve_tokens=512,
        context_max_input_tokens=max_input_tokens,
    )


# ---------------------------------------------------------------------------
# 1. Migration 0001 -> 0002 safety, backfill, and DB-level foreign keys
# ---------------------------------------------------------------------------


def test_migration_0001_to_0002_preserves_existing_data_and_fk_integrity(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "upgrade_p5.db"
    url = f"sqlite:///{db_path.as_posix()}"

    cfg = Config("alembic.ini")
    cfg.set_main_option("script_location", "migrations")
    cfg.attributes["sqlalchemy_url"] = url

    # Start at P3/P4 schema (0001) and insert legacy conversation + messages
    command.upgrade(cfg, "0001_initial_conversations")
    raw_engine = sa.create_engine(url)
    with raw_engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO conversations (id, title, status, metadata_json, created_at, updated_at, last_message_at) "
                "VALUES ('conv-legacy', 'Legacy P4 Chat', 'active', '{}', '2026-12-10 00:00:00', '2026-12-10 00:05:00', '2026-12-10 00:05:00')"
            )
        )
        conn.execute(
            sa.text(
                "INSERT INTO messages (id, conversation_id, role, content, status, sequence_number, created_at, metadata_json) "
                "VALUES "
                "('msg-l1', 'conv-legacy', 'user', '12 * 250?', 'completed', 1, '2026-12-10 00:01:00', '{}'), "
                "('msg-l2', 'conv-legacy', 'assistant', '3000', 'completed', 2, '2026-12-10 00:02:00', '{}')"
            )
        )
    raw_engine.dispose()

    # Non-destructive upgrade to head (0002)
    run_migrations(url)

    engine = create_db_engine(url)
    try:
        with engine.connect() as conn:
            ws_rows = conn.execute(
                text("SELECT id, slug, is_default FROM workspaces")
            ).fetchall()
            assert ws_rows == [("ws-default", "default", 1)]

            conv_rows = conn.execute(
                text("SELECT id, workspace_id, project_id, title FROM conversations")
            ).fetchall()
            assert conv_rows == [("conv-legacy", "ws-default", None, "Legacy P4 Chat")]

            msg_rows = conn.execute(
                text(
                    "SELECT id, conversation_id, role, content, sequence_number "
                    "FROM messages ORDER BY sequence_number ASC"
                )
            ).fetchall()
            assert msg_rows == [
                ("msg-l1", "conv-legacy", "user", "12 * 250?", 1),
                ("msg-l2", "conv-legacy", "assistant", "3000", 2),
            ]
            assert conn.execute(text("PRAGMA foreign_key_check")).fetchall() == []

        # Database-level FK must reject cross-workspace (project_id, workspace_id) links
        SessionLocal = create_session_factory(engine)
        with SessionLocal() as session:
            session.execute(
                text(
                    "INSERT INTO workspaces (id, slug, name, description, status, is_default, metadata_json, created_at, updated_at) "
                    "VALUES ('ws-other', 'other', 'Other WS', NULL, 'active', 0, '{}', '2026-12-12 00:00:00', '2026-12-12 00:00:00')"
                )
            )
            session.add(
                ProjectORM(
                    id="proj-other",
                    workspace_id="ws-other",
                    name="Isolated Project",
                )
            )
            session.flush()
            session.add(
                ConversationORM(
                    id="conv-cross",
                    workspace_id=DEFAULT_WORKSPACE_ID,
                    project_id="proj-other",
                    title="Invalid cross-workspace link",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. Workspace & Project CRUD, uniqueness, clearing, and archival rules
# ---------------------------------------------------------------------------


def test_workspace_project_crud_uniqueness_and_clear_fields(tmp_path: Path) -> None:
    db_path = tmp_path / "crud.db"
    chat_model = PromptCapturingChatModel(responses=[])
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        # Default workspace seeded automatically
        ws_list = client.get("/v1/workspaces")
        assert ws_list.status_code == 200
        assert ws_list.json()["total"] == 1
        assert ws_list.json()["items"][0]["id"] == "ws-default"
        assert ws_list.json()["items"][0]["is_default"] is True

        ws_def = client.get("/v1/workspaces/default")
        assert ws_def.status_code == 200
        assert ws_def.json()["id"] == "ws-default"

        assert client.get("/v1/workspaces/ws-missing").status_code == 404

        # Create second workspace + slug conflict guard
        r_ws2 = client.post(
            "/v1/workspaces",
            json={"name": "Engineering Space", "slug": "eng-space"},
        )
        assert r_ws2.status_code == 201
        ws2_id = r_ws2.json()["id"]

        r_dup_slug = client.post(
            "/v1/workspaces",
            json={"name": "Engineering Clone", "slug": "eng-space"},
        )
        assert r_dup_slug.status_code == 409
        assert r_dup_slug.json()["error"]["code"] == "workspace_slug_conflict"

        # Create projects in ws-default and ws2 (same name allowed across separate workspaces)
        r_p1 = client.post(
            "/v1/projects",
            json={
                "name": "Billing Assistant",
                "description": "Pricing rules",
                "instructions": "Always show tax breakdown.",
                "shared_context": "Currency is USD.",
            },
        )
        assert r_p1.status_code == 201
        p1 = r_p1.json()
        assert p1["workspace_id"] == "ws-default"
        assert p1["status"] == "active"

        # Duplicate name in same workspace -> 409
        r_p_dup = client.post(
            "/v1/projects",
            json={"workspace_id": "ws-default", "name": "Billing Assistant"},
        )
        assert r_p_dup.status_code == 409
        assert r_p_dup.json()["error"]["code"] == "project_name_conflict"

        # Same name in ws2 succeeds
        r_p2 = client.post(
            "/v1/projects",
            json={"workspace_id": ws2_id, "name": "Billing Assistant"},
        )
        assert r_p2.status_code == 201
        p2_id = r_p2.json()["id"]

        # Workspace filter on GET /v1/projects
        ws2_projects = client.get(f"/v1/projects?workspace_id={ws2_id}").json()
        assert ws2_projects["total"] == 1
        assert ws2_projects["items"][0]["id"] == p2_id

        # Partial PATCH preserves unspecified fields; explicit null clears shared_context
        r_patch = client.patch(
            f"/v1/projects/{p1['id']}",
            json={"instructions": "Always round to 2 decimals.", "shared_context": None},
        )
        assert r_patch.status_code == 200
        patched = r_patch.json()
        assert patched["instructions"] == "Always round to 2 decimals."
        assert patched["shared_context"] is None
        assert patched["description"] == "Pricing rules"

        # Invalid empty patch and null name rejected cleanly (422)
        assert client.patch(f"/v1/projects/{p1['id']}", json={}).status_code == 422
        assert client.patch(f"/v1/projects/{p1['id']}", json={"name": None}).status_code == 422

        # Archive p1 -> archived_at populated, idempotent, name stays reserved in ws-default
        r_arch = client.post(f"/v1/projects/{p1['id']}/archive")
        assert r_arch.status_code == 200
        assert r_arch.json()["status"] == "archived"
        assert r_arch.json()["archived_at"] is not None

        r_reuse = client.post(
            "/v1/projects",
            json={"workspace_id": "ws-default", "name": "Billing Assistant"},
        )
        assert r_reuse.status_code == 409
        assert r_reuse.json()["error"]["code"] == "project_name_conflict"


def test_archived_project_strictly_readonly_and_disassociation_resumes(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "archive.db"
    chat_model = PromptCapturingChatModel(
        responses=[
            AIMessage(content="Reply while active."),
            AIMessage(content="Reply after disassociation."),
        ]
    )
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        proj_id = client.post(
            "/v1/projects",
            json={"name": "Quarterly Audit", "instructions": "Cite numbers exactly."},
        ).json()["id"]
        conv_id = client.post(
            "/v1/conversations",
            json={"title": "Audit Thread", "project_id": proj_id},
        ).json()["id"]
        standalone_id = client.post(
            "/v1/conversations",
            json={"title": "Standalone Thread"},
        ).json()["id"]

        assert (
            client.post(
                f"/v1/conversations/{conv_id}/messages",
                json={"content": "Hello"},
            ).status_code
            == 200
        )

        # Archive project
        assert client.post(f"/v1/projects/{proj_id}/archive").status_code == 200

        # Mutations & new executions fail with 409 project_archived
        patch_res = client.patch(
            f"/v1/projects/{proj_id}", json={"description": "Cannot edit"}
        )
        assert patch_res.status_code == 409
        assert patch_res.json()["error"]["code"] == "project_archived"

        new_conv_res = client.post(
            "/v1/conversations", json={"project_id": proj_id}
        )
        assert new_conv_res.status_code == 409
        assert new_conv_res.json()["error"]["code"] == "project_archived"

        link_res = client.put(
            f"/v1/conversations/{standalone_id}/project",
            json={"project_id": proj_id},
        )
        assert link_res.status_code == 409
        assert link_res.json()["error"]["code"] == "project_archived"

        msg_res = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Turn while project archived"},
        )
        assert msg_res.status_code == 409
        assert msg_res.json()["error"]["code"] == "project_archived"

        # Existing conversations & messages remain readable
        assert client.get(f"/v1/projects/{proj_id}").status_code == 200
        assert client.get(f"/v1/projects/{proj_id}/conversations").json()["total"] == 1
        msgs_before = client.get(f"/v1/conversations/{conv_id}/messages").json()
        assert msgs_before["total"] == 2

        # Disassociate conversation from archived project -> resumes standalone cleanly
        unlink_res = client.delete(f"/v1/conversations/{conv_id}/project")
        assert unlink_res.status_code == 200
        assert unlink_res.json()["project_id"] is None

        resume_res = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Continue independently"},
        )
        assert resume_res.status_code == 200
        assert resume_res.json()["metadata"]["context"]["project_context_included"] is False
        sys_turn2 = [t for r, t in chat_model.recorded_calls[1] if r == "system"][0]
        assert sys_turn2 == deep_agents_runtime.DEFAULT_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 3. Context injection, isolation, budgeting, and workspace boundary enforcement
# ---------------------------------------------------------------------------


def test_project_context_shared_across_project_conversations_without_history_leak(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_path = tmp_path / "shared_ctx.db"
    chat_model = PromptCapturingChatModel(
        responses=[
            AIMessage(content="Conv A reply 1"),
            AIMessage(content="Conv B reply 1"),
            AIMessage(content="Standalone reply 1"),
        ]
    )
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))

    secret_phrase = "Always answer with codename PINEAPPLE-42."
    shared_fact = "Primary SKU price is 250."

    with caplog.at_level(logging.INFO, logger="harness_lab.api"):
        with TestClient(app) as client:
            ws2_id = client.post(
                "/v1/workspaces", json={"name": "Second WS"}
            ).json()["id"]
            proj_id = client.post(
                "/v1/projects",
                json={
                    "name": "Catalog Helper",
                    "instructions": secret_phrase,
                    "shared_context": shared_fact,
                },
            ).json()["id"]
            proj_ws2 = client.post(
                "/v1/projects",
                json={"workspace_id": ws2_id, "name": "Other WS Project"},
            ).json()["id"]

            conv_a = client.post(
                "/v1/conversations",
                json={"title": "Thread A", "project_id": proj_id},
            ).json()["id"]
            conv_b = client.post(
                "/v1/conversations",
                json={"title": "Thread B", "project_id": proj_id},
            ).json()["id"]
            conv_standalone = client.post(
                "/v1/conversations",
                json={"title": "Standalone"},
            ).json()["id"]

            # Cross-workspace linking blocked at API boundary (409)
            bad_create = client.post(
                "/v1/conversations",
                json={"workspace_id": ws2_id, "project_id": proj_id},
            )
            assert bad_create.status_code == 409
            assert bad_create.json()["error"]["code"] == "cross_workspace_mismatch"

            bad_assign = client.put(
                f"/v1/conversations/{conv_a}/project",
                json={"project_id": proj_ws2},
            )
            assert bad_assign.status_code == 409
            assert bad_assign.json()["error"]["code"] == "cross_workspace_mismatch"

            # Execute Turn on Thread A, Thread B, and Standalone
            res_a = client.post(
                f"/v1/conversations/{conv_a}/messages",
                json={"content": "Private secret from Thread A: ALPHA-999"},
            )
            assert res_a.status_code == 200
            ctx_a = res_a.json()["metadata"]["context"]
            assert ctx_a["workspace_id"] == "ws-default"
            assert ctx_a["project_id"] == proj_id
            assert ctx_a["project_context_included"] is True
            assert ctx_a["project_context_tokens"] > 0

            res_b = client.post(
                f"/v1/conversations/{conv_b}/messages",
                json={"content": "Question in Thread B"},
            )
            assert res_b.status_code == 200

            res_s = client.post(
                f"/v1/conversations/{conv_standalone}/messages",
                json={"content": "Standalone question"},
            )
            assert res_s.status_code == 200
            assert res_s.json()["metadata"]["context"]["project_context_included"] is False
            assert res_s.json()["metadata"]["context"]["project_context_tokens"] == 0

    # Verify exact prompts received by the underlying LLM
    call_a_sys = [t for r, t in chat_model.recorded_calls[0] if r == "system"][0]
    call_b_sys = [t for r, t in chat_model.recorded_calls[1] if r == "system"][0]
    call_b_non_sys = [t for r, t in chat_model.recorded_calls[1] if r != "system"]
    call_s_sys = [t for r, t in chat_model.recorded_calls[2] if r == "system"][0]

    expected_prompt = compose_system_prompt(
        deep_agents_runtime.DEFAULT_SYSTEM_PROMPT,
        project_name="Catalog Helper",
        project_instructions=secret_phrase,
        project_shared_context=shared_fact,
    )
    assert deep_agents_runtime.DEFAULT_SYSTEM_PROMPT in call_a_sys
    assert secret_phrase in call_a_sys and shared_fact in call_a_sys
    assert call_a_sys == expected_prompt
    assert call_b_sys == expected_prompt
    # Thread B must never see Thread A's private message history
    assert not any("ALPHA-999" in text for text in call_b_non_sys)
    # Standalone conversation keeps exact P4 DEFAULT_SYSTEM_PROMPT
    assert call_s_sys == deep_agents_runtime.DEFAULT_SYSTEM_PROMPT

    # Structured logs never expose raw project instructions or shared context text
    assert secret_phrase not in caplog.text
    assert shared_fact not in caplog.text


def test_budgeting_counts_exact_composed_prompt_and_rejects_oversized_project_context(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "budget.db"
    chat_model = PromptCapturingChatModel(responses=[AIMessage(content="Reply 1")])

    # Direct unit verification: exact token delta matches composed prompt
    cm = ContextManager(estimator=TokenEstimator(mode="auto"))
    spec = ModelSpec(
        model_key="local-vllm/qwen2.5-1.5b-awq",
        provider="local_vllm",
        model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        capabilities=frozenset({"chat"}),
        context_window=4096,
        supports_tools=True,
    )
    inst = "Respond concisely using metric units."
    shared = "Warehouse inventory unit price is 250."
    base_assembly = cm.assemble(
        current_input="Hello",
        model_spec=spec,
        system_prompt=deep_agents_runtime.DEFAULT_SYSTEM_PROMPT,
        tool_schema_tokens=2900,
    )
    proj_assembly = cm.assemble(
        current_input="Hello",
        model_spec=spec,
        system_prompt=deep_agents_runtime.DEFAULT_SYSTEM_PROMPT,
        tool_schema_tokens=2900,
        project_id="proj-test",
        project_name="Metrics",
        project_instructions=inst,
        project_shared_context=shared,
    )
    assert proj_assembly.project_context_included is True
    assert proj_assembly.system_prompt_tokens == (
        base_assembly.system_prompt_tokens + proj_assembly.project_context_tokens
    )
    assert proj_assembly.estimated_input_tokens == (
        base_assembly.estimated_input_tokens + proj_assembly.project_context_tokens
    )
    assert proj_assembly.final_messages[0]["content"] == proj_assembly.effective_system_prompt

    # API test: oversized project shared_context cannot silently bypass 4096 context limit
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))
    with TestClient(app) as client:
        small_proj = client.post(
            "/v1/projects",
            json={"name": "Normal Project", "instructions": "Keep brief."},
        ).json()["id"]
        huge_proj = client.post(
            "/v1/projects",
            json={
                "name": "Oversized Project",
                "shared_context": "contextword " * 1500,
            },
        ).json()["id"]

        conv_ok = client.post(
            "/v1/conversations", json={"project_id": small_proj}
        ).json()["id"]
        assert (
            client.post(
                f"/v1/conversations/{conv_ok}/messages", json={"content": "Hi"}
            ).status_code
            == 200
        )

        # Switching conversation to oversized project fails loudly (422) without calling LLM
        assert (
            client.put(
                f"/v1/conversations/{conv_ok}/project",
                json={"project_id": huge_proj},
            ).status_code
            == 200
        )
        r_over = client.post(
            f"/v1/conversations/{conv_ok}/messages",
            json={"content": "Next question"},
        )
        assert r_over.status_code == 422
        assert r_over.json()["error"]["code"] == "context_budget_exceeded"
        assert len(chat_model.recorded_calls) == 1

        # Earlier turn 1 stayed intact; failed turn marked failed
        msgs = client.get(f"/v1/conversations/{conv_ok}/messages").json()["items"]
        assert [(m["sequence_number"], m["status"]) for m in msgs] == [
            (1, "completed"),
            (2, "completed"),
            (3, "failed"),
        ]


# ---------------------------------------------------------------------------
# 4. Persistence across API restart
# ---------------------------------------------------------------------------


def test_workspace_project_and_context_persist_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "restart_p5.db"

    model_1 = PromptCapturingChatModel(responses=[AIMessage(content="Acknowledged 3000.")])
    app_1 = create_app(settings=_make_settings(db_path), gateway=_make_gateway(model_1))
    with TestClient(app_1) as client_1:
        ws_id = client_1.post(
            "/v1/workspaces", json={"name": "Restart WS", "slug": "restart-ws"}
        ).json()["id"]
        proj_id = client_1.post(
            "/v1/projects",
            json={
                "workspace_id": ws_id,
                "name": "Persistent Project",
                "instructions": "Always tag answers with [PROJ-PERSIST].",
                "shared_context": "Baseline discount is 10%.",
            },
        ).json()["id"]
        conv_id = client_1.post(
            "/v1/conversations",
            json={"title": "Restart Session", "project_id": proj_id},
        ).json()["id"]
        r1 = client_1.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Compute 12 * 250."},
        )
        assert r1.status_code == 200

    # Boot fresh app instance on same SQLite database
    model_2 = PromptCapturingChatModel(responses=[AIMessage(content="Updated 5000.")])
    app_2 = create_app(settings=_make_settings(db_path), gateway=_make_gateway(model_2))
    with TestClient(app_2) as client_2:
        ws_get = client_2.get(f"/v1/workspaces/{ws_id}")
        assert ws_get.status_code == 200
        assert ws_get.json()["project_count"] == 1
        assert ws_get.json()["conversation_count"] == 1

        proj_get = client_2.get(f"/v1/projects/{proj_id}")
        assert proj_get.status_code == 200
        assert proj_get.json()["instructions"] == "Always tag answers with [PROJ-PERSIST]."
        assert proj_get.json()["shared_context"] == "Baseline discount is 10%."

        r2 = client_2.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "What if quantity is 20?"},
        )
        assert r2.status_code == 200
        assert r2.json()["history_messages_used"] == 2
        assert r2.json()["metadata"]["context"]["project_id"] == proj_id
        assert r2.json()["metadata"]["context"]["workspace_id"] == ws_id

    sys_turn2 = [t for r, t in model_2.recorded_calls[0] if r == "system"][0]
    assert "[PROJ-PERSIST]" in sys_turn2
    assert "Baseline discount is 10%." in sys_turn2



class BlockingPromptCapturingChatModel(PromptCapturingChatModel):
    """Test double that pauses on call #0 until unblocked, proving snapshot isolation."""

    entered_first_call: Any = None
    release_first_call: Any = None

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        self.entered_first_call = threading.Event()
        self.release_first_call = threading.Event()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        with self._lock:
            is_first = len(self.recorded_calls) == 0
        if is_first:
            self.entered_first_call.set()
            assert self.release_first_call.wait(timeout=5.0)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_inflight_turn_keeps_project_snapshot_while_concurrent_patch_updates_next_turn(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "snapshot_race.db"
    chat_model = BlockingPromptCapturingChatModel(
        responses=[
            AIMessage(content="Reply under V1"),
            AIMessage(content="Reply under V2"),
        ]
    )
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        proj_id = client.post(
            "/v1/projects",
            json={"name": "Snapshot Project", "instructions": "TAG_V1"},
        ).json()["id"]
        conv_id = client.post(
            "/v1/conversations",
            json={"title": "Inflight Test", "project_id": proj_id},
        ).json()["id"]

        turn1_result: dict[str, Any] = {}

        def _run_turn1() -> None:
            resp = client.post(
                f"/v1/conversations/{conv_id}/messages",
                json={"content": "First question"},
            )
            turn1_result["status"] = resp.status_code
            turn1_result["body"] = resp.json()

        t1 = threading.Thread(target=_run_turn1)
        t1.start()
        assert chat_model.entered_first_call.wait(timeout=5.0)

        # Mutate project instructions while Turn 1 inference is in-flight
        patch_resp = client.patch(
            f"/v1/projects/{proj_id}",
            json={"instructions": "TAG_V2"},
        )
        assert patch_resp.status_code == 200

        chat_model.release_first_call.set()
        t1.join(timeout=5.0)
        assert turn1_result["status"] == 200

        turn2_resp = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Second question"},
        )
        assert turn2_resp.status_code == 200

    sys_t1 = [t for r, t in chat_model.recorded_calls[0] if r == "system"][0]
    sys_t2 = [t for r, t in chat_model.recorded_calls[1] if r == "system"][0]
    assert "TAG_V1" in sys_t1 and "TAG_V2" not in sys_t1
    assert "TAG_V2" in sys_t2


def test_migration_detects_fk_violation_and_restores_foreign_keys_pragma(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "broken_fk.db"
    url = f"sqlite:///{db_path.as_posix()}"

    cfg = Config("alembic.ini")
    cfg.set_main_option("script_location", "migrations")
    cfg.attributes["sqlalchemy_url"] = url
    command.upgrade(cfg, "0001_initial_conversations")

    # Insert an orphan message violating conversations.id FK under FK=OFF
    raw_engine = sa.create_engine(url)
    with raw_engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO messages (id, conversation_id, role, content, status, sequence_number, created_at, metadata_json) "
                "VALUES ('msg-orphan', 'conv-does-not-exist', 'user', 'orphan', 'completed', 1, '2026-12-10 00:00:00', '{}')"
            )
        )
    raw_engine.dispose()

    with pytest.raises(RuntimeError, match="foreign_key_check"):
        run_migrations(url)

    # New DB engine connects cleanly and enforces PRAGMA foreign_keys=ON after failed migration
    eng = create_db_engine(url)
    try:
        with eng.connect() as conn:
            assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
    finally:
        eng.dispose()


def test_pagination_and_cross_filters_respect_workspace_boundaries(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "pagination.db"
    chat_model = PromptCapturingChatModel(responses=[])
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        ws2 = client.post("/v1/workspaces", json={"name": "WS Two", "slug": "ws-two"}).json()["id"]
        ws3 = client.post("/v1/workspaces", json={"name": "WS Three", "slug": "ws-three"}).json()["id"]

        # Workspace pagination (ws-default + ws2 + ws3 = 3)
        page_ws = client.get("/v1/workspaces?limit=2&offset=1").json()
        assert page_ws["total"] == 3
        assert len(page_ws["items"]) == 2

        p1 = client.post("/v1/projects", json={"name": "P1"}).json()["id"]
        p2 = client.post("/v1/projects", json={"name": "P2"}).json()["id"]
        client.post("/v1/projects", json={"name": "P3"})
        p_ws2 = client.post(
            "/v1/projects", json={"workspace_id": ws2, "name": "WS2-Only"}
        ).json()["id"]
        assert ws3

        page_proj = client.get("/v1/projects?workspace_id=ws-default&limit=2&offset=1").json()
        assert page_proj["total"] == 3
        assert len(page_proj["items"]) == 2
        assert all(item["workspace_id"] == "ws-default" for item in page_proj["items"])

        for i in range(3):
            client.post("/v1/conversations", json={"title": f"C-{i}", "project_id": p1})
        client.post("/v1/conversations", json={"title": "OtherProj", "project_id": p2})
        client.post("/v1/conversations", json={"title": "OtherWS", "project_id": p_ws2})

        page_proj_convs = client.get(
            f"/v1/projects/{p1}/conversations?limit=2&offset=1"
        ).json()
        assert page_proj_convs["total"] == 3
        assert len(page_proj_convs["items"]) == 2
        assert all(item["project_id"] == p1 for item in page_proj_convs["items"])

        # Cross-filtering workspace_id=ws-default + project_id belonging to ws2 must return 0
        cross_filtered = client.get(
            f"/v1/conversations?workspace_id=ws-default&project_id={p_ws2}"
        ).json()
        assert cross_filtered["total"] == 0
        assert cross_filtered["items"] == []
