"""Offline unit and integration tests for P3 persistent conversation management."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from api import APISettings, create_app
from db import (
    ConversationRepository,
    MessageORM,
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


class HistoryCapturingChatModel(BaseChatModel):
    """Fake BaseChatModel recording exact message sequences received on each call."""

    responses: list[AIMessage] = []
    errors_by_call: dict[int, Any] = {}
    delay_seconds: float = 0.0
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    recorded_histories: list[list[tuple[str, str]]] = []
    _cursor: int = 0
    _call_index: int = 0
    _lock: Any = None

    def model_post_init(self, __context: Any) -> None:
        self._lock = threading.Lock()

    @property
    def _llm_type(self) -> str:
        return "history-capturing-chat-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> HistoryCapturingChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        with self._lock:
            snapshot = [(m.type, str(m.content)) for m in messages]
            self.recorded_histories.append(snapshot)
            call_idx = self._call_index
            self._call_index += 1
            if call_idx in self.errors_by_call:
                raise self.errors_by_call[call_idx]
            if self._cursor >= len(self.responses):
                raise IndexError("HistoryCapturingChatModel ran out of responses.")
            item = self.responses[self._cursor]
            self._cursor += 1
        return ChatResult(generations=[ChatGeneration(message=item)])


class MockConversationProvider(BaseModelProvider):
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


def _make_gateway(chat_model: BaseChatModel) -> ModelGateway:
    registry = ModelRegistry(
        [
            ModelSpec(
                model_key="local-vllm/qwen2.5-1.5b-awq",
                provider="local_vllm",
                model_id="Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                capabilities=frozenset({"chat", "tool_calling", "calculation", "fast"}),
                context_window=4096,
                supports_tools=True,
                tool_calling_status=ToolCallingStatus.VERIFIED,
                pricing=ModelPricing(0.0, 0.0),
            )
        ]
    )
    providers = ProviderRegistry([MockConversationProvider(chat_model)])
    return ModelGateway(registry=registry, providers=providers)


def _make_settings(db_path: Path, **overrides: Any) -> APISettings:
    return APISettings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        db_auto_migrate=True,
        **overrides,
    )


# ---------------------------------------------------------------------------
# 1. Alembic migrations, SQLite foreign keys, & repository transactions
# ---------------------------------------------------------------------------


def test_alembic_migrations_and_foreign_key_enforcement(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'migrations.db').as_posix()}"
    run_migrations(db_url)
    engine = create_db_engine(db_url)
    try:
        with engine.connect() as conn:
            fk_enabled = conn.execute(text("PRAGMA foreign_keys")).scalar_one()
            assert fk_enabled == 1

        session_factory = create_session_factory(engine)
        with pytest.raises(IntegrityError):
            with session_factory() as session, session.begin():
                session.add(
                    MessageORM(
                        id="msg-orphan",
                        conversation_id="conv-does-not-exist",
                        role="user",
                        content="orphan",
                        status="completed",
                        sequence_number=1,
                    )
                )
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# 2. Conversation creation, listing, pagination, retrieval, & 404s
# ---------------------------------------------------------------------------


def test_conversation_crud_listing_pagination_and_404(tmp_path: Path) -> None:
    db_path = tmp_path / "conv_crud.db"
    chat_model = HistoryCapturingChatModel(
        responses=[
            AIMessage(content="Reply in conv 1."),
        ]
    )
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        c1 = client.post(
            "/v1/conversations",
            json={"title": "First Session", "metadata": {"env": "test"}},
        )
        c2 = client.post("/v1/conversations", json={"title": "Second Session"})
        c3 = client.post("/v1/conversations", json={})

        assert c1.status_code == 201
        assert c2.status_code == 201
        assert c3.status_code == 201
        id1, id2, id3 = c1.json()["id"], c2.json()["id"], c3.json()["id"]
        assert c1.json()["status"] == "active"

        # Activity in c1 moves c1 to the top of GET /v1/conversations
        turn = client.post(
            f"/v1/conversations/{id1}/messages",
            json={"content": "Hello first"},
        )
        assert turn.status_code == 200

        page1 = client.get("/v1/conversations?limit=2&offset=0")
        page2 = client.get("/v1/conversations?limit=2&offset=2")
        assert page1.status_code == 200
        assert page1.json()["total"] == 3
        assert len(page1.json()["items"]) == 2
        assert page1.json()["items"][0]["id"] == id1
        assert page1.json()["items"][0]["message_count"] == 2
        assert "messages" not in page1.json()["items"][0]
        assert len(page2.json()["items"]) == 1
        assert {id1, id2, id3} == {
            item["id"] for item in page1.json()["items"] + page2.json()["items"]
        }

        detail = client.get(f"/v1/conversations/{id1}")
        assert detail.status_code == 200
        assert detail.json()["message_count"] == 2
        assert detail.json()["completed_message_count"] == 2
        assert detail.json()["last_message_at"] is not None

        assert client.get("/v1/conversations/conv-unknown").status_code == 404
        assert client.get("/v1/conversations/conv-unknown/messages").status_code == 404
        assert (
            client.post(
                "/v1/conversations/conv-unknown/messages",
                json={"content": "hi"},
            ).status_code
            == 404
        )


# ---------------------------------------------------------------------------
# 3. Multi-turn context reconstruction, ordering, tool calls, & isolation
# ---------------------------------------------------------------------------


def test_multiturn_context_reconstruction_and_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "multiturn.db"
    chat_model = HistoryCapturingChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "calculate_total",
                        "args": {"unit_price": 250, "quantity": 12},
                    }
                ],
            ),
            AIMessage(content="The total for 12 items at 250 each is 3000."),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "calculate_total",
                        "args": {"unit_price": 250, "quantity": 20},
                    }
                ],
            ),
            AIMessage(content="With quantity 20 at 250 each, the total becomes 5000."),
            AIMessage(content="Isolated conversation B response."),
        ]
    )
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        conv_a = client.post("/v1/conversations", json={"title": "Conv A"}).json()["id"]
        conv_b = client.post("/v1/conversations", json={"title": "Conv B"}).json()["id"]

        r1 = client.post(
            f"/v1/conversations/{conv_a}/messages",
            json={
                "content": "Calculate the cost of 12 items at 250 each.",
                "requires_tools": True,
            },
        )
        assert r1.status_code == 200
        assert r1.json()["history_messages_used"] == 0
        assert "3000" in r1.json()["output"]
        assert r1.json()["metadata"]["tool_invoked"] is True

        r2 = client.post(
            f"/v1/conversations/{conv_a}/messages",
            json={
                "content": "What if the quantity becomes 20?",
                "requires_tools": True,
            },
        )
        assert r2.status_code == 200
        assert r2.json()["history_messages_used"] == 2
        assert "5000" in r2.json()["output"]
        assert r2.json()["metadata"]["tool_invoked"] is True

        # Separate conversation B must NOT see Conv A's messages
        rb = client.post(
            f"/v1/conversations/{conv_b}/messages",
            json={"content": "Unrelated question"},
        )
        assert rb.status_code == 200
        assert rb.json()["history_messages_used"] == 0

        # Verify exact message sequence sent to model on Conv A Turn 2 (index 2)
        turn2_input = chat_model.recorded_histories[2]
        human_and_ai = [(role, text) for role, text in turn2_input if role in ("human", "ai")]
        assert human_and_ai == [
            ("human", "Calculate the cost of 12 items at 250 each."),
            ("ai", "The total for 12 items at 250 each is 3000."),
            ("human", "What if the quantity becomes 20?"),
        ]
        # Verify Conv B did not inherit Conv A context (index 4)
        conv_b_input = chat_model.recorded_histories[4]
        conv_b_msgs = [(role, text) for role, text in conv_b_input if role in ("human", "ai")]
        assert conv_b_msgs == [("human", "Unrelated question")]

        # Verify paginated chronological message retrieval
        m_page1 = client.get(f"/v1/conversations/{conv_a}/messages?limit=2&offset=0").json()
        m_page2 = client.get(f"/v1/conversations/{conv_a}/messages?limit=2&offset=2").json()
        assert m_page1["total"] == 4
        combined = m_page1["items"] + m_page2["items"]
        assert [m["sequence_number"] for m in combined] == [1, 2, 3, 4]
        assert [m["role"] for m in combined] == ["user", "assistant", "user", "assistant"]


# ---------------------------------------------------------------------------
# 4. Archived conversations, context limit, & failure preservation
# ---------------------------------------------------------------------------


def test_archived_conversation_and_context_limit_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "limits.db"
    chat_model = HistoryCapturingChatModel(
        responses=[AIMessage(content="First answer.")]
    )
    settings = _make_settings(db_path, max_history_messages=2)
    app = create_app(settings=settings, gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        conv_id = client.post("/v1/conversations", json={"title": "Limited"}).json()["id"]
        assert (
            client.post(
                f"/v1/conversations/{conv_id}/messages",
                json={"content": "Turn 1"},
            ).status_code
            == 200
        )

        # Now completed history has 2 messages == max_history_messages -> Turn 2 rejected with 422
        over = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Turn 2 over limit"},
        )
        assert over.status_code == 422
        assert over.json()["error"]["code"] == "context_limit_exceeded"

        # Archive conversation -> 409 Conflict on new messages
        conv_2 = client.post("/v1/conversations", json={"title": "To Archive"}).json()["id"]
        repo: ConversationRepository = app.state.service.repository
        repo.archive_conversation(conv_2)

        archived_res = client.post(
            f"/v1/conversations/{conv_2}/messages",
            json={"content": "Should fail"},
        )
        assert archived_res.status_code == 409
        assert archived_res.json()["error"]["code"] == "conversation_archived"


def test_failed_execution_preserves_earlier_history_and_excludes_failed_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-or-secret-db-never-store"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    db_path = tmp_path / "failure_handling.db"
    req = httpx.Request("POST", "http://localhost:8000/v1/chat/completions")
    rate_limit_error = openai.RateLimitError(
        f"Rate limit hit for key {secret}",
        response=httpx.Response(429, request=req),
        body=None,
    )
    chat_model = HistoryCapturingChatModel(
        responses=[
            AIMessage(content="Turn 1 succeeded: 3000."),
            AIMessage(content="Turn 3 succeeded using Turn 1 context."),
        ],
        errors_by_call={1: rate_limit_error},
    )
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        conv_id = client.post("/v1/conversations", json={"title": "Failure Test"}).json()["id"]

        ok1 = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Turn 1"},
        )
        assert ok1.status_code == 200

        fail2 = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Turn 2 fails"},
        )
        assert fail2.status_code == 429
        assert secret not in fail2.text

        # Turn 3 must still succeed and must NOT include failed Turn 2 in history
        ok3 = client.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Turn 3"},
        )
        assert ok3.status_code == 200
        assert ok3.json()["history_messages_used"] == 2

        turn3_input = [
            (r, t) for r, t in chat_model.recorded_histories[2] if r in ("human", "ai")
        ]
        assert turn3_input == [
            ("human", "Turn 1"),
            ("ai", "Turn 1 succeeded: 3000."),
            ("human", "Turn 3"),
        ]

        msgs = client.get(f"/v1/conversations/{conv_id}/messages").json()["items"]
        assert [(m["sequence_number"], m["role"], m["status"]) for m in msgs] == [
            (1, "user", "completed"),
            (2, "assistant", "completed"),
            (3, "user", "failed"),
            (4, "user", "completed"),
            (5, "assistant", "completed"),
        ]
        assert secret not in str(msgs[2])
        assert msgs[2]["metadata"]["execution_error"]["code"] == "provider_rate_limited"


# ---------------------------------------------------------------------------
# 5. Concurrent requests to same conversation & persistence across restarts
# ---------------------------------------------------------------------------


def test_concurrent_requests_same_conversation_serialize_cleanly(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrency.db"
    chat_model = HistoryCapturingChatModel(
        delay_seconds=0.08,
        responses=[
            AIMessage(content="First concurrent reply"),
            AIMessage(content="Second concurrent reply"),
        ],
    )
    app = create_app(settings=_make_settings(db_path), gateway=_make_gateway(chat_model))

    with TestClient(app) as client:
        conv_id = client.post("/v1/conversations", json={"title": "Concurrent"}).json()["id"]

        def _send(text_prompt: str) -> tuple[int, dict[str, Any]]:
            r = client.post(
                f"/v1/conversations/{conv_id}/messages",
                json={"content": text_prompt},
            )
            return r.status_code, r.json()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_send, "Prompt A")
            f2 = pool.submit(_send, "Prompt B")
            res1, res2 = f1.result(), f2.result()

        assert res1[0] == 200 and res2[0] == 200
        # One turn saw 0 prior history; the second saw 2 prior messages!
        assert sorted([res1[1]["history_messages_used"], res2[1]["history_messages_used"]]) == [0, 2]

        msgs = client.get(f"/v1/conversations/{conv_id}/messages").json()["items"]
        assert [m["sequence_number"] for m in msgs] == [1, 2, 3, 4]
        assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]


def test_conversation_persists_across_api_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "restart_persist.db"

    # Boot 1: create conversation and run Turn 1
    model_1 = HistoryCapturingChatModel(
        responses=[AIMessage(content="Remembered total is 3000.")]
    )
    app_1 = create_app(settings=_make_settings(db_path), gateway=_make_gateway(model_1))
    with TestClient(app_1) as client_1:
        conv_id = client_1.post(
            "/v1/conversations", json={"title": "Survives Restart"}
        ).json()["id"]
        r1 = client_1.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "Calculate 12 * 250."},
        )
        assert r1.status_code == 200

    # Boot 2: fresh FastAPI app & repository against same SQLite DB
    model_2 = HistoryCapturingChatModel(
        responses=[AIMessage(content="Updated quantity 20 gives 5000.")]
    )
    app_2 = create_app(settings=_make_settings(db_path), gateway=_make_gateway(model_2))
    with TestClient(app_2) as client_2:
        conv_get = client_2.get(f"/v1/conversations/{conv_id}")
        assert conv_get.status_code == 200
        assert conv_get.json()["message_count"] == 2

        r2 = client_2.post(
            f"/v1/conversations/{conv_id}/messages",
            json={"content": "What if the quantity becomes 20?"},
        )
        assert r2.status_code == 200
        assert r2.json()["history_messages_used"] == 2

        msgs = client_2.get(f"/v1/conversations/{conv_id}/messages").json()["items"]
        assert len(msgs) == 4
        assert [(m["role"], m["content"]) for m in msgs] == [
            ("user", "Calculate 12 * 250."),
            ("assistant", "Remembered total is 3000."),
            ("user", "What if the quantity becomes 20?"),
            ("assistant", "Updated quantity 20 gives 5000."),
        ]
