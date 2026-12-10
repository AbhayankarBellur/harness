"""Data-access repository and per-conversation locking for persistent conversations."""

from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterator

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, sessionmaker

from gateway import redact_gateway_secrets

from .models import (
    ConversationORM,
    ConversationStatus,
    MessageORM,
    MessageStatus,
    utc_now,
)


class ConversationNotFoundError(LookupError):
    """Raised when a requested conversation ID does not exist."""

    def __init__(self, conversation_id: str) -> None:
        super().__init__(f"Conversation {conversation_id!r} was not found.")
        self.conversation_id = conversation_id


class ConversationArchivedError(RuntimeError):
    """Raised when attempting to append a message to an archived conversation."""

    def __init__(self, conversation_id: str) -> None:
        super().__init__(
            f"Conversation {conversation_id!r} is archived and cannot accept new messages."
        )
        self.conversation_id = conversation_id


class ContextLimitExceededError(ValueError):
    """Raised when completed conversation history exceeds the configured limit."""

    def __init__(self, message_count: int, max_messages: int) -> None:
        super().__init__(
            f"Conversation history has {message_count} completed messages, "
            f"reaching the configured limit of {max_messages} messages."
        )
        self.message_count = message_count
        self.max_messages = max_messages


def _sanitize_metadata(value: Any) -> Any:
    if isinstance(value, str):
        return redact_gateway_secrets(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_metadata(v) for v in value]
    return value


@dataclass(frozen=True)
class ConversationDTO:
    """Storage-agnostic representation of a conversation."""

    id: str
    title: str | None
    status: str
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime | None
    metadata: dict[str, Any] = field(default_factory=dict)
    message_count: int = 0
    completed_message_count: int = 0


@dataclass(frozen=True)
class MessageDTO:
    """Storage-agnostic representation of a stored message."""

    id: str
    conversation_id: str
    role: str
    content: str
    status: str
    sequence_number: int
    created_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


def _to_conversation_dto(
    row: ConversationORM,
    *,
    message_count: int = 0,
    completed_message_count: int = 0,
) -> ConversationDTO:
    return ConversationDTO(
        id=row.id,
        title=row.title,
        status=row.status,
        created_at=row.created_at,
        updated_at=row.updated_at,
        last_message_at=row.last_message_at,
        metadata=dict(row.metadata_json or {}),
        message_count=message_count,
        completed_message_count=completed_message_count,
    )


def _to_message_dto(row: MessageORM) -> MessageDTO:
    return MessageDTO(
        id=row.id,
        conversation_id=row.conversation_id,
        role=row.role,
        content=row.content,
        status=row.status,
        sequence_number=row.sequence_number,
        created_at=row.created_at,
        metadata=dict(row.metadata_json or {}),
    )


class ConversationLockManager:
    """In-process per-conversation lock manager preventing concurrent turn races."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    @contextmanager
    def acquire(self, conversation_id: str) -> Iterator[None]:
        with self._guard:
            lock = self._locks.setdefault(conversation_id, threading.Lock())
        lock.acquire()
        try:
            yield
        finally:
            lock.release()


class ConversationRepository:
    """SQLAlchemy 2.x repository encapsulating conversation and message persistence."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def create_conversation(
        self,
        *,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationDTO:
        now = utc_now()
        conv = ConversationORM(
            id=f"conv-{uuid.uuid4().hex[:12]}",
            title=title.strip() if title else None,
            status=ConversationStatus.ACTIVE.value,
            metadata_json=_sanitize_metadata(metadata or {}),
            created_at=now,
            updated_at=now,
            last_message_at=None,
        )
        with self.session_factory() as session, session.begin():
            session.add(conv)
        return _to_conversation_dto(conv, message_count=0, completed_message_count=0)

    def get_conversation(self, conversation_id: str) -> ConversationDTO | None:
        with self.session_factory() as session:
            conv = session.get(ConversationORM, conversation_id)
            if conv is None:
                return None
            total_cnt, completed_cnt = session.execute(
                select(
                    func.count(MessageORM.id),
                    func.coalesce(
                        func.sum(
                            case(
                                (MessageORM.status == MessageStatus.COMPLETED.value, 1),
                                else_=0,
                            )
                        ),
                        0,
                    ),
                ).where(MessageORM.conversation_id == conversation_id)
            ).one()
            return _to_conversation_dto(
                conv,
                message_count=int(total_cnt or 0),
                completed_message_count=int(completed_cnt or 0),
            )

    def list_conversations(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
    ) -> tuple[list[ConversationDTO], int]:
        with self.session_factory() as session:
            count_stmt = select(func.count(ConversationORM.id))
            if status is not None:
                count_stmt = count_stmt.where(ConversationORM.status == status)
            total = int(session.execute(count_stmt).scalar_one() or 0)

            msg_counts = (
                select(
                    MessageORM.conversation_id.label("conv_id"),
                    func.count(MessageORM.id).label("total_msgs"),
                    func.coalesce(
                        func.sum(
                            case(
                                (MessageORM.status == MessageStatus.COMPLETED.value, 1),
                                else_=0,
                            )
                        ),
                        0,
                    ).label("completed_msgs"),
                )
                .group_by(MessageORM.conversation_id)
                .subquery()
            )

            stmt = (
                select(
                    ConversationORM,
                    func.coalesce(msg_counts.c.total_msgs, 0),
                    func.coalesce(msg_counts.c.completed_msgs, 0),
                )
                .outerjoin(msg_counts, ConversationORM.id == msg_counts.c.conv_id)
                .order_by(
                    func.coalesce(
                        ConversationORM.last_message_at,
                        ConversationORM.created_at,
                    ).desc(),
                    ConversationORM.created_at.desc(),
                    ConversationORM.id.asc(),
                )
                .limit(limit)
                .offset(offset)
            )
            if status is not None:
                stmt = stmt.where(ConversationORM.status == status)

            rows = session.execute(stmt).all()
            items = [
                _to_conversation_dto(
                    conv,
                    message_count=int(total_msgs or 0),
                    completed_message_count=int(completed_msgs or 0),
                )
                for conv, total_msgs, completed_msgs in rows
            ]
            return items, total

    def archive_conversation(self, conversation_id: str) -> ConversationDTO:
        with self.session_factory() as session, session.begin():
            conv = session.get(ConversationORM, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(conversation_id)
            conv.status = ConversationStatus.ARCHIVED.value
            conv.updated_at = utc_now()
        updated = self.get_conversation(conversation_id)
        assert updated is not None
        return updated

    def list_messages(
        self,
        conversation_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
    ) -> tuple[list[MessageDTO], int]:
        with self.session_factory() as session:
            conv = session.get(ConversationORM, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(conversation_id)

            count_stmt = select(func.count(MessageORM.id)).where(
                MessageORM.conversation_id == conversation_id
            )
            stmt = (
                select(MessageORM)
                .where(MessageORM.conversation_id == conversation_id)
                .order_by(MessageORM.sequence_number.asc())
                .limit(limit)
                .offset(offset)
            )
            if status is not None:
                count_stmt = count_stmt.where(MessageORM.status == status)
                stmt = stmt.where(MessageORM.status == status)

            total = int(session.execute(count_stmt).scalar_one() or 0)
            rows = session.execute(stmt).scalars().all()
            return [_to_message_dto(row) for row in rows], total

    def begin_user_turn(
        self,
        conversation_id: str,
        *,
        content: str,
        metadata: dict[str, Any] | None = None,
        max_history_messages: int | None = None,
    ) -> tuple[MessageDTO, list[MessageDTO]]:
        """Validate active conversation, load completed history, and persist incoming user message."""
        with self.session_factory() as session, session.begin():
            conv = session.get(ConversationORM, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(conversation_id)
            if conv.status != ConversationStatus.ACTIVE.value:
                raise ConversationArchivedError(conversation_id)

            history_rows = (
                session.execute(
                    select(MessageORM)
                    .where(
                        MessageORM.conversation_id == conversation_id,
                        MessageORM.status == MessageStatus.COMPLETED.value,
                    )
                    .order_by(MessageORM.sequence_number.asc())
                )
                .scalars()
                .all()
            )
            if (
                max_history_messages is not None
                and len(history_rows) >= max_history_messages
            ):
                raise ContextLimitExceededError(
                    len(history_rows), max_history_messages
                )

            max_seq = session.execute(
                select(func.coalesce(func.max(MessageORM.sequence_number), 0)).where(
                    MessageORM.conversation_id == conversation_id
                )
            ).scalar_one()
            next_seq = int(max_seq or 0) + 1
            now = utc_now()

            # Stored initially as 'failed' so any unexpected crash before completion
            # never pollutes future completed context; promoted to 'completed' on success.
            user_msg = MessageORM(
                id=f"msg-{uuid.uuid4().hex[:12]}",
                conversation_id=conversation_id,
                role="user",
                content=redact_gateway_secrets(content),
                status=MessageStatus.FAILED.value,
                sequence_number=next_seq,
                created_at=now,
                metadata_json=_sanitize_metadata(metadata or {}),
            )
            session.add(user_msg)
            conv.updated_at = now
            conv.last_message_at = now

            history_dtos = [_to_message_dto(row) for row in history_rows]

        return _to_message_dto(user_msg), history_dtos

    def complete_user_turn(
        self,
        conversation_id: str,
        *,
        user_message_id: str,
        assistant_content: str,
        assistant_metadata: dict[str, Any] | None = None,
    ) -> tuple[MessageDTO, MessageDTO]:
        """Atomically mark user message completed and persist assistant response."""
        with self.session_factory() as session, session.begin():
            conv = session.get(ConversationORM, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(conversation_id)
            user_msg = session.get(MessageORM, user_message_id)
            if user_msg is None or user_msg.conversation_id != conversation_id:
                raise LookupError(
                    f"Message {user_message_id!r} not found in conversation {conversation_id!r}."
                )

            max_seq = session.execute(
                select(func.coalesce(func.max(MessageORM.sequence_number), 0)).where(
                    MessageORM.conversation_id == conversation_id
                )
            ).scalar_one()
            next_seq = int(max_seq or 0) + 1
            now = utc_now()

            user_msg.status = MessageStatus.COMPLETED.value
            assistant_msg = MessageORM(
                id=f"msg-{uuid.uuid4().hex[:12]}",
                conversation_id=conversation_id,
                role="assistant",
                content=redact_gateway_secrets(assistant_content),
                status=MessageStatus.COMPLETED.value,
                sequence_number=next_seq,
                created_at=now,
                metadata_json=_sanitize_metadata(assistant_metadata or {}),
            )
            session.add(assistant_msg)
            conv.updated_at = now
            conv.last_message_at = now

        return _to_message_dto(user_msg), _to_message_dto(assistant_msg)

    def fail_user_turn(
        self,
        conversation_id: str,
        *,
        user_message_id: str,
        error_code: str,
        error_category: str,
        error_message: str,
    ) -> MessageDTO:
        """Preserve the failed user message with error metadata and no assistant reply."""
        with self.session_factory() as session, session.begin():
            conv = session.get(ConversationORM, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(conversation_id)
            user_msg = session.get(MessageORM, user_message_id)
            if user_msg is None or user_msg.conversation_id != conversation_id:
                raise LookupError(
                    f"Message {user_message_id!r} not found in conversation {conversation_id!r}."
                )

            now = utc_now()
            user_msg.status = MessageStatus.FAILED.value
            updated_meta = dict(user_msg.metadata_json or {})
            updated_meta["execution_error"] = {
                "code": error_code,
                "category": error_category,
                "message": redact_gateway_secrets(error_message),
            }
            user_msg.metadata_json = updated_meta
            conv.updated_at = now

        return _to_message_dto(user_msg)
