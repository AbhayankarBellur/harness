"""SQLAlchemy 2.x ORM models for persistent conversations and messages."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

DEFAULT_WORKSPACE_ID = "ws-default"
DEFAULT_WORKSPACE_SLUG = "default"
DEFAULT_WORKSPACE_NAME = "Default Workspace"


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class WorkspaceStatus(str, Enum):
    """Lifecycle states for a workspace."""

    ACTIVE = "active"
    ARCHIVED = "archived"


class ProjectStatus(str, Enum):
    """Lifecycle states for a project."""

    ACTIVE = "active"
    ARCHIVED = "archived"


class ConversationStatus(str, Enum):
    """Lifecycle states for a conversation."""

    ACTIVE = "active"
    ARCHIVED = "archived"


class MessageStatus(str, Enum):
    """Execution states for a stored message."""

    COMPLETED = "completed"
    FAILED = "failed"


class Base(DeclarativeBase):
    """Declarative base for Harness Lab persistence models."""


class WorkspaceORM(Base):
    """Organisational and data-scoping boundary grouping projects and conversations."""

    __tablename__ = "workspaces"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    slug: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=WorkspaceStatus.ACTIVE.value,
        index=True,
    )
    is_default: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        index=True,
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    projects: Mapped[list[ProjectORM]] = relationship(
        back_populates="workspace",
        cascade="all, delete-orphan",
    )
    conversations: Mapped[list[ConversationORM]] = relationship(
        back_populates="workspace",
        overlaps="project,conversations",
    )


class ProjectORM(Base):
    """Project grouping conversations with persistent instructions and shared context."""

    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("workspaces.id", ondelete="RESTRICT", name="fk_projects_workspace_id"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    instructions: Mapped[str | None] = mapped_column(Text, nullable=True)
    shared_context: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=ProjectStatus.ACTIVE.value,
        index=True,
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    archived_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    workspace: Mapped[WorkspaceORM] = relationship(back_populates="projects")
    conversations: Mapped[list[ConversationORM]] = relationship(
        back_populates="project",
        foreign_keys="[ConversationORM.project_id, ConversationORM.workspace_id]",
        overlaps="workspace,conversations",
    )

    __table_args__ = (
        UniqueConstraint("workspace_id", "id", name="uq_projects_workspace_id"),
        UniqueConstraint("workspace_id", "name", name="uq_projects_workspace_name"),
        Index(
            "ix_projects_workspace_status_updated",
            "workspace_id",
            "status",
            "updated_at",
        ),
    )


class ConversationORM(Base):
    """Persistent multi-turn conversation record."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("workspaces.id", ondelete="RESTRICT", name="fk_conversations_workspace_id"),
        nullable=False,
        default=DEFAULT_WORKSPACE_ID,
        index=True,
    )
    project_id: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
        index=True,
    )
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=ConversationStatus.ACTIVE.value,
        index=True,
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    last_message_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )

    workspace: Mapped[WorkspaceORM] = relationship(
        back_populates="conversations",
        overlaps="project,conversations",
    )
    project: Mapped[ProjectORM | None] = relationship(
        back_populates="conversations",
        foreign_keys="[ConversationORM.project_id, ConversationORM.workspace_id]",
        overlaps="workspace,conversations",
    )
    messages: Mapped[list[MessageORM]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="MessageORM.sequence_number.asc()",
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "workspace_id"],
            ["projects.id", "projects.workspace_id"],
            name="fk_conversations_project_same_workspace",
            ondelete="RESTRICT",
        ),
        Index(
            "ix_conversations_activity",
            "last_message_at",
            "created_at",
        ),
        Index(
            "ix_conversations_workspace_activity",
            "workspace_id",
            "last_message_at",
            "created_at",
        ),
        Index(
            "ix_conversations_project_activity",
            "project_id",
            "last_message_at",
            "created_at",
        ),
    )


class MessageORM(Base):
    """Persistent message belonging to a conversation."""

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=MessageStatus.COMPLETED.value,
    )
    sequence_number: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )

    conversation: Mapped[ConversationORM] = relationship(back_populates="messages")

    __table_args__ = (
        UniqueConstraint(
            "conversation_id",
            "sequence_number",
            name="uq_messages_conversation_sequence",
        ),
        Index(
            "ix_messages_conversation_sequence",
            "conversation_id",
            "sequence_number",
        ),
        Index(
            "ix_messages_conversation_status_sequence",
            "conversation_id",
            "status",
            "sequence_number",
        ),
    )
