"""SQLAlchemy 2.x ORM models for persistent conversations and messages."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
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


class MemoryCategory(str, Enum):
    """Supported persistent memory taxonomy categories."""

    DURABLE_FACT = "durable_fact"
    USER_PREFERENCE = "user_preference"
    DECISION = "decision"
    GOAL_PROJECT = "goal_project"
    TECHNICAL_KNOWLEDGE = "technical_knowledge"
    WORKFLOW_STATE = "workflow_state"


class MemoryScope(str, Enum):
    """Hierarchical scope boundaries for persistent memory."""

    GLOBAL = "global"
    WORKSPACE = "workspace"
    PROJECT = "project"
    CONVERSATION = "conversation"


class MemoryStatus(str, Enum):
    """Lifecycle states of a persistent memory record."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DELETED = "deleted"


class MemorySourceType(str, Enum):
    """Origin classification for stored memories."""

    DETERMINISTIC = "deterministic"
    MODEL_EXTRACTED = "model_extracted"
    MANUAL = "manual"


class DocumentScope(str, Enum):
    """Hierarchical scope boundaries for ingested external knowledge documents."""

    GLOBAL = "global"
    WORKSPACE = "workspace"
    PROJECT = "project"
    CONVERSATION = "conversation"


class DocumentSourceType(str, Enum):
    """Normalized source formats handled by P7 document parsers."""

    TEXT = "text"
    MARKDOWN = "markdown"
    JSON = "json"
    CSV = "csv"
    HTML = "html"
    CODE = "code"
    PDF = "pdf"
    DOCX = "docx"


class DocumentStatus(str, Enum):
    """Lifecycle states of an ingested knowledge document."""

    ACTIVE = "active"
    INDEXING = "indexing"
    FAILED = "failed"
    DELETED = "deleted"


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


class MemoryORM(Base):
    """Persistent knowledge extracted or curated across conversations."""

    __tablename__ = "memories"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    scope: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    workspace_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("workspaces.id", ondelete="RESTRICT", name="fk_memories_workspace_id"),
        nullable=True,
        index=True,
    )
    project_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    conversation_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="SET NULL", name="fk_memories_conversation_id"),
        nullable=True,
        index=True,
    )
    # Reserved for future user-level isolation once authentication exists (unused in P6).
    owner_user_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    canonical_key: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.8)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=MemoryStatus.ACTIVE.value,
        index=True,
    )
    superseded_by_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("memories.id", ondelete="SET NULL", name="fk_memories_superseded_by"),
        nullable=True,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    source_type: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=MemorySourceType.DETERMINISTIC.value,
    )
    source_conversation_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="SET NULL", name="fk_memories_source_conv"),
        nullable=True,
        index=True,
    )
    source_message_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("messages.id", ondelete="SET NULL", name="fk_memories_source_msg"),
        nullable=True,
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
    last_accessed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    versions: Mapped[list[MemoryVersionORM]] = relationship(
        back_populates="memory",
        cascade="all, delete-orphan",
        order_by="MemoryVersionORM.version.asc()",
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "workspace_id"],
            ["projects.id", "projects.workspace_id"],
            name="fk_memories_project_same_workspace",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "(scope = 'global' AND workspace_id IS NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'workspace' AND workspace_id IS NOT NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'project' AND workspace_id IS NOT NULL AND project_id IS NOT NULL AND conversation_id IS NULL) OR "
            "(scope = 'conversation' AND workspace_id IS NOT NULL AND conversation_id IS NOT NULL)",
            name="ck_memories_scope_targets",
        ),
        Index(
            "ix_memories_retrieval",
            "status",
            "scope",
            "workspace_id",
            "project_id",
            "conversation_id",
            "expires_at",
        ),
        Index(
            "ix_memories_canonical_active",
            "scope",
            "workspace_id",
            "project_id",
            "conversation_id",
            "canonical_key",
            "status",
        ),
    )


class MemoryVersionORM(Base):
    """Immutable provenance & revision history record for a persistent memory."""

    __tablename__ = "memory_versions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    memory_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("memories.id", ondelete="CASCADE", name="fk_memory_versions_memory_id"),
        nullable=False,
        index=True,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    change_reason: Mapped[str] = mapped_column(String(64), nullable=False)
    source_conversation_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="SET NULL", name="fk_memory_versions_source_conv"),
        nullable=True,
    )
    source_message_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("messages.id", ondelete="SET NULL", name="fk_memory_versions_source_msg"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    memory: Mapped[MemoryORM] = relationship(back_populates="versions")

    __table_args__ = (
        UniqueConstraint(
            "memory_id",
            "version",
            name="uq_memory_versions_memory_version",
        ),
    )


class MemoryExtractionRunORM(Base):
    """Idempotency ledger for post-turn memory extraction executions."""

    __tablename__ = "memory_extraction_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="CASCADE", name="fk_mem_ext_runs_conv"),
        nullable=False,
        index=True,
    )
    user_message_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("messages.id", ondelete="SET NULL", name="fk_mem_ext_runs_user_msg"),
        nullable=True,
    )
    assistant_message_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("messages.id", ondelete="SET NULL", name="fk_mem_ext_runs_asst_msg"),
        nullable=True,
        index=True,
    )
    extractor_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    memories_created: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    memories_updated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    memories_superseded: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    memories_deduplicated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    __table_args__ = (
        UniqueConstraint(
            "assistant_message_id",
            "extractor_mode",
            name="uq_memory_extraction_runs_msg_mode",
        ),
    )


class KnowledgeDocumentORM(Base):
    """Scoped external document registered in P7 Retrieval Infrastructure."""

    __tablename__ = "knowledge_documents"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    scope: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    workspace_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("workspaces.id", ondelete="RESTRICT", name="fk_docs_workspace_id"),
        nullable=True,
        index=True,
    )
    project_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    conversation_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="SET NULL", name="fk_docs_conversation_id"),
        nullable=True,
        index=True,
    )
    scope_key_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    external_source_key: Mapped[str | None] = mapped_column(
        String(255), nullable=True, index=True
    )
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    source_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    mime_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    active_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=DocumentStatus.ACTIVE.value,
        index=True,
    )
    tags_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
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
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    chunks: Mapped[list[DocumentChunkORM]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentChunkORM.chunk_index.asc()",
    )
    ingestion_runs: Mapped[list[RetrievalIngestionRunORM]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="RetrievalIngestionRunORM.created_at.desc()",
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "workspace_id"],
            ["projects.id", "projects.workspace_id"],
            name="fk_docs_project_same_workspace",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "(scope = 'global' AND workspace_id IS NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'workspace' AND workspace_id IS NOT NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'project' AND workspace_id IS NOT NULL AND project_id IS NOT NULL AND conversation_id IS NULL) OR "
            "(scope = 'conversation' AND workspace_id IS NOT NULL AND conversation_id IS NOT NULL)",
            name="ck_knowledge_documents_scope_targets",
        ),
        Index(
            "ix_docs_scope_lookup",
            "status",
            "scope",
            "workspace_id",
            "project_id",
            "conversation_id",
        ),
        Index(
            "ix_docs_idempotent_key",
            "scope_key_hash",
            "external_source_key",
        ),
        Index(
            "ix_docs_idempotent_hash",
            "scope_key_hash",
            "content_hash",
        ),
    )


class DocumentChunkORM(Base):
    """Structure-aware chunk with page, section, and byte/character offset provenance."""

    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("knowledge_documents.id", ondelete="CASCADE", name="fk_chunks_document_id"),
        nullable=False,
        index=True,
    )
    scope: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    workspace_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("workspaces.id", ondelete="RESTRICT", name="fk_chunks_workspace_id"),
        nullable=True,
        index=True,
    )
    project_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    conversation_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("conversations.id", ondelete="SET NULL", name="fk_chunks_conversation_id"),
        nullable=True,
        index=True,
    )
    document_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    tags_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    document: Mapped[KnowledgeDocumentORM] = relationship(back_populates="chunks")
    embeddings: Mapped[list[ChunkEmbeddingORM]] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "workspace_id"],
            ["projects.id", "projects.workspace_id"],
            name="fk_chunks_project_same_workspace",
            ondelete="RESTRICT",
        ),
        CheckConstraint(
            "(scope = 'global' AND workspace_id IS NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'workspace' AND workspace_id IS NOT NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'project' AND workspace_id IS NOT NULL AND project_id IS NOT NULL AND conversation_id IS NULL) OR "
            "(scope = 'conversation' AND workspace_id IS NOT NULL AND conversation_id IS NOT NULL)",
            name="ck_document_chunks_scope_targets",
        ),
        UniqueConstraint(
            "document_id",
            "document_version",
            "chunk_index",
            name="uq_chunks_doc_ver_idx",
        ),
        Index(
            "ix_chunks_doc_active_idx",
            "document_id",
            "is_active",
            "chunk_index",
        ),
        Index(
            "ix_chunks_scope_active",
            "is_active",
            "scope",
            "workspace_id",
            "project_id",
            "conversation_id",
        ),
    )


class ChunkEmbeddingORM(Base):
    """Packed float32 vector embedding per chunk & embedding model key."""

    __tablename__ = "chunk_embeddings"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    chunk_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("document_chunks.id", ondelete="CASCADE", name="fk_chunk_embeddings_chunk_id"),
        nullable=False,
        index=True,
    )
    embedding_model_key: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    vector_norm: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    vector_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    chunk: Mapped[DocumentChunkORM] = relationship(back_populates="embeddings")

    __table_args__ = (
        UniqueConstraint(
            "chunk_id",
            "embedding_model_key",
            name="uq_chunk_embeddings_chunk_model",
        ),
    )


class RetrievalIngestionRunORM(Base):
    """Audit ledger of document ingestion and re-indexing operations."""

    __tablename__ = "retrieval_ingestion_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("knowledge_documents.id", ondelete="CASCADE", name="fk_retrieval_runs_document_id"),
        nullable=False,
        index=True,
    )
    document_version: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_model_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    chunks_written: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embeddings_written: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    document: Mapped[KnowledgeDocumentORM] = relationship(back_populates="ingestion_runs")
