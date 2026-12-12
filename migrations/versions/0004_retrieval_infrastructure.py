"""Add P7 retrieval tables: knowledge_documents, document_chunks, chunk_embeddings, retrieval_ingestion_runs, and SQLite FTS5.

Revision ID: 0004_retrieval_infrastructure
Revises: 0003_persistent_memory
Create Date: 2026-12-12
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_retrieval_infrastructure"
down_revision: str | Sequence[str] | None = "0003_persistent_memory"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "knowledge_documents",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("scope", sa.String(length=32), nullable=False),
        sa.Column("workspace_id", sa.String(length=64), nullable=True),
        sa.Column("project_id", sa.String(length=64), nullable=True),
        sa.Column("conversation_id", sa.String(length=64), nullable=True),
        sa.Column("scope_key_hash", sa.String(length=64), nullable=False),
        sa.Column("external_source_key", sa.String(length=255), nullable=True),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("source_uri", sa.Text(), nullable=True),
        sa.Column("mime_type", sa.String(length=128), nullable=True),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("active_version", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("tags_json", sa.JSON(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_docs_workspace_id",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["project_id", "workspace_id"],
            ["projects.id", "projects.workspace_id"],
            name="fk_docs_project_same_workspace",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_docs_conversation_id",
            ondelete="SET NULL",
        ),
        sa.CheckConstraint(
            "(scope = 'global' AND workspace_id IS NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'workspace' AND workspace_id IS NOT NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'project' AND workspace_id IS NOT NULL AND project_id IS NOT NULL AND conversation_id IS NULL) OR "
            "(scope = 'conversation' AND workspace_id IS NOT NULL AND conversation_id IS NOT NULL)",
            name="ck_knowledge_documents_scope_targets",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_knowledge_documents_scope", "knowledge_documents", ["scope"], unique=False)
    op.create_index("ix_knowledge_documents_workspace_id", "knowledge_documents", ["workspace_id"], unique=False)
    op.create_index("ix_knowledge_documents_project_id", "knowledge_documents", ["project_id"], unique=False)
    op.create_index("ix_knowledge_documents_conversation_id", "knowledge_documents", ["conversation_id"], unique=False)
    op.create_index("ix_knowledge_documents_scope_key_hash", "knowledge_documents", ["scope_key_hash"], unique=False)
    op.create_index("ix_knowledge_documents_external_source_key", "knowledge_documents", ["external_source_key"], unique=False)
    op.create_index("ix_knowledge_documents_source_type", "knowledge_documents", ["source_type"], unique=False)
    op.create_index("ix_knowledge_documents_content_hash", "knowledge_documents", ["content_hash"], unique=False)
    op.create_index("ix_knowledge_documents_status", "knowledge_documents", ["status"], unique=False)
    op.create_index(
        "ix_docs_scope_lookup",
        "knowledge_documents",
        ["status", "scope", "workspace_id", "project_id", "conversation_id"],
        unique=False,
    )
    op.create_index(
        "ix_docs_idempotent_key",
        "knowledge_documents",
        ["scope_key_hash", "external_source_key"],
        unique=False,
    )
    op.create_index(
        "ix_docs_idempotent_hash",
        "knowledge_documents",
        ["scope_key_hash", "content_hash"],
        unique=False,
    )

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("document_id", sa.String(length=64), nullable=False),
        sa.Column("scope", sa.String(length=32), nullable=False),
        sa.Column("workspace_id", sa.String(length=64), nullable=True),
        sa.Column("project_id", sa.String(length=64), nullable=True),
        sa.Column("conversation_id", sa.String(length=64), nullable=True),
        sa.Column("document_version", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("section_path", sa.String(length=512), nullable=True),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("tags_json", sa.JSON(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["knowledge_documents.id"],
            name="fk_chunks_document_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_chunks_workspace_id",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["project_id", "workspace_id"],
            ["projects.id", "projects.workspace_id"],
            name="fk_chunks_project_same_workspace",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_chunks_conversation_id",
            ondelete="SET NULL",
        ),
        sa.CheckConstraint(
            "(scope = 'global' AND workspace_id IS NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'workspace' AND workspace_id IS NOT NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'project' AND workspace_id IS NOT NULL AND project_id IS NOT NULL AND conversation_id IS NULL) OR "
            "(scope = 'conversation' AND workspace_id IS NOT NULL AND conversation_id IS NOT NULL)",
            name="ck_document_chunks_scope_targets",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("document_id", "document_version", "chunk_index", name="uq_chunks_doc_ver_idx"),
    )
    op.create_index("ix_document_chunks_document_id", "document_chunks", ["document_id"], unique=False)
    op.create_index("ix_document_chunks_scope", "document_chunks", ["scope"], unique=False)
    op.create_index("ix_document_chunks_workspace_id", "document_chunks", ["workspace_id"], unique=False)
    op.create_index("ix_document_chunks_project_id", "document_chunks", ["project_id"], unique=False)
    op.create_index("ix_document_chunks_conversation_id", "document_chunks", ["conversation_id"], unique=False)
    op.create_index("ix_document_chunks_content_hash", "document_chunks", ["content_hash"], unique=False)
    op.create_index("ix_document_chunks_source_type", "document_chunks", ["source_type"], unique=False)
    op.create_index("ix_document_chunks_is_active", "document_chunks", ["is_active"], unique=False)
    op.create_index(
        "ix_chunks_doc_active_idx",
        "document_chunks",
        ["document_id", "is_active", "chunk_index"],
        unique=False,
    )
    op.create_index(
        "ix_chunks_scope_active",
        "document_chunks",
        ["is_active", "scope", "workspace_id", "project_id", "conversation_id"],
        unique=False,
    )

    op.create_table(
        "chunk_embeddings",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("chunk_id", sa.String(length=64), nullable=False),
        sa.Column("embedding_model_key", sa.String(length=128), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("vector_norm", sa.Float(), nullable=False),
        sa.Column("vector_blob", sa.LargeBinary(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["document_chunks.id"],
            name="fk_chunk_embeddings_chunk_id",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("chunk_id", "embedding_model_key", name="uq_chunk_embeddings_chunk_model"),
    )
    op.create_index("ix_chunk_embeddings_chunk_id", "chunk_embeddings", ["chunk_id"], unique=False)
    op.create_index("ix_chunk_embeddings_embedding_model_key", "chunk_embeddings", ["embedding_model_key"], unique=False)

    op.create_table(
        "retrieval_ingestion_runs",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("document_id", sa.String(length=64), nullable=False),
        sa.Column("document_version", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("embedding_model_key", sa.String(length=128), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("chunks_written", sa.Integer(), nullable=False),
        sa.Column("embeddings_written", sa.Integer(), nullable=False),
        sa.Column("error_category", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["knowledge_documents.id"],
            name="fk_retrieval_runs_document_id",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_retrieval_ingestion_runs_document_id", "retrieval_ingestion_runs", ["document_id"], unique=False)

    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute(
            sa.text(
                "CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5("
                "chunk_id UNINDEXED, document_id UNINDEXED, title, section_path, content, "
                "tokenize='porter unicode61')"
            )
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute(sa.text("DROP TABLE IF EXISTS document_chunks_fts"))

    op.drop_index("ix_retrieval_ingestion_runs_document_id", table_name="retrieval_ingestion_runs")
    op.drop_table("retrieval_ingestion_runs")

    op.drop_index("ix_chunk_embeddings_embedding_model_key", table_name="chunk_embeddings")
    op.drop_index("ix_chunk_embeddings_chunk_id", table_name="chunk_embeddings")
    op.drop_table("chunk_embeddings")

    op.drop_index("ix_chunks_scope_active", table_name="document_chunks")
    op.drop_index("ix_chunks_doc_active_idx", table_name="document_chunks")
    op.drop_index("ix_document_chunks_is_active", table_name="document_chunks")
    op.drop_index("ix_document_chunks_source_type", table_name="document_chunks")
    op.drop_index("ix_document_chunks_content_hash", table_name="document_chunks")
    op.drop_index("ix_document_chunks_conversation_id", table_name="document_chunks")
    op.drop_index("ix_document_chunks_project_id", table_name="document_chunks")
    op.drop_index("ix_document_chunks_workspace_id", table_name="document_chunks")
    op.drop_index("ix_document_chunks_scope", table_name="document_chunks")
    op.drop_index("ix_document_chunks_document_id", table_name="document_chunks")
    op.drop_table("document_chunks")

    op.drop_index("ix_docs_idempotent_hash", table_name="knowledge_documents")
    op.drop_index("ix_docs_idempotent_key", table_name="knowledge_documents")
    op.drop_index("ix_docs_scope_lookup", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_status", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_content_hash", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_source_type", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_external_source_key", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_scope_key_hash", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_conversation_id", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_project_id", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_workspace_id", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_scope", table_name="knowledge_documents")
    op.drop_table("knowledge_documents")
