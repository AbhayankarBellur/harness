"""Add persistent memory, memory_versions, memory_extraction_runs, and SQLite FTS5 index.

Revision ID: 0003_persistent_memory
Revises: 0002_workspaces_and_projects
Create Date: 2026-12-12
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_persistent_memory"
down_revision: str | Sequence[str] | None = "0002_workspaces_and_projects"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "memories",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("scope", sa.String(length=32), nullable=False),
        sa.Column("workspace_id", sa.String(length=64), nullable=True),
        sa.Column("project_id", sa.String(length=64), nullable=True),
        sa.Column("conversation_id", sa.String(length=64), nullable=True),
        sa.Column("owner_user_id", sa.String(length=64), nullable=True),
        sa.Column("canonical_key", sa.String(length=128), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("superseded_by_id", sa.String(length=64), nullable=True),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("source_conversation_id", sa.String(length=64), nullable=True),
        sa.Column("source_message_id", sa.String(length=64), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_accessed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_memories_workspace_id",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["project_id", "workspace_id"],
            ["projects.id", "projects.workspace_id"],
            name="fk_memories_project_same_workspace",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_memories_conversation_id",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["superseded_by_id"],
            ["memories.id"],
            name="fk_memories_superseded_by",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["source_conversation_id"],
            ["conversations.id"],
            name="fk_memories_source_conv",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["source_message_id"],
            ["messages.id"],
            name="fk_memories_source_msg",
            ondelete="SET NULL",
        ),
        sa.CheckConstraint(
            "(scope = 'global' AND workspace_id IS NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'workspace' AND workspace_id IS NOT NULL AND project_id IS NULL AND conversation_id IS NULL) OR "
            "(scope = 'project' AND workspace_id IS NOT NULL AND project_id IS NOT NULL AND conversation_id IS NULL) OR "
            "(scope = 'conversation' AND workspace_id IS NOT NULL AND conversation_id IS NOT NULL)",
            name="ck_memories_scope_targets",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_memories_category", "memories", ["category"], unique=False)
    op.create_index("ix_memories_scope", "memories", ["scope"], unique=False)
    op.create_index("ix_memories_workspace_id", "memories", ["workspace_id"], unique=False)
    op.create_index("ix_memories_project_id", "memories", ["project_id"], unique=False)
    op.create_index("ix_memories_conversation_id", "memories", ["conversation_id"], unique=False)
    op.create_index("ix_memories_owner_user_id", "memories", ["owner_user_id"], unique=False)
    op.create_index("ix_memories_canonical_key", "memories", ["canonical_key"], unique=False)
    op.create_index("ix_memories_content_hash", "memories", ["content_hash"], unique=False)
    op.create_index("ix_memories_status", "memories", ["status"], unique=False)
    op.create_index("ix_memories_source_conversation_id", "memories", ["source_conversation_id"], unique=False)
    op.create_index("ix_memories_source_message_id", "memories", ["source_message_id"], unique=False)
    op.create_index("ix_memories_expires_at", "memories", ["expires_at"], unique=False)
    op.create_index(
        "ix_memories_retrieval",
        "memories",
        ["status", "scope", "workspace_id", "project_id", "conversation_id", "expires_at"],
        unique=False,
    )
    op.create_index(
        "ix_memories_canonical_active",
        "memories",
        ["scope", "workspace_id", "project_id", "conversation_id", "canonical_key", "status"],
        unique=False,
    )

    op.create_table(
        "memory_versions",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("memory_id", sa.String(length=64), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("change_reason", sa.String(length=64), nullable=False),
        sa.Column("source_conversation_id", sa.String(length=64), nullable=True),
        sa.Column("source_message_id", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["memory_id"],
            ["memories.id"],
            name="fk_memory_versions_memory_id",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_conversation_id"],
            ["conversations.id"],
            name="fk_memory_versions_source_conv",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["source_message_id"],
            ["messages.id"],
            name="fk_memory_versions_source_msg",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("memory_id", "version", name="uq_memory_versions_memory_version"),
    )
    op.create_index("ix_memory_versions_memory_id", "memory_versions", ["memory_id"], unique=False)

    op.create_table(
        "memory_extraction_runs",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("user_message_id", sa.String(length=64), nullable=True),
        sa.Column("assistant_message_id", sa.String(length=64), nullable=True),
        sa.Column("extractor_mode", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("memories_created", sa.Integer(), nullable=False),
        sa.Column("memories_updated", sa.Integer(), nullable=False),
        sa.Column("memories_superseded", sa.Integer(), nullable=False),
        sa.Column("memories_deduplicated", sa.Integer(), nullable=False),
        sa.Column("error_category", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name="fk_mem_ext_runs_conv",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_message_id"],
            ["messages.id"],
            name="fk_mem_ext_runs_user_msg",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["assistant_message_id"],
            ["messages.id"],
            name="fk_mem_ext_runs_asst_msg",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "assistant_message_id",
            "extractor_mode",
            name="uq_memory_extraction_runs_msg_mode",
        ),
    )
    op.create_index(
        "ix_memory_extraction_runs_conversation_id",
        "memory_extraction_runs",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        "ix_memory_extraction_runs_assistant_message_id",
        "memory_extraction_runs",
        ["assistant_message_id"],
        unique=False,
    )

    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute(
            sa.text(
                "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5("
                "memory_id UNINDEXED, content, category UNINDEXED, canonical_key)"
            )
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "sqlite":
        op.execute(sa.text("DROP TABLE IF EXISTS memories_fts"))

    op.drop_index("ix_memory_extraction_runs_assistant_message_id", table_name="memory_extraction_runs")
    op.drop_index("ix_memory_extraction_runs_conversation_id", table_name="memory_extraction_runs")
    op.drop_table("memory_extraction_runs")

    op.drop_index("ix_memory_versions_memory_id", table_name="memory_versions")
    op.drop_table("memory_versions")

    op.drop_index("ix_memories_canonical_active", table_name="memories")
    op.drop_index("ix_memories_retrieval", table_name="memories")
    op.drop_index("ix_memories_expires_at", table_name="memories")
    op.drop_index("ix_memories_source_message_id", table_name="memories")
    op.drop_index("ix_memories_source_conversation_id", table_name="memories")
    op.drop_index("ix_memories_status", table_name="memories")
    op.drop_index("ix_memories_content_hash", table_name="memories")
    op.drop_index("ix_memories_canonical_key", table_name="memories")
    op.drop_index("ix_memories_owner_user_id", table_name="memories")
    op.drop_index("ix_memories_conversation_id", table_name="memories")
    op.drop_index("ix_memories_project_id", table_name="memories")
    op.drop_index("ix_memories_workspace_id", table_name="memories")
    op.drop_index("ix_memories_scope", table_name="memories")
    op.drop_index("ix_memories_category", table_name="memories")
    op.drop_table("memories")
