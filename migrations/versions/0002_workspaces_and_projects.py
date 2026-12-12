"""Add workspaces, projects, and workspace/project scoping on conversations.

Revision ID: 0002_workspaces_and_projects
Revises: 0001_initial_conversations
Create Date: 2026-12-12
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone

import sqlalchemy as sa
from alembic import op

revision: str = "0002_workspaces_and_projects"
down_revision: str | Sequence[str] | None = "0001_initial_conversations"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

DEFAULT_WORKSPACE_ID = "ws-default"
DEFAULT_WORKSPACE_SLUG = "default"
DEFAULT_WORKSPACE_NAME = "Default Workspace"


def upgrade() -> None:
    now = datetime.now(timezone.utc)

    op.create_table(
        "workspaces",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("slug", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("is_default", sa.Boolean(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_workspaces_slug", "workspaces", ["slug"], unique=True)
    op.create_index("ix_workspaces_status", "workspaces", ["status"], unique=False)
    op.create_index("ix_workspaces_is_default", "workspaces", ["is_default"], unique=False)

    workspaces_table = sa.table(
        "workspaces",
        sa.column("id", sa.String(length=64)),
        sa.column("slug", sa.String(length=64)),
        sa.column("name", sa.String(length=255)),
        sa.column("description", sa.Text()),
        sa.column("status", sa.String(length=32)),
        sa.column("is_default", sa.Boolean()),
        sa.column("metadata_json", sa.JSON()),
        sa.column("created_at", sa.DateTime(timezone=True)),
        sa.column("updated_at", sa.DateTime(timezone=True)),
    )
    op.bulk_insert(
        workspaces_table,
        [
            {
                "id": DEFAULT_WORKSPACE_ID,
                "slug": DEFAULT_WORKSPACE_SLUG,
                "name": DEFAULT_WORKSPACE_NAME,
                "description": "Default local workspace for Harness Lab projects and conversations.",
                "status": "active",
                "is_default": True,
                "metadata_json": {},
                "created_at": now,
                "updated_at": now,
            }
        ],
    )

    op.create_table(
        "projects",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("workspace_id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("instructions", sa.Text(), nullable=True),
        sa.Column("shared_context", sa.Text(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["workspace_id"],
            ["workspaces.id"],
            name="fk_projects_workspace_id",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("workspace_id", "id", name="uq_projects_workspace_id"),
        sa.UniqueConstraint("workspace_id", "name", name="uq_projects_workspace_name"),
    )
    op.create_index("ix_projects_workspace_id", "projects", ["workspace_id"], unique=False)
    op.create_index("ix_projects_status", "projects", ["status"], unique=False)
    op.create_index(
        "ix_projects_workspace_status_updated",
        "projects",
        ["workspace_id", "status", "updated_at"],
        unique=False,
    )

    with op.batch_alter_table("conversations") as batch_op:
        batch_op.add_column(sa.Column("workspace_id", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("project_id", sa.String(length=64), nullable=True))

    op.execute(
        sa.text(
            "UPDATE conversations SET workspace_id = :default_ws WHERE workspace_id IS NULL"
        ).bindparams(default_ws=DEFAULT_WORKSPACE_ID)
    )

    with op.batch_alter_table("conversations") as batch_op:
        batch_op.alter_column(
            "workspace_id",
            existing_type=sa.String(length=64),
            nullable=False,
        )
        batch_op.create_foreign_key(
            "fk_conversations_workspace_id",
            "workspaces",
            ["workspace_id"],
            ["id"],
            ondelete="RESTRICT",
        )
        batch_op.create_foreign_key(
            "fk_conversations_project_same_workspace",
            "projects",
            ["project_id", "workspace_id"],
            ["id", "workspace_id"],
            ondelete="RESTRICT",
        )
        batch_op.create_index(
            "ix_conversations_workspace_id",
            ["workspace_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_conversations_project_id",
            ["project_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_conversations_workspace_activity",
            ["workspace_id", "last_message_at", "created_at"],
            unique=False,
        )
        batch_op.create_index(
            "ix_conversations_project_activity",
            ["project_id", "last_message_at", "created_at"],
            unique=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.drop_index("ix_conversations_project_activity")
        batch_op.drop_index("ix_conversations_workspace_activity")
        batch_op.drop_index("ix_conversations_project_id")
        batch_op.drop_index("ix_conversations_workspace_id")
        batch_op.drop_constraint(
            "fk_conversations_project_same_workspace", type_="foreignkey"
        )
        batch_op.drop_constraint("fk_conversations_workspace_id", type_="foreignkey")
        batch_op.drop_column("project_id")
        batch_op.drop_column("workspace_id")

    op.drop_index("ix_projects_workspace_status_updated", table_name="projects")
    op.drop_index("ix_projects_status", table_name="projects")
    op.drop_index("ix_projects_workspace_id", table_name="projects")
    op.drop_table("projects")

    op.drop_index("ix_workspaces_is_default", table_name="workspaces")
    op.drop_index("ix_workspaces_status", table_name="workspaces")
    op.drop_index("ix_workspaces_slug", table_name="workspaces")
    op.drop_table("workspaces")
