"""Data-access repository and per-conversation locking for persistent conversations."""

from __future__ import annotations

import re
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterator

from sqlalchemy import case, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from gateway import redact_gateway_secrets

from .models import (
    DEFAULT_WORKSPACE_ID,
    DEFAULT_WORKSPACE_NAME,
    DEFAULT_WORKSPACE_SLUG,
    ConversationORM,
    ConversationStatus,
    MessageORM,
    MessageStatus,
    ProjectORM,
    ProjectStatus,
    WorkspaceORM,
    WorkspaceStatus,
    utc_now,
)


class WorkspaceNotFoundError(LookupError):
    """Raised when a requested workspace ID does not exist."""

    def __init__(self, workspace_id: str) -> None:
        super().__init__(f"Workspace {workspace_id!r} was not found.")
        self.workspace_id = workspace_id


class WorkspaceArchivedError(RuntimeError):
    """Raised when attempting to mutate an archived workspace."""

    def __init__(self, workspace_id: str) -> None:
        super().__init__(
            f"Workspace {workspace_id!r} is archived and cannot accept new resources."
        )
        self.workspace_id = workspace_id


class WorkspaceConflictError(ValueError):
    """Raised when a workspace slug conflicts with an existing workspace."""

    def __init__(self, slug: str) -> None:
        super().__init__(f"Workspace slug {slug!r} is already in use.")
        self.slug = slug


class ProjectNotFoundError(LookupError):
    """Raised when a requested project ID does not exist."""

    def __init__(self, project_id: str) -> None:
        super().__init__(f"Project {project_id!r} was not found.")
        self.project_id = project_id


class ProjectArchivedError(RuntimeError):
    """Raised when attempting to mutate or execute within an archived project."""

    def __init__(self, project_id: str) -> None:
        super().__init__(
            f"Project {project_id!r} is archived and strictly read-only."
        )
        self.project_id = project_id


class ProjectConflictError(ValueError):
    """Raised when a project name conflicts within the same workspace."""

    def __init__(self, workspace_id: str, name: str) -> None:
        super().__init__(
            f"Project name {name!r} already exists in workspace {workspace_id!r}."
        )
        self.workspace_id = workspace_id
        self.name = name


class CrossWorkspaceAssociationError(ValueError):
    """Raised when linking a conversation to a project in a different workspace."""

    def __init__(
        self,
        *,
        conversation_id: str | None = None,
        conversation_workspace_id: str,
        project_id: str,
        project_workspace_id: str,
    ) -> None:
        subject = (
            f"Conversation {conversation_id!r}"
            if conversation_id is not None
            else "Conversation"
        )
        super().__init__(
            f"{subject} belongs to workspace {conversation_workspace_id!r}, "
            f"cannot associate with project {project_id!r} in workspace {project_workspace_id!r}."
        )
        self.conversation_id = conversation_id
        self.conversation_workspace_id = conversation_workspace_id
        self.project_id = project_id
        self.project_workspace_id = project_workspace_id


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


def _slugify_workspace_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    slug = slug[:48].strip("-")
    suffix = uuid.uuid4().hex[:6]
    return f"{slug}-{suffix}" if slug else f"ws-{suffix}"


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return redact_gateway_secrets(stripped) if stripped else None


@dataclass(frozen=True)
class WorkspaceDTO:
    """Storage-agnostic representation of a workspace."""

    id: str
    slug: str
    name: str
    description: str | None
    status: str
    is_default: bool
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)
    project_count: int = 0
    active_project_count: int = 0
    conversation_count: int = 0


@dataclass(frozen=True)
class ProjectDTO:
    """Storage-agnostic representation of a project."""

    id: str
    workspace_id: str
    name: str
    description: str | None
    instructions: str | None
    shared_context: str | None
    status: str
    created_at: datetime
    updated_at: datetime
    archived_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    conversation_count: int = 0
    active_conversation_count: int = 0


@dataclass(frozen=True)
class ConversationDTO:
    """Storage-agnostic representation of a conversation."""

    id: str
    title: str | None
    status: str
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime | None
    workspace_id: str = DEFAULT_WORKSPACE_ID
    project_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    message_count: int = 0
    completed_message_count: int = 0


@dataclass(frozen=True)
class TurnStartSnapshot:
    """Atomic snapshot captured at the start of a conversation turn."""

    user_message: MessageDTO
    prior_history: list[MessageDTO]
    workspace_id: str
    project: ProjectDTO | None = None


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


def _to_workspace_dto(
    row: WorkspaceORM,
    *,
    project_count: int = 0,
    active_project_count: int = 0,
    conversation_count: int = 0,
) -> WorkspaceDTO:
    return WorkspaceDTO(
        id=row.id,
        slug=row.slug,
        name=row.name,
        description=row.description,
        status=row.status,
        is_default=row.is_default,
        created_at=row.created_at,
        updated_at=row.updated_at,
        metadata=dict(row.metadata_json or {}),
        project_count=project_count,
        active_project_count=active_project_count,
        conversation_count=conversation_count,
    )


def _to_project_dto(
    row: ProjectORM,
    *,
    conversation_count: int = 0,
    active_conversation_count: int = 0,
) -> ProjectDTO:
    return ProjectDTO(
        id=row.id,
        workspace_id=row.workspace_id,
        name=row.name,
        description=row.description,
        instructions=row.instructions,
        shared_context=row.shared_context,
        status=row.status,
        created_at=row.created_at,
        updated_at=row.updated_at,
        archived_at=row.archived_at,
        metadata=dict(row.metadata_json or {}),
        conversation_count=conversation_count,
        active_conversation_count=active_conversation_count,
    )


def _to_conversation_dto(
    row: ConversationORM,
    *,
    message_count: int = 0,
    completed_message_count: int = 0,
) -> ConversationDTO:
    return ConversationDTO(
        id=row.id,
        workspace_id=row.workspace_id,
        project_id=row.project_id,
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
    """SQLAlchemy 2.x repository encapsulating workspace, project, conversation, and message persistence."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def _get_or_create_default_workspace_row(self, session: Session) -> WorkspaceORM:
        ws = session.get(WorkspaceORM, DEFAULT_WORKSPACE_ID)
        if ws is not None:
            return ws
        now = utc_now()
        ws = WorkspaceORM(
            id=DEFAULT_WORKSPACE_ID,
            slug=DEFAULT_WORKSPACE_SLUG,
            name=DEFAULT_WORKSPACE_NAME,
            description="Default local workspace for Harness Lab projects and conversations.",
            status=WorkspaceStatus.ACTIVE.value,
            is_default=True,
            metadata_json={},
            created_at=now,
            updated_at=now,
        )
        session.add(ws)
        session.flush()
        return ws

    def ensure_default_workspace(self) -> WorkspaceDTO:
        """Idempotently ensure the default workspace row exists and return it."""
        with self.session_factory() as session, session.begin():
            self._get_or_create_default_workspace_row(session)
        ws_dto = self.get_workspace(DEFAULT_WORKSPACE_ID)
        assert ws_dto is not None
        return ws_dto

    def create_workspace(
        self,
        *,
        name: str,
        slug: str | None = None,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> WorkspaceDTO:
        cleaned_name = redact_gateway_secrets(name.strip())
        if not cleaned_name:
            raise ValueError("Workspace name must not be empty.")
        resolved_slug = slug.strip().lower() if slug else _slugify_workspace_name(cleaned_name)
        now = utc_now()
        ws = WorkspaceORM(
            id=f"ws-{uuid.uuid4().hex[:12]}",
            slug=resolved_slug,
            name=cleaned_name,
            description=_clean_optional_text(description),
            status=WorkspaceStatus.ACTIVE.value,
            is_default=False,
            metadata_json=_sanitize_metadata(metadata or {}),
            created_at=now,
            updated_at=now,
        )
        try:
            with self.session_factory() as session, session.begin():
                existing = session.execute(
                    select(WorkspaceORM.id).where(WorkspaceORM.slug == resolved_slug)
                ).scalar_one_or_none()
                if existing is not None:
                    raise WorkspaceConflictError(resolved_slug)
                session.add(ws)
        except IntegrityError as exc:
            raise WorkspaceConflictError(resolved_slug) from exc
        return _to_workspace_dto(ws)

    def get_workspace(self, workspace_id: str) -> WorkspaceDTO | None:
        with self.session_factory() as session:
            ws = session.get(WorkspaceORM, workspace_id)
            if ws is None and workspace_id == DEFAULT_WORKSPACE_SLUG:
                ws = session.execute(
                    select(WorkspaceORM).where(WorkspaceORM.is_default.is_(True))
                ).scalar_one_or_none()
            if ws is None:
                return None
            total_proj, active_proj = session.execute(
                select(
                    func.count(ProjectORM.id),
                    func.coalesce(
                        func.sum(
                            case(
                                (ProjectORM.status == ProjectStatus.ACTIVE.value, 1),
                                else_=0,
                            )
                        ),
                        0,
                    ),
                ).where(ProjectORM.workspace_id == ws.id)
            ).one()
            conv_cnt = session.execute(
                select(func.count(ConversationORM.id)).where(
                    ConversationORM.workspace_id == ws.id
                )
            ).scalar_one()
            return _to_workspace_dto(
                ws,
                project_count=int(total_proj or 0),
                active_project_count=int(active_proj or 0),
                conversation_count=int(conv_cnt or 0),
            )

    def list_workspaces(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
    ) -> tuple[list[WorkspaceDTO], int]:
        with self.session_factory() as session:
            count_stmt = select(func.count(WorkspaceORM.id))
            if status is not None:
                count_stmt = count_stmt.where(WorkspaceORM.status == status)
            total = int(session.execute(count_stmt).scalar_one() or 0)

            proj_counts = (
                select(
                    ProjectORM.workspace_id.label("ws_id"),
                    func.count(ProjectORM.id).label("total_projs"),
                    func.coalesce(
                        func.sum(
                            case(
                                (ProjectORM.status == ProjectStatus.ACTIVE.value, 1),
                                else_=0,
                            )
                        ),
                        0,
                    ).label("active_projs"),
                )
                .group_by(ProjectORM.workspace_id)
                .subquery()
            )
            conv_counts = (
                select(
                    ConversationORM.workspace_id.label("ws_id"),
                    func.count(ConversationORM.id).label("total_convs"),
                )
                .group_by(ConversationORM.workspace_id)
                .subquery()
            )

            stmt = (
                select(
                    WorkspaceORM,
                    func.coalesce(proj_counts.c.total_projs, 0),
                    func.coalesce(proj_counts.c.active_projs, 0),
                    func.coalesce(conv_counts.c.total_convs, 0),
                )
                .outerjoin(proj_counts, WorkspaceORM.id == proj_counts.c.ws_id)
                .outerjoin(conv_counts, WorkspaceORM.id == conv_counts.c.ws_id)
                .order_by(
                    WorkspaceORM.is_default.desc(),
                    WorkspaceORM.created_at.asc(),
                    WorkspaceORM.id.asc(),
                )
                .limit(limit)
                .offset(offset)
            )
            if status is not None:
                stmt = stmt.where(WorkspaceORM.status == status)

            rows = session.execute(stmt).all()
            items = [
                _to_workspace_dto(
                    ws,
                    project_count=int(p_total or 0),
                    active_project_count=int(p_active or 0),
                    conversation_count=int(c_total or 0),
                )
                for ws, p_total, p_active, c_total in rows
            ]
            return items, total

    def create_project(
        self,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        name: str,
        description: str | None = None,
        instructions: str | None = None,
        shared_context: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProjectDTO:
        cleaned_name = redact_gateway_secrets(name.strip())
        if not cleaned_name:
            raise ValueError("Project name must not be empty.")
        now = utc_now()
        proj = ProjectORM(
            id=f"proj-{uuid.uuid4().hex[:12]}",
            workspace_id=workspace_id,
            name=cleaned_name,
            description=_clean_optional_text(description),
            instructions=_clean_optional_text(instructions),
            shared_context=_clean_optional_text(shared_context),
            status=ProjectStatus.ACTIVE.value,
            metadata_json=_sanitize_metadata(metadata or {}),
            created_at=now,
            updated_at=now,
            archived_at=None,
        )
        try:
            with self.session_factory() as session, session.begin():
                ws = session.get(WorkspaceORM, workspace_id)
                if ws is None and workspace_id == DEFAULT_WORKSPACE_ID:
                    ws = self._get_or_create_default_workspace_row(session)
                if ws is None:
                    raise WorkspaceNotFoundError(workspace_id)
                if ws.status != WorkspaceStatus.ACTIVE.value:
                    raise WorkspaceArchivedError(workspace_id)

                existing_name = session.execute(
                    select(ProjectORM.id).where(
                        ProjectORM.workspace_id == workspace_id,
                        ProjectORM.name == cleaned_name,
                    )
                ).scalar_one_or_none()
                if existing_name is not None:
                    raise ProjectConflictError(workspace_id, cleaned_name)
                session.add(proj)
        except IntegrityError as exc:
            raise ProjectConflictError(workspace_id, cleaned_name) from exc

        return _to_project_dto(proj)

    def get_project(self, project_id: str) -> ProjectDTO | None:
        with self.session_factory() as session:
            proj = session.get(ProjectORM, project_id)
            if proj is None:
                return None
            total_convs, active_convs = session.execute(
                select(
                    func.count(ConversationORM.id),
                    func.coalesce(
                        func.sum(
                            case(
                                (ConversationORM.status == ConversationStatus.ACTIVE.value, 1),
                                else_=0,
                            )
                        ),
                        0,
                    ),
                ).where(ConversationORM.project_id == project_id)
            ).one()
            return _to_project_dto(
                proj,
                conversation_count=int(total_convs or 0),
                active_conversation_count=int(active_convs or 0),
            )

    def list_projects(
        self,
        *,
        workspace_id: str | None = None,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[ProjectDTO], int]:
        with self.session_factory() as session:
            count_stmt = select(func.count(ProjectORM.id))
            if workspace_id is not None:
                count_stmt = count_stmt.where(ProjectORM.workspace_id == workspace_id)
            if status is not None:
                count_stmt = count_stmt.where(ProjectORM.status == status)
            total = int(session.execute(count_stmt).scalar_one() or 0)

            conv_counts = (
                select(
                    ConversationORM.project_id.label("proj_id"),
                    func.count(ConversationORM.id).label("total_convs"),
                    func.coalesce(
                        func.sum(
                            case(
                                (ConversationORM.status == ConversationStatus.ACTIVE.value, 1),
                                else_=0,
                            )
                        ),
                        0,
                    ).label("active_convs"),
                )
                .where(ConversationORM.project_id.is_not(None))
                .group_by(ConversationORM.project_id)
                .subquery()
            )

            stmt = (
                select(
                    ProjectORM,
                    func.coalesce(conv_counts.c.total_convs, 0),
                    func.coalesce(conv_counts.c.active_convs, 0),
                )
                .outerjoin(conv_counts, ProjectORM.id == conv_counts.c.proj_id)
                .order_by(
                    ProjectORM.updated_at.desc(),
                    ProjectORM.created_at.desc(),
                    ProjectORM.id.asc(),
                )
                .limit(limit)
                .offset(offset)
            )
            if workspace_id is not None:
                stmt = stmt.where(ProjectORM.workspace_id == workspace_id)
            if status is not None:
                stmt = stmt.where(ProjectORM.status == status)

            rows = session.execute(stmt).all()
            items = [
                _to_project_dto(
                    proj,
                    conversation_count=int(c_total or 0),
                    active_conversation_count=int(c_active or 0),
                )
                for proj, c_total, c_active in rows
            ]
            return items, total

    def update_project(
        self,
        project_id: str,
        *,
        updates: dict[str, Any],
    ) -> ProjectDTO:
        resolved_ws_id = "unknown"
        resolved_name = str(updates.get("name", ""))
        try:
            with self.session_factory() as session, session.begin():
                proj = session.get(ProjectORM, project_id)
                if proj is None:
                    raise ProjectNotFoundError(project_id)
                resolved_ws_id = proj.workspace_id
                if proj.status != ProjectStatus.ACTIVE.value:
                    raise ProjectArchivedError(project_id)

                if "name" in updates:
                    raw_name = updates["name"]
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        raise ValueError("Project name must not be empty.")
                    cleaned_name = redact_gateway_secrets(raw_name.strip())
                    resolved_name = cleaned_name
                    if cleaned_name != proj.name:
                        collision = session.execute(
                            select(ProjectORM.id).where(
                                ProjectORM.workspace_id == proj.workspace_id,
                                ProjectORM.name == cleaned_name,
                                ProjectORM.id != project_id,
                            )
                        ).scalar_one_or_none()
                        if collision is not None:
                            raise ProjectConflictError(proj.workspace_id, cleaned_name)
                        proj.name = cleaned_name

                if "description" in updates:
                    proj.description = _clean_optional_text(updates["description"])
                if "instructions" in updates:
                    proj.instructions = _clean_optional_text(updates["instructions"])
                if "shared_context" in updates:
                    proj.shared_context = _clean_optional_text(updates["shared_context"])
                if "metadata" in updates and updates["metadata"] is not None:
                    proj.metadata_json = _sanitize_metadata(updates["metadata"])

                proj.updated_at = utc_now()
        except IntegrityError as exc:
            raise ProjectConflictError(resolved_ws_id, resolved_name) from exc

        updated = self.get_project(project_id)
        assert updated is not None
        return updated

    def archive_project(self, project_id: str) -> ProjectDTO:
        """Archive a project cleanly while leaving its conversations/messages intact."""
        with self.session_factory() as session, session.begin():
            proj = session.get(ProjectORM, project_id)
            if proj is None:
                raise ProjectNotFoundError(project_id)
            if proj.status != ProjectStatus.ARCHIVED.value:
                now = utc_now()
                proj.status = ProjectStatus.ARCHIVED.value
                proj.archived_at = proj.archived_at or now
                proj.updated_at = now
        updated = self.get_project(project_id)
        assert updated is not None
        return updated

    def create_conversation(
        self,
        *,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> ConversationDTO:
        now = utc_now()
        with self.session_factory() as session, session.begin():
            resolved_ws_id: str
            if project_id is not None:
                proj = session.get(ProjectORM, project_id)
                if proj is None:
                    raise ProjectNotFoundError(project_id)
                if proj.status != ProjectStatus.ACTIVE.value:
                    raise ProjectArchivedError(project_id)
                if workspace_id is not None and proj.workspace_id != workspace_id:
                    raise CrossWorkspaceAssociationError(
                        conversation_workspace_id=workspace_id,
                        project_id=project_id,
                        project_workspace_id=proj.workspace_id,
                    )
                resolved_ws_id = proj.workspace_id
            else:
                resolved_ws_id = workspace_id or DEFAULT_WORKSPACE_ID
                ws = session.get(WorkspaceORM, resolved_ws_id)
                if ws is None and resolved_ws_id == DEFAULT_WORKSPACE_ID:
                    ws = self._get_or_create_default_workspace_row(session)
                if ws is None:
                    raise WorkspaceNotFoundError(resolved_ws_id)
                if ws.status != WorkspaceStatus.ACTIVE.value:
                    raise WorkspaceArchivedError(resolved_ws_id)

            conv = ConversationORM(
                id=f"conv-{uuid.uuid4().hex[:12]}",
                workspace_id=resolved_ws_id,
                project_id=project_id,
                title=title.strip() if title else None,
                status=ConversationStatus.ACTIVE.value,
                metadata_json=_sanitize_metadata(metadata or {}),
                created_at=now,
                updated_at=now,
                last_message_at=None,
            )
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
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> tuple[list[ConversationDTO], int]:
        with self.session_factory() as session:
            count_stmt = select(func.count(ConversationORM.id))
            if status is not None:
                count_stmt = count_stmt.where(ConversationORM.status == status)
            if workspace_id is not None:
                count_stmt = count_stmt.where(ConversationORM.workspace_id == workspace_id)
            if project_id is not None:
                count_stmt = count_stmt.where(ConversationORM.project_id == project_id)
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
            if workspace_id is not None:
                stmt = stmt.where(ConversationORM.workspace_id == workspace_id)
            if project_id is not None:
                stmt = stmt.where(ConversationORM.project_id == project_id)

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

    def list_project_conversations(
        self,
        project_id: str,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
    ) -> tuple[list[ConversationDTO], int]:
        with self.session_factory() as session:
            proj = session.get(ProjectORM, project_id)
            if proj is None:
                raise ProjectNotFoundError(project_id)
        return self.list_conversations(
            limit=limit,
            offset=offset,
            status=status,
            project_id=project_id,
        )

    def assign_conversation_project(
        self,
        conversation_id: str,
        *,
        project_id: str,
    ) -> ConversationDTO:
        with self.session_factory() as session, session.begin():
            conv = session.get(ConversationORM, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(conversation_id)
            if conv.status != ConversationStatus.ACTIVE.value:
                raise ConversationArchivedError(conversation_id)
            proj = session.get(ProjectORM, project_id)
            if proj is None:
                raise ProjectNotFoundError(project_id)
            if proj.status != ProjectStatus.ACTIVE.value:
                raise ProjectArchivedError(project_id)
            if conv.workspace_id != proj.workspace_id:
                raise CrossWorkspaceAssociationError(
                    conversation_id=conversation_id,
                    conversation_workspace_id=conv.workspace_id,
                    project_id=project_id,
                    project_workspace_id=proj.workspace_id,
                )
            conv.project_id = proj.id
            conv.updated_at = utc_now()
        updated = self.get_conversation(conversation_id)
        assert updated is not None
        return updated

    def remove_conversation_project(self, conversation_id: str) -> ConversationDTO:
        with self.session_factory() as session, session.begin():
            conv = session.get(ConversationORM, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(conversation_id)
            if conv.status != ConversationStatus.ACTIVE.value:
                raise ConversationArchivedError(conversation_id)
            conv.project_id = None
            conv.updated_at = utc_now()
        updated = self.get_conversation(conversation_id)
        assert updated is not None
        return updated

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

    def begin_user_turn_snapshot(
        self,
        conversation_id: str,
        *,
        content: str,
        metadata: dict[str, Any] | None = None,
        max_history_messages: int | None = None,
    ) -> TurnStartSnapshot:
        """Atomically validate conversation + project state, snapshot project context,
        load completed history, and persist the incoming user message."""
        with self.session_factory() as session, session.begin():
            conv = session.get(ConversationORM, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(conversation_id)
            if conv.status != ConversationStatus.ACTIVE.value:
                raise ConversationArchivedError(conversation_id)

            project_snapshot: ProjectDTO | None = None
            if conv.project_id is not None:
                proj = session.get(ProjectORM, conv.project_id)
                if proj is None:
                    raise ProjectNotFoundError(conv.project_id)
                if proj.status != ProjectStatus.ACTIVE.value:
                    raise ProjectArchivedError(proj.id)
                project_snapshot = _to_project_dto(proj)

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
            workspace_id = conv.workspace_id

        return TurnStartSnapshot(
            user_message=_to_message_dto(user_msg),
            prior_history=history_dtos,
            workspace_id=workspace_id,
            project=project_snapshot,
        )

    def begin_user_turn(
        self,
        conversation_id: str,
        *,
        content: str,
        metadata: dict[str, Any] | None = None,
        max_history_messages: int | None = None,
    ) -> tuple[MessageDTO, list[MessageDTO]]:
        """Validate active conversation, load completed history, and persist incoming user message."""
        snap = self.begin_user_turn_snapshot(
            conversation_id,
            content=content,
            metadata=metadata,
            max_history_messages=max_history_messages,
        )
        return snap.user_message, snap.prior_history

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
