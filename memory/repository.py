"""SQLAlchemy 2.x repository for P6 persistent memories, versions, dedup, and FTS5 sync."""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from sqlalchemy import and_, case, func, or_, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from db import (
    ConversationNotFoundError,
    ConversationORM,
    CrossWorkspaceAssociationError,
    MemoryCategory,
    MemoryExtractionRunORM,
    MemoryORM,
    MemoryScope,
    MemorySourceType,
    MemoryStatus,
    MemoryVersionORM,
    ProjectNotFoundError,
    ProjectORM,
    WorkspaceNotFoundError,
    WorkspaceORM,
)
from db.models import utc_now
from gateway import redact_gateway_secrets

from .types import (
    ExtractionBatchSummary,
    MemoryDeletedError,
    MemoryDTO,
    MemoryNotFoundError,
    MemoryProvenanceDTO,
    MemoryScopeError,
    MemorySupersededError,
    MemoryVersionDTO,
)

UpsertOutcome = Literal["created", "deduplicated", "updated", "superseded"]

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def compute_content_hash(
    *,
    scope: str,
    workspace_id: str | None,
    project_id: str | None,
    conversation_id: str | None,
    category: str,
    content: str,
) -> str:
    normalized = " ".join(content.strip().split()).lower()
    raw = f"{scope}|{workspace_id or ''}|{project_id or ''}|{conversation_id or ''}|{category}|{normalized}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize_canonical_key(key: str, *, category: str, content: str) -> str:
    cleaned = re.sub(r"[^a-z0-9:_.-]+", "_", key.strip().lower()).strip("_")
    if cleaned:
        return cleaned[:120]
    digest = hashlib.sha256(" ".join(content.split()).lower().encode("utf-8")).hexdigest()[:12]
    return f"{category}:{digest}"


def sanitize_fts_query(query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall(query.lower())
    # Deduplicate while preserving order; quote each token safely for FTS5 MATCH
    seen: list[str] = []
    for tok in tokens:
        if len(tok) >= 2 and tok not in seen:
            seen.append(tok)
        if len(seen) >= 16:
            break
    if not seen:
        return ""
    return " OR ".join(f'"{tok}"' for tok in seen)


def _sanitize_meta(value: Any) -> Any:
    if isinstance(value, str):
        return redact_gateway_secrets(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_meta(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_meta(v) for v in value]
    return value


def _to_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _to_memory_dto(row: MemoryORM) -> MemoryDTO:
    return MemoryDTO(
        id=row.id,
        category=row.category,
        scope=row.scope,
        workspace_id=row.workspace_id,
        project_id=row.project_id,
        conversation_id=row.conversation_id,
        owner_user_id=row.owner_user_id,
        canonical_key=row.canonical_key,
        content=row.content,
        content_hash=row.content_hash,
        confidence=float(row.confidence),
        status=row.status,
        superseded_by_id=row.superseded_by_id,
        version=int(row.version),
        source_type=row.source_type,
        source_conversation_id=row.source_conversation_id,
        source_message_id=row.source_message_id,
        created_at=_to_utc(row.created_at) or row.created_at,
        updated_at=_to_utc(row.updated_at) or row.updated_at,
        last_accessed_at=_to_utc(row.last_accessed_at),
        expires_at=_to_utc(row.expires_at),
        deleted_at=_to_utc(row.deleted_at),
        metadata=dict(row.metadata_json or {}),
    )


def _to_version_dto(row: MemoryVersionORM) -> MemoryVersionDTO:
    return MemoryVersionDTO(
        id=row.id,
        memory_id=row.memory_id,
        version=int(row.version),
        content=row.content,
        category=row.category,
        confidence=float(row.confidence),
        change_reason=row.change_reason,
        source_conversation_id=row.source_conversation_id,
        source_message_id=row.source_message_id,
        created_at=_to_utc(row.created_at) or row.created_at,
    )


class MemoryRepository:
    """Persistent memory storage with deduplication, supersession, provenance, and FTS5 sync."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def _has_fts_table(self, session: Session) -> bool:
        if session.bind is None or session.bind.dialect.name != "sqlite":
            return False
        row = session.execute(
            text("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'")
        ).first()
        return row is not None

    def _delete_fts_row(self, session: Session, memory_id: str) -> None:
        if not self._has_fts_table(session):
            return
        session.execute(
            text("DELETE FROM memories_fts WHERE memory_id = :mid"),
            {"mid": memory_id},
        )

    def _sync_fts_row(self, session: Session, row: MemoryORM) -> None:
        if not self._has_fts_table(session):
            return
        self._delete_fts_row(session, row.id)
        if row.status == MemoryStatus.ACTIVE.value and row.deleted_at is None:
            session.execute(
                text(
                    "INSERT INTO memories_fts (memory_id, content, category, canonical_key) "
                    "VALUES (:mid, :content, :category, :ck)"
                ),
                {
                    "mid": row.id,
                    "content": row.content,
                    "category": row.category,
                    "ck": row.canonical_key,
                },
            )

    def _resolve_scope_targets(
        self,
        session: Session,
        *,
        scope: str,
        workspace_id: str | None,
        project_id: str | None,
        conversation_id: str | None,
    ) -> tuple[str | None, str | None, str | None]:
        resolved_scope = MemoryScope(scope)

        if resolved_scope == MemoryScope.GLOBAL:
            if workspace_id is not None or project_id is not None or conversation_id is not None:
                raise MemoryScopeError(
                    "Global memories must not specify workspace_id, project_id, or conversation_id."
                )
            return None, None, None

        if resolved_scope == MemoryScope.WORKSPACE:
            if not workspace_id:
                raise MemoryScopeError("Workspace-scoped memories require workspace_id.")
            if project_id is not None or conversation_id is not None:
                raise MemoryScopeError(
                    "Workspace-scoped memories cannot specify project_id or conversation_id."
                )
            ws = session.get(WorkspaceORM, workspace_id)
            if ws is None:
                raise WorkspaceNotFoundError(workspace_id)
            return ws.id, None, None

        if resolved_scope == MemoryScope.PROJECT:
            if not project_id:
                raise MemoryScopeError("Project-scoped memories require project_id.")
            if conversation_id is not None:
                raise MemoryScopeError(
                    "Project-scoped memories cannot specify conversation_id."
                )
            proj = session.get(ProjectORM, project_id)
            if proj is None:
                raise ProjectNotFoundError(project_id)
            if workspace_id is not None and workspace_id != proj.workspace_id:
                raise CrossWorkspaceAssociationError(
                    conversation_workspace_id=workspace_id,
                    project_id=project_id,
                    project_workspace_id=proj.workspace_id,
                )
            return proj.workspace_id, proj.id, None

        # CONVERSATION scope
        if not conversation_id:
            raise MemoryScopeError("Conversation-scoped memories require conversation_id.")
        conv = session.get(ConversationORM, conversation_id)
        if conv is None:
            raise ConversationNotFoundError(conversation_id)
        if workspace_id is not None and workspace_id != conv.workspace_id:
            raise CrossWorkspaceAssociationError(
                conversation_id=conversation_id,
                conversation_workspace_id=conv.workspace_id,
                project_id=project_id or "none",
                project_workspace_id=workspace_id,
            )
        if project_id is not None and project_id != conv.project_id:
            raise MemoryScopeError(
                f"Conversation {conversation_id!r} belongs to project {conv.project_id!r}, "
                f"not {project_id!r}."
            )
        return conv.workspace_id, conv.project_id, conv.id

    def upsert_memory(
        self,
        *,
        category: str,
        scope: str,
        content: str,
        canonical_key: str,
        confidence: float = 0.85,
        source_type: str = MemorySourceType.DETERMINISTIC.value,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        source_conversation_id: str | None = None,
        source_message_id: str | None = None,
        owner_user_id: str | None = None,
        expires_at: datetime | None = None,
        metadata: dict[str, Any] | None = None,
        conflict_mode: Literal["supersede", "update_in_place"] = "supersede",
    ) -> tuple[MemoryDTO, UpsertOutcome]:
        resolved_category = MemoryCategory(category).value
        resolved_source_type = MemorySourceType(source_type).value
        cleaned_content = redact_gateway_secrets(content.strip())
        if not cleaned_content:
            raise ValueError("Memory content must not be empty.")
        if not (0.0 <= float(confidence) <= 1.0):
            raise ValueError("confidence must be between 0.0 and 1.0.")

        norm_key = normalize_canonical_key(
            canonical_key, category=resolved_category, content=cleaned_content
        )

        with self.session_factory() as session, session.begin():
            res_ws, res_proj, res_conv = self._resolve_scope_targets(
                session,
                scope=scope,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
            )
            c_hash = compute_content_hash(
                scope=scope,
                workspace_id=res_ws,
                project_id=res_proj,
                conversation_id=res_conv,
                category=resolved_category,
                content=cleaned_content,
            )
            now = utc_now()
            scope_filters = [
                MemoryORM.status == MemoryStatus.ACTIVE.value,
                MemoryORM.scope == scope,
                MemoryORM.workspace_id == res_ws
                if res_ws is not None
                else MemoryORM.workspace_id.is_(None),
                MemoryORM.project_id == res_proj
                if res_proj is not None
                else MemoryORM.project_id.is_(None),
                MemoryORM.conversation_id == res_conv
                if res_conv is not None
                else MemoryORM.conversation_id.is_(None),
            ]

            # 1. Exact content deduplication within same scope boundary
            dup_row = (
                session.execute(
                    select(MemoryORM).where(
                        *scope_filters,
                        MemoryORM.content_hash == c_hash,
                    )
                )
                .scalars()
                .first()
            )
            if dup_row is not None:
                dup_row.updated_at = now
                if float(confidence) > float(dup_row.confidence):
                    dup_row.confidence = float(confidence)
                if expires_at is not None:
                    dup_row.expires_at = expires_at
                session.flush()
                return _to_memory_dto(dup_row), "deduplicated"

            # 2. Same canonical_key match -> update in place or supersede contradiction
            same_key_row = (
                session.execute(
                    select(MemoryORM)
                    .where(*scope_filters, MemoryORM.canonical_key == norm_key)
                    .order_by(MemoryORM.updated_at.desc())
                )
                .scalars()
                .first()
            )

            if same_key_row is not None and conflict_mode == "update_in_place":
                next_ver = int(same_key_row.version) + 1
                same_key_row.content = cleaned_content
                same_key_row.content_hash = c_hash
                same_key_row.category = resolved_category
                same_key_row.confidence = float(confidence)
                same_key_row.version = next_ver
                same_key_row.updated_at = now
                if expires_at is not None:
                    same_key_row.expires_at = expires_at
                if metadata:
                    merged_meta = dict(same_key_row.metadata_json or {})
                    merged_meta.update(_sanitize_meta(metadata))
                    same_key_row.metadata_json = merged_meta
                session.add(
                    MemoryVersionORM(
                        id=f"memv-{uuid.uuid4().hex[:12]}",
                        memory_id=same_key_row.id,
                        version=next_ver,
                        content=cleaned_content,
                        category=resolved_category,
                        confidence=float(confidence),
                        change_reason="updated",
                        source_conversation_id=source_conversation_id,
                        source_message_id=source_message_id,
                        created_at=now,
                    )
                )
                session.flush()
                self._sync_fts_row(session, same_key_row)
                return _to_memory_dto(same_key_row), "updated"

            new_mem = MemoryORM(
                id=f"mem-{uuid.uuid4().hex[:12]}",
                category=resolved_category,
                scope=scope,
                workspace_id=res_ws,
                project_id=res_proj,
                conversation_id=res_conv,
                owner_user_id=owner_user_id,
                canonical_key=norm_key,
                content=cleaned_content,
                content_hash=c_hash,
                confidence=float(confidence),
                status=MemoryStatus.ACTIVE.value,
                superseded_by_id=None,
                version=1,
                source_type=resolved_source_type,
                source_conversation_id=source_conversation_id,
                source_message_id=source_message_id,
                metadata_json=_sanitize_meta(metadata or {}),
                created_at=now,
                updated_at=now,
                expires_at=expires_at,
                deleted_at=None,
            )
            session.add(new_mem)
            session.flush()

            session.add(
                MemoryVersionORM(
                    id=f"memv-{uuid.uuid4().hex[:12]}",
                    memory_id=new_mem.id,
                    version=1,
                    content=cleaned_content,
                    category=resolved_category,
                    confidence=float(confidence),
                    change_reason=(
                        "manual"
                        if resolved_source_type == MemorySourceType.MANUAL.value
                        else "extracted"
                    ),
                    source_conversation_id=source_conversation_id,
                    source_message_id=source_message_id,
                    created_at=now,
                )
            )

            outcome: UpsertOutcome = "created"
            if same_key_row is not None:
                old_next_ver = int(same_key_row.version) + 1
                same_key_row.status = MemoryStatus.SUPERSEDED.value
                same_key_row.superseded_by_id = new_mem.id
                same_key_row.version = old_next_ver
                same_key_row.updated_at = now
                session.add(
                    MemoryVersionORM(
                        id=f"memv-{uuid.uuid4().hex[:12]}",
                        memory_id=same_key_row.id,
                        version=old_next_ver,
                        content=same_key_row.content,
                        category=same_key_row.category,
                        confidence=float(same_key_row.confidence),
                        change_reason="superseded",
                        source_conversation_id=source_conversation_id,
                        source_message_id=source_message_id,
                        created_at=now,
                    )
                )
                self._delete_fts_row(session, same_key_row.id)
                outcome = "superseded"

            self._sync_fts_row(session, new_mem)
            return _to_memory_dto(new_mem), outcome

    def _assert_scope_access(
        self,
        row: MemoryORM,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        allow_global: bool = False,
    ) -> None:
        if workspace_id is not None:
            if not (allow_global and row.scope == MemoryScope.GLOBAL.value):
                if row.workspace_id != workspace_id:
                    raise MemoryScopeError(
                        f"Memory {row.id!r} (workspace={row.workspace_id!r}) is outside requested workspace scope {workspace_id!r}."
                    )
        if project_id is not None:
            if not (allow_global and row.scope in (MemoryScope.GLOBAL.value, MemoryScope.WORKSPACE.value)):
                if row.project_id != project_id:
                    raise MemoryScopeError(
                        f"Memory {row.id!r} (project={row.project_id!r}) is outside requested project scope {project_id!r}."
                    )
        if conversation_id is not None:
            if row.conversation_id != conversation_id:
                raise MemoryScopeError(
                    f"Memory {row.id!r} (conversation={row.conversation_id!r}) is outside requested conversation scope {conversation_id!r}."
                )

    def get_memory(
        self,
        memory_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> MemoryDTO | None:
        with self.session_factory() as session:
            row = session.get(MemoryORM, memory_id)
            if row is None:
                return None
            self._assert_scope_access(
                row,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
                allow_global=True,
            )
            return _to_memory_dto(row)

    def get_provenance(
        self,
        memory_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> MemoryProvenanceDTO:
        with self.session_factory() as session:
            row = session.get(MemoryORM, memory_id)
            if row is None:
                raise MemoryNotFoundError(memory_id)
            self._assert_scope_access(
                row,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
                allow_global=True,
            )
            versions = (
                session.execute(
                    select(MemoryVersionORM)
                    .where(MemoryVersionORM.memory_id == memory_id)
                    .order_by(MemoryVersionORM.version.asc())
                )
                .scalars()
                .all()
            )
            superseded_prior = (
                session.execute(
                    select(MemoryORM.id).where(MemoryORM.superseded_by_id == memory_id)
                )
                .scalars()
                .all()
            )
            return MemoryProvenanceDTO(
                memory=_to_memory_dto(row),
                versions=[_to_version_dto(v) for v in versions],
                superseded_memories=list(superseded_prior),
            )

    def update_memory(
        self,
        memory_id: str,
        *,
        updates: dict[str, Any],
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> MemoryDTO:
        with self.session_factory() as session, session.begin():
            row = session.get(MemoryORM, memory_id)
            if row is None:
                raise MemoryNotFoundError(memory_id)
            self._assert_scope_access(
                row,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
                allow_global=False,
            )
            if row.status == MemoryStatus.DELETED.value:
                raise MemoryDeletedError(memory_id)
            if row.status == MemoryStatus.SUPERSEDED.value:
                raise MemorySupersededError(memory_id, row.superseded_by_id)

            now = utc_now()
            if "content" in updates:
                cleaned = redact_gateway_secrets(str(updates["content"]).strip())
                if not cleaned:
                    raise ValueError("Memory content must not be empty.")
                row.content = cleaned
            if "category" in updates:
                row.category = MemoryCategory(updates["category"]).value
            if "canonical_key" in updates and updates["canonical_key"] is not None:
                row.canonical_key = normalize_canonical_key(
                    str(updates["canonical_key"]),
                    category=row.category,
                    content=row.content,
                )
            if "confidence" in updates and updates["confidence"] is not None:
                conf = float(updates["confidence"])
                if not (0.0 <= conf <= 1.0):
                    raise ValueError("confidence must be between 0.0 and 1.0.")
                row.confidence = conf
            if "expires_at" in updates:
                row.expires_at = updates["expires_at"]
            if "metadata" in updates and updates["metadata"] is not None:
                row.metadata_json = _sanitize_meta(updates["metadata"])

            row.content_hash = compute_content_hash(
                scope=row.scope,
                workspace_id=row.workspace_id,
                project_id=row.project_id,
                conversation_id=row.conversation_id,
                category=row.category,
                content=row.content,
            )
            next_ver = int(row.version) + 1
            row.version = next_ver
            row.updated_at = now
            session.add(
                MemoryVersionORM(
                    id=f"memv-{uuid.uuid4().hex[:12]}",
                    memory_id=row.id,
                    version=next_ver,
                    content=row.content,
                    category=row.category,
                    confidence=float(row.confidence),
                    change_reason="manual_correction",
                    source_conversation_id=row.source_conversation_id,
                    source_message_id=row.source_message_id,
                    created_at=now,
                )
            )
            session.flush()
            self._sync_fts_row(session, row)
            return _to_memory_dto(row)

    def delete_memory(
        self,
        memory_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> MemoryDTO:
        """Soft-delete memory idempotently, removing it from retrieval and FTS immediately."""
        with self.session_factory() as session, session.begin():
            row = session.get(MemoryORM, memory_id)
            if row is None:
                raise MemoryNotFoundError(memory_id)
            self._assert_scope_access(
                row,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
                allow_global=False,
            )
            if row.status == MemoryStatus.DELETED.value:
                self._delete_fts_row(session, row.id)
                return _to_memory_dto(row)

            now = utc_now()
            next_ver = int(row.version) + 1
            row.status = MemoryStatus.DELETED.value
            row.deleted_at = row.deleted_at or now
            row.updated_at = now
            row.version = next_ver
            session.add(
                MemoryVersionORM(
                    id=f"memv-{uuid.uuid4().hex[:12]}",
                    memory_id=row.id,
                    version=next_ver,
                    content=row.content,
                    category=row.category,
                    confidence=float(row.confidence),
                    change_reason="deleted",
                    source_conversation_id=row.source_conversation_id,
                    source_message_id=row.source_message_id,
                    created_at=now,
                )
            )
            self._delete_fts_row(session, row.id)
            return _to_memory_dto(row)

    def list_memories(
        self,
        *,
        scope: str | None = None,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        category: str | None = None,
        status: str | None = MemoryStatus.ACTIVE.value,
        include_expired: bool = False,
        query: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[MemoryDTO], int]:
        now = utc_now()
        with self.session_factory() as session:
            filters: list[Any] = []
            if status is not None and status != "all":
                filters.append(MemoryORM.status == status)
            if scope is not None:
                filters.append(MemoryORM.scope == scope)
            if workspace_id is not None:
                filters.append(MemoryORM.workspace_id == workspace_id)
            if project_id is not None:
                filters.append(MemoryORM.project_id == project_id)
            if conversation_id is not None:
                filters.append(MemoryORM.conversation_id == conversation_id)
            if category is not None:
                filters.append(MemoryORM.category == category)
            if not include_expired and status == MemoryStatus.ACTIVE.value:
                filters.append(
                    or_(MemoryORM.expires_at.is_(None), MemoryORM.expires_at > now)
                )

            if query and query.strip():
                matched_fts_ids: list[str] | None = None
                if self._has_fts_table(session) and status == MemoryStatus.ACTIVE.value:
                    fts_q = sanitize_fts_query(query)
                    if fts_q:
                        fts_rows = session.execute(
                            text(
                                "SELECT memory_id FROM memories_fts "
                                "WHERE memories_fts MATCH :q "
                                "ORDER BY bm25(memories_fts)"
                            ),
                            {"q": fts_q},
                        ).fetchall()
                        matched_fts_ids = [r[0] for r in fts_rows]
                if matched_fts_ids is not None:
                    filters.append(MemoryORM.id.in_(matched_fts_ids))
                else:
                    filters.append(
                        or_(
                            MemoryORM.content.ilike(f"%{query.strip()}%"),
                            MemoryORM.canonical_key.ilike(f"%{query.strip()}%"),
                        )
                    )

            count_stmt = select(func.count(MemoryORM.id)).where(*filters)
            total = int(session.execute(count_stmt).scalar_one() or 0)
            rows = (
                session.execute(
                    select(MemoryORM)
                    .where(*filters)
                    .order_by(MemoryORM.updated_at.desc(), MemoryORM.id.asc())
                    .limit(limit)
                    .offset(offset)
                )
                .scalars()
                .all()
            )
            return [_to_memory_dto(r) for r in rows], total

    def list_eligible_for_scope(
        self,
        *,
        workspace_id: str,
        project_id: str | None,
        conversation_id: str,
        include_global: bool = True,
        limit: int = 200,
    ) -> list[MemoryDTO]:
        """Return strictly scope-compatible, active, non-expired memories at SQL level."""
        now = utc_now()
        scope_clauses = [
            and_(
                MemoryORM.scope == MemoryScope.CONVERSATION.value,
                MemoryORM.workspace_id == workspace_id,
                MemoryORM.conversation_id == conversation_id,
            ),
            and_(
                MemoryORM.scope == MemoryScope.WORKSPACE.value,
                MemoryORM.workspace_id == workspace_id,
                MemoryORM.project_id.is_(None),
                MemoryORM.conversation_id.is_(None),
            ),
        ]
        if project_id is not None:
            scope_clauses.append(
                and_(
                    MemoryORM.scope == MemoryScope.PROJECT.value,
                    MemoryORM.workspace_id == workspace_id,
                    MemoryORM.project_id == project_id,
                    MemoryORM.conversation_id.is_(None),
                )
            )
        if include_global:
            scope_clauses.append(
                and_(
                    MemoryORM.scope == MemoryScope.GLOBAL.value,
                    MemoryORM.workspace_id.is_(None),
                    MemoryORM.project_id.is_(None),
                    MemoryORM.conversation_id.is_(None),
                )
            )

        scope_priority = case(
            (MemoryORM.scope == MemoryScope.CONVERSATION.value, 4),
            (MemoryORM.scope == MemoryScope.PROJECT.value, 3),
            (MemoryORM.scope == MemoryScope.WORKSPACE.value, 2),
            else_=1,
        )

        with self.session_factory() as session:
            rows = (
                session.execute(
                    select(MemoryORM)
                    .where(
                        MemoryORM.status == MemoryStatus.ACTIVE.value,
                        MemoryORM.deleted_at.is_(None),
                        or_(MemoryORM.expires_at.is_(None), MemoryORM.expires_at > now),
                        or_(*scope_clauses),
                    )
                    .order_by(
                        scope_priority.desc(),
                        MemoryORM.confidence.desc(),
                        MemoryORM.updated_at.desc(),
                    )
                    .limit(limit)
                )
                .scalars()
                .all()
            )
            return [_to_memory_dto(r) for r in rows]

    def fts_rank_candidates(self, *, query: str, limit: int = 50) -> dict[str, float] | None:
        """Return {memory_id: normalized_bm25_relevance} from SQLite FTS5 or None if unavailable."""
        fts_q = sanitize_fts_query(query)
        with self.session_factory() as session:
            if not self._has_fts_table(session):
                return None
            if not fts_q:
                return {}
            rows = session.execute(
                text(
                    "SELECT memory_id, bm25(memories_fts) AS rank_score "
                    "FROM memories_fts "
                    "WHERE memories_fts MATCH :q "
                    "ORDER BY rank_score ASC "
                    "LIMIT :lim"
                ),
                {"q": fts_q, "lim": limit},
            ).fetchall()

        if not rows:
            return {}
        # SQLite bm25() returns negative scores where more negative = stronger match
        magnitudes = [max(0.0, -float(r[1])) for r in rows]
        max_mag = max(magnitudes) or 1.0
        return {
            str(r[0]): round(min(1.0, (max(0.0, -float(r[1])) / max_mag) if max_mag > 0 else 1.0), 4)
            for r in rows
        }

    def mark_memories_accessed(self, memory_ids: list[str]) -> None:
        if not memory_ids:
            return
        now = utc_now()
        with self.session_factory() as session, session.begin():
            rows = (
                session.execute(select(MemoryORM).where(MemoryORM.id.in_(memory_ids)))
                .scalars()
                .all()
            )
            for row in rows:
                row.last_accessed_at = now

    def get_extraction_run(
        self,
        *,
        assistant_message_id: str,
        extractor_mode: str,
    ) -> ExtractionBatchSummary | None:
        with self.session_factory() as session:
            row = (
                session.execute(
                    select(MemoryExtractionRunORM).where(
                        MemoryExtractionRunORM.assistant_message_id == assistant_message_id,
                        MemoryExtractionRunORM.extractor_mode == extractor_mode,
                    )
                )
                .scalars()
                .first()
            )
            if row is None:
                return None
            return ExtractionBatchSummary(
                status="skipped_idempotent",
                extractor_mode=row.extractor_mode,
                memories_created=row.memories_created,
                memories_updated=row.memories_updated,
                memories_superseded=row.memories_superseded,
                memories_deduplicated=row.memories_deduplicated,
                error_category=row.error_category,
                error_message=row.error_message,
            )

    def record_extraction_run(
        self,
        *,
        conversation_id: str,
        user_message_id: str | None,
        assistant_message_id: str | None,
        extractor_mode: str,
        status: Literal["completed", "failed"],
        memories_created: int = 0,
        memories_updated: int = 0,
        memories_superseded: int = 0,
        memories_deduplicated: int = 0,
        error_category: str | None = None,
        error_message: str | None = None,
    ) -> None:
        try:
            with self.session_factory() as session, session.begin():
                session.add(
                    MemoryExtractionRunORM(
                        id=f"memext-{uuid.uuid4().hex[:12]}",
                        conversation_id=conversation_id,
                        user_message_id=user_message_id,
                        assistant_message_id=assistant_message_id,
                        extractor_mode=extractor_mode,
                        status=status,
                        memories_created=memories_created,
                        memories_updated=memories_updated,
                        memories_superseded=memories_superseded,
                        memories_deduplicated=memories_deduplicated,
                        error_category=error_category,
                        error_message=(
                            redact_gateway_secrets(error_message)
                            if error_message is not None
                            else None
                        ),
                        created_at=utc_now(),
                    )
                )
        except IntegrityError:
            # Concurrent idempotency collision on unique(assistant_message_id, extractor_mode)
            return
