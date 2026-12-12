"""SQLAlchemy repository for scoped documents, chunks, FTS5 BM25, and float32 vector search."""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session, sessionmaker

from db.models import (
    ChunkEmbeddingORM,
    ConversationORM,
    DocumentChunkORM,
    DocumentScope,
    DocumentStatus,
    KnowledgeDocumentORM,
    ProjectORM,
    RetrievalIngestionRunORM,
    WorkspaceORM,
    utc_now,
)
from db.repository import (
    ConversationNotFoundError,
    CrossWorkspaceAssociationError,
    ProjectNotFoundError,
    WorkspaceNotFoundError,
)
from gateway import redact_gateway_secrets

from .embeddings import VectorCodec
from .types import (
    ChunkDraft,
    DocumentChunkDTO,
    DocumentDeletedError,
    DocumentNotFoundError,
    DocumentScopeError,
    IngestionRunDTO,
    KnowledgeDocumentDTO,
    MetadataFilter,
)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_FTS_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "are",
        "was",
        "were",
        "is",
        "be",
        "have",
        "has",
        "had",
        "will",
        "would",
        "could",
        "should",
        "about",
        "into",
        "using",
        "can",
        "does",
        "did",
        "not",
    }
)


def compute_content_hash(content: str | bytes) -> str:
    data = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.sha256(data).hexdigest()


def compute_scope_key_hash(
    scope: str,
    workspace_id: str | None,
    project_id: str | None,
    conversation_id: str | None,
) -> str:
    raw = f"{scope}|{workspace_id or ''}|{project_id or ''}|{conversation_id or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize_tags(tags: Sequence[str] | None) -> list[str]:
    if not tags:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for t in tags:
        item = str(t).strip().lower()
        if item and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def _sanitize_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not meta:
        return {}
    out: dict[str, Any] = {}
    for k, v in meta.items():
        out[str(k)] = redact_gateway_secrets(v) if isinstance(v, str) else v
    return out


def sanitize_fts_query(query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall(query.lower())
    filtered = [t for t in tokens if t not in _FTS_STOPWORDS]
    chosen = filtered or tokens
    if not chosen:
        return ""
    seen: list[str] = []
    for tok in chosen:
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= 16:
            break
    return " OR ".join(f'"{t}"' for t in seen)


def _to_doc_dto(row: KnowledgeDocumentORM) -> KnowledgeDocumentDTO:
    return KnowledgeDocumentDTO(
        id=row.id,
        scope=row.scope,
        workspace_id=row.workspace_id,
        project_id=row.project_id,
        conversation_id=row.conversation_id,
        external_source_key=row.external_source_key,
        title=row.title,
        source_type=row.source_type,
        source_uri=row.source_uri,
        mime_type=row.mime_type,
        content_hash=row.content_hash,
        chunk_count=int(row.chunk_count),
        active_version=int(row.active_version),
        status=row.status,
        tags=list(row.tags_json or []),
        metadata=dict(row.metadata_json or {}),
        created_at=row.created_at,
        updated_at=row.updated_at,
        deleted_at=row.deleted_at,
    )


def _to_chunk_dto(
    row: DocumentChunkORM,
    *,
    document_title: str = "",
    document_source_uri: str | None = None,
) -> DocumentChunkDTO:
    return DocumentChunkDTO(
        id=row.id,
        document_id=row.document_id,
        document_title=document_title,
        document_source_uri=document_source_uri,
        scope=row.scope,
        workspace_id=row.workspace_id,
        project_id=row.project_id,
        conversation_id=row.conversation_id,
        document_version=int(row.document_version),
        chunk_index=int(row.chunk_index),
        content=row.content,
        content_hash=row.content_hash,
        token_count=int(row.token_count),
        char_start=int(row.char_start),
        char_end=int(row.char_end),
        page_number=row.page_number,
        section_path=row.section_path,
        source_type=row.source_type,
        tags=list(row.tags_json or []),
        metadata=dict(row.metadata_json or {}),
        is_active=bool(row.is_active),
        created_at=row.created_at,
    )


def _to_run_dto(row: RetrievalIngestionRunORM) -> IngestionRunDTO:
    return IngestionRunDTO(
        id=row.id,
        document_id=row.document_id,
        document_version=int(row.document_version),
        content_hash=row.content_hash,
        embedding_model_key=row.embedding_model_key,
        status=row.status,
        chunks_written=int(row.chunks_written),
        embeddings_written=int(row.embeddings_written),
        error_category=row.error_category,
        error_message=row.error_message,
        duration_ms=float(row.duration_ms),
        created_at=row.created_at,
    )


class RetrievalRepository:
    """Data-access layer for P7 documents, chunks, SQLite FTS5, and packed vectors."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def _validate_and_resolve_scope(
        self,
        session: Session,
        *,
        scope: str,
        workspace_id: str | None,
        project_id: str | None,
        conversation_id: str | None,
    ) -> tuple[str, str | None, str | None, str | None]:
        try:
            resolved_scope = DocumentScope(scope.strip().lower()).value
        except ValueError as exc:
            raise DocumentScopeError(f"Unsupported document scope {scope!r}.") from exc

        if resolved_scope == DocumentScope.GLOBAL.value:
            if workspace_id or project_id or conversation_id:
                raise DocumentScopeError(
                    "global documents must not set workspace_id, project_id, or conversation_id."
                )
            return resolved_scope, None, None, None

        if resolved_scope == DocumentScope.WORKSPACE.value:
            if not workspace_id or project_id or conversation_id:
                raise DocumentScopeError(
                    "workspace documents require workspace_id and must omit project_id and conversation_id."
                )
            ws = session.get(WorkspaceORM, workspace_id)
            if ws is None:
                raise WorkspaceNotFoundError(workspace_id)
            return resolved_scope, workspace_id, None, None

        if resolved_scope == DocumentScope.PROJECT.value:
            if not project_id or conversation_id:
                raise DocumentScopeError(
                    "project documents require project_id and must omit conversation_id."
                )
            proj = session.get(ProjectORM, project_id)
            if proj is None:
                raise ProjectNotFoundError(project_id)
            if workspace_id is not None and proj.workspace_id != workspace_id:
                raise CrossWorkspaceAssociationError(
                    conversation_workspace_id=workspace_id,
                    project_id=project_id,
                    project_workspace_id=proj.workspace_id,
                )
            return resolved_scope, proj.workspace_id, proj.id, None

        # conversation scope
        if not conversation_id:
            raise DocumentScopeError("conversation documents require conversation_id.")
        conv = session.get(ConversationORM, conversation_id)
        if conv is None:
            raise ConversationNotFoundError(conversation_id)
        if workspace_id is not None and conv.workspace_id != workspace_id:
            raise DocumentScopeError(
                f"Conversation {conversation_id!r} belongs to workspace {conv.workspace_id!r}, "
                f"not {workspace_id!r}."
            )
        if project_id is not None and conv.project_id != project_id:
            raise DocumentScopeError(
                f"Conversation {conversation_id!r} belongs to project {conv.project_id!r}, "
                f"not {project_id!r}."
            )
        return resolved_scope, conv.workspace_id, conv.project_id, conv.id

    def _assert_scope_access(
        self,
        row: KnowledgeDocumentORM,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        allow_global: bool = False,
    ) -> None:
        if workspace_id is not None:
            if not (allow_global and row.scope == DocumentScope.GLOBAL.value):
                if row.workspace_id != workspace_id:
                    raise DocumentScopeError(
                        f"Document {row.id!r} does not belong to workspace {workspace_id!r}."
                    )
        if project_id is not None:
            if not (allow_global and row.scope == DocumentScope.GLOBAL.value):
                if row.project_id != project_id:
                    raise DocumentScopeError(
                        f"Document {row.id!r} does not belong to project {project_id!r}."
                    )
        if conversation_id is not None:
            if not (allow_global and row.scope == DocumentScope.GLOBAL.value):
                if row.conversation_id != conversation_id:
                    raise DocumentScopeError(
                        f"Document {row.id!r} does not belong to conversation {conversation_id!r}."
                    )

    @staticmethod
    def _is_sqlite(session: Session) -> bool:
        bind = session.get_bind()
        return bind is not None and bind.dialect.name == "sqlite"

    def _delete_fts_for_document(self, session: Session, document_id: str) -> None:
        if not self._is_sqlite(session):
            return
        session.execute(
            text("DELETE FROM document_chunks_fts WHERE document_id = :did"),
            {"did": document_id},
        )

    def _insert_fts_chunks(
        self,
        session: Session,
        *,
        document_id: str,
        title: str,
        chunks: Sequence[DocumentChunkORM],
    ) -> None:
        if not self._is_sqlite(session) or not chunks:
            return
        for chunk in chunks:
            session.execute(
                text(
                    "INSERT INTO document_chunks_fts (chunk_id, document_id, title, section_path, content) "
                    "VALUES (:cid, :did, :title, :sec, :content)"
                ),
                {
                    "cid": chunk.id,
                    "did": document_id,
                    "title": redact_gateway_secrets(title),
                    "sec": redact_gateway_secrets(chunk.section_path or ""),
                    "content": redact_gateway_secrets(chunk.content),
                },
            )

    def upsert_document_with_chunks(
        self,
        *,
        scope: str,
        workspace_id: str | None,
        project_id: str | None,
        conversation_id: str | None,
        external_source_key: str | None,
        title: str,
        source_type: str,
        source_uri: str | None,
        mime_type: str | None,
        content_hash: str,
        tags: Sequence[str],
        metadata: dict[str, Any],
        chunk_drafts: Sequence[ChunkDraft],
        embedding_model_key: str,
        vectors: Sequence[Sequence[float]],
        embedding_dimensions: int,
        force_reindex: bool = False,
        duration_ms: float = 0.0,
    ) -> tuple[KnowledgeDocumentDTO, str, int, int]:
        """Atomically create, update/reindex, or deduplicate a document + its chunks & vectors."""
        if len(chunk_drafts) != len(vectors):
            raise ValueError("chunk_drafts and vectors must have equal length.")

        clean_tags = normalize_tags(tags)
        clean_meta = _sanitize_meta(metadata)
        clean_title = redact_gateway_secrets(title.strip())
        clean_ext_key = external_source_key.strip() if external_source_key else None

        with self._session_factory.begin() as session:
            res_scope, res_ws, res_proj, res_conv = self._validate_and_resolve_scope(
                session,
                scope=scope,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
            )
            scope_hash = compute_scope_key_hash(res_scope, res_ws, res_proj, res_conv)

            existing: KnowledgeDocumentORM | None = None
            if clean_ext_key:
                existing = session.scalars(
                    select(KnowledgeDocumentORM).where(
                        KnowledgeDocumentORM.scope_key_hash == scope_hash,
                        KnowledgeDocumentORM.external_source_key == clean_ext_key,
                        KnowledgeDocumentORM.status != DocumentStatus.DELETED.value,
                    )
                ).first()
            else:
                existing = session.scalars(
                    select(KnowledgeDocumentORM).where(
                        KnowledgeDocumentORM.scope_key_hash == scope_hash,
                        KnowledgeDocumentORM.content_hash == content_hash,
                        KnowledgeDocumentORM.status != DocumentStatus.DELETED.value,
                    )
                ).first()

            now = utc_now()
            if (
                existing is not None
                and existing.content_hash == content_hash
                and not force_reindex
            ):
                active_chunk_ids = list(
                    session.scalars(
                        select(DocumentChunkORM.id).where(
                            DocumentChunkORM.document_id == existing.id,
                            DocumentChunkORM.is_active.is_(True),
                        )
                    ).all()
                )
                emb_count = 0
                if active_chunk_ids:
                    emb_count = int(
                        session.scalar(
                            select(func.count())
                            .select_from(ChunkEmbeddingORM)
                            .where(
                                ChunkEmbeddingORM.chunk_id.in_(active_chunk_ids),
                                ChunkEmbeddingORM.embedding_model_key == embedding_model_key,
                            )
                        )
                        or 0
                    )
                if active_chunk_ids and emb_count == len(active_chunk_ids):
                    session.add(
                        RetrievalIngestionRunORM(
                            id=f"ing-{uuid.uuid4().hex[:12]}",
                            document_id=existing.id,
                            document_version=int(existing.active_version),
                            content_hash=content_hash,
                            embedding_model_key=embedding_model_key,
                            status="skipped_unchanged",
                            chunks_written=0,
                            embeddings_written=0,
                            duration_ms=float(duration_ms),
                            created_at=now,
                        )
                    )
                    return _to_doc_dto(existing), "skipped_unchanged", 0, 0

            if existing is None:
                doc_row = KnowledgeDocumentORM(
                    id=f"doc-{uuid.uuid4().hex[:12]}",
                    scope=res_scope,
                    workspace_id=res_ws,
                    project_id=res_proj,
                    conversation_id=res_conv,
                    scope_key_hash=scope_hash,
                    external_source_key=clean_ext_key,
                    title=clean_title,
                    source_type=source_type,
                    source_uri=source_uri,
                    mime_type=mime_type,
                    content_hash=content_hash,
                    chunk_count=len(chunk_drafts),
                    active_version=1,
                    status=DocumentStatus.ACTIVE.value,
                    tags_json=clean_tags,
                    metadata_json=clean_meta,
                    created_at=now,
                    updated_at=now,
                )
                session.add(doc_row)
                session.flush()
                outcome = "created"
                target_version = 1
            else:
                target_version = int(existing.active_version) + 1
                existing.active_version = target_version
                existing.title = clean_title
                existing.source_type = source_type
                existing.source_uri = source_uri
                existing.mime_type = mime_type
                existing.content_hash = content_hash
                existing.chunk_count = len(chunk_drafts)
                existing.status = DocumentStatus.ACTIVE.value
                existing.tags_json = clean_tags
                existing.metadata_json = clean_meta
                existing.updated_at = now

                old_chunks = session.scalars(
                    select(DocumentChunkORM).where(
                        DocumentChunkORM.document_id == existing.id,
                        DocumentChunkORM.is_active.is_(True),
                    )
                ).all()
                for old_c in old_chunks:
                    old_c.is_active = False
                self._delete_fts_for_document(session, existing.id)
                doc_row = existing
                session.flush()
                outcome = "updated_reindexed"

            new_chunk_rows: list[DocumentChunkORM] = []
            embeddings_written = 0
            for draft, vec in zip(chunk_drafts, vectors):
                chunk_meta = _sanitize_meta(
                    {
                        **clean_meta,
                        **draft.metadata,
                    }
                )
                chunk_row = DocumentChunkORM(
                    id=f"chk-{uuid.uuid4().hex[:12]}",
                    document_id=doc_row.id,
                    scope=res_scope,
                    workspace_id=res_ws,
                    project_id=res_proj,
                    conversation_id=res_conv,
                    document_version=target_version,
                    chunk_index=draft.chunk_index,
                    content=redact_gateway_secrets(draft.content),
                    content_hash=draft.content_hash,
                    token_count=draft.token_count,
                    char_start=draft.char_start,
                    char_end=draft.char_end,
                    page_number=draft.page_number,
                    section_path=draft.section_path,
                    source_type=source_type,
                    tags_json=clean_tags,
                    metadata_json=chunk_meta,
                    is_active=True,
                    created_at=now,
                )
                session.add(chunk_row)
                new_chunk_rows.append(chunk_row)
            session.flush()

            for chunk_row, vec in zip(new_chunk_rows, vectors):
                blob, norm = VectorCodec.pack_float32(vec)
                session.add(
                    ChunkEmbeddingORM(
                        id=f"emb-{uuid.uuid4().hex[:12]}",
                        chunk_id=chunk_row.id,
                        embedding_model_key=embedding_model_key,
                        dimensions=embedding_dimensions,
                        vector_norm=norm,
                        vector_blob=blob,
                        created_at=now,
                    )
                )
                embeddings_written += 1

            self._insert_fts_chunks(
                session,
                document_id=doc_row.id,
                title=clean_title,
                chunks=new_chunk_rows,
            )
            session.add(
                RetrievalIngestionRunORM(
                    id=f"ing-{uuid.uuid4().hex[:12]}",
                    document_id=doc_row.id,
                    document_version=target_version,
                    content_hash=content_hash,
                    embedding_model_key=embedding_model_key,
                    status=outcome,
                    chunks_written=len(new_chunk_rows),
                    embeddings_written=embeddings_written,
                    duration_ms=float(duration_ms),
                    created_at=now,
                )
            )
            return _to_doc_dto(doc_row), outcome, len(new_chunk_rows), embeddings_written

    def get_document(
        self,
        document_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        allow_global: bool = True,
    ) -> tuple[KnowledgeDocumentDTO, list[IngestionRunDTO]]:
        with self._session_factory() as session:
            row = session.get(KnowledgeDocumentORM, document_id)
            if row is None:
                raise DocumentNotFoundError(document_id)
            self._assert_scope_access(
                row,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
                allow_global=allow_global,
            )
            runs = list(
                session.scalars(
                    select(RetrievalIngestionRunORM)
                    .where(RetrievalIngestionRunORM.document_id == document_id)
                    .order_by(RetrievalIngestionRunORM.created_at.desc())
                    .limit(20)
                ).all()
            )
            return _to_doc_dto(row), [_to_run_dto(r) for r in runs]

    def list_documents(
        self,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        scope: str | None = None,
        source_type: str | None = None,
        status: str | None = None,
        tag: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[KnowledgeDocumentDTO], int]:
        with self._session_factory() as session:
            stmt = select(KnowledgeDocumentORM)
            if scope is not None:
                stmt = stmt.where(KnowledgeDocumentORM.scope == scope)
            if workspace_id is not None:
                stmt = stmt.where(KnowledgeDocumentORM.workspace_id == workspace_id)
            if project_id is not None:
                stmt = stmt.where(KnowledgeDocumentORM.project_id == project_id)
            if conversation_id is not None:
                stmt = stmt.where(KnowledgeDocumentORM.conversation_id == conversation_id)
            if source_type is not None:
                stmt = stmt.where(KnowledgeDocumentORM.source_type == source_type)
            if status is not None:
                stmt = stmt.where(KnowledgeDocumentORM.status == status)
            else:
                stmt = stmt.where(KnowledgeDocumentORM.status != DocumentStatus.DELETED.value)

            rows = list(
                session.scalars(
                    stmt.order_by(KnowledgeDocumentORM.updated_at.desc(), KnowledgeDocumentORM.id.asc())
                ).all()
            )
            if tag:
                clean_tag = tag.strip().lower()
                rows = [r for r in rows if clean_tag in [str(t).lower() for t in (r.tags_json or [])]]
            total = len(rows)
            sliced = rows[offset : offset + limit]
            return [_to_doc_dto(r) for r in sliced], total

    def list_document_chunks(
        self,
        document_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        allow_global: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[KnowledgeDocumentDTO, list[DocumentChunkDTO], int]:
        with self._session_factory() as session:
            doc_row = session.get(KnowledgeDocumentORM, document_id)
            if doc_row is None:
                raise DocumentNotFoundError(document_id)
            self._assert_scope_access(
                doc_row,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
                allow_global=allow_global,
            )
            base_stmt = (
                select(DocumentChunkORM)
                .where(
                    DocumentChunkORM.document_id == document_id,
                    DocumentChunkORM.is_active.is_(True),
                )
                .order_by(DocumentChunkORM.chunk_index.asc())
            )
            rows = list(session.scalars(base_stmt).all())
            total = len(rows)
            sliced = rows[offset : offset + limit]
            return (
                _to_doc_dto(doc_row),
                [
                    _to_chunk_dto(
                        r,
                        document_title=doc_row.title,
                        document_source_uri=doc_row.source_uri,
                    )
                    for r in sliced
                ],
                total,
            )

    def get_active_chunks_for_reindex(
        self,
        document_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> tuple[KnowledgeDocumentDTO, list[DocumentChunkDTO]]:
        with self._session_factory() as session:
            doc_row = session.get(KnowledgeDocumentORM, document_id)
            if doc_row is None:
                raise DocumentNotFoundError(document_id)
            self._assert_scope_access(
                doc_row,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
                allow_global=True,
            )
            if doc_row.status == DocumentStatus.DELETED.value:
                raise DocumentDeletedError(document_id)
            rows = list(
                session.scalars(
                    select(DocumentChunkORM)
                    .where(
                        DocumentChunkORM.document_id == document_id,
                        DocumentChunkORM.is_active.is_(True),
                    )
                    .order_by(DocumentChunkORM.chunk_index.asc())
                ).all()
            )
            return (
                _to_doc_dto(doc_row),
                [
                    _to_chunk_dto(
                        r,
                        document_title=doc_row.title,
                        document_source_uri=doc_row.source_uri,
                    )
                    for r in rows
                ],
            )

    def save_reindexed_embeddings(
        self,
        *,
        document_id: str,
        chunk_ids: Sequence[str],
        embedding_model_key: str,
        vectors: Sequence[Sequence[float]],
        embedding_dimensions: int,
        duration_ms: float = 0.0,
    ) -> KnowledgeDocumentDTO:
        with self._session_factory.begin() as session:
            doc_row = session.get(KnowledgeDocumentORM, document_id)
            if doc_row is None:
                raise DocumentNotFoundError(document_id)
            if doc_row.status == DocumentStatus.DELETED.value:
                raise DocumentDeletedError(document_id)
            now = utc_now()
            for cid, vec in zip(chunk_ids, vectors):
                blob, norm = VectorCodec.pack_float32(vec)
                existing_emb = session.scalars(
                    select(ChunkEmbeddingORM).where(
                        ChunkEmbeddingORM.chunk_id == cid,
                        ChunkEmbeddingORM.embedding_model_key == embedding_model_key,
                    )
                ).first()
                if existing_emb is not None:
                    existing_emb.dimensions = embedding_dimensions
                    existing_emb.vector_norm = norm
                    existing_emb.vector_blob = blob
                    existing_emb.created_at = now
                else:
                    session.add(
                        ChunkEmbeddingORM(
                            id=f"emb-{uuid.uuid4().hex[:12]}",
                            chunk_id=cid,
                            embedding_model_key=embedding_model_key,
                            dimensions=embedding_dimensions,
                            vector_norm=norm,
                            vector_blob=blob,
                            created_at=now,
                        )
                    )
            doc_row.updated_at = now
            session.add(
                RetrievalIngestionRunORM(
                    id=f"ing-{uuid.uuid4().hex[:12]}",
                    document_id=doc_row.id,
                    document_version=int(doc_row.active_version),
                    content_hash=doc_row.content_hash,
                    embedding_model_key=embedding_model_key,
                    status="reindexed_vectors",
                    chunks_written=0,
                    embeddings_written=len(chunk_ids),
                    duration_ms=float(duration_ms),
                    created_at=now,
                )
            )
            return _to_doc_dto(doc_row)

    def soft_delete_document(
        self,
        document_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> KnowledgeDocumentDTO:
        with self._session_factory.begin() as session:
            row = session.get(KnowledgeDocumentORM, document_id)
            if row is None:
                raise DocumentNotFoundError(document_id)
            self._assert_scope_access(
                row,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
                allow_global=False,
            )
            if row.status == DocumentStatus.DELETED.value:
                return _to_doc_dto(row)

            now = utc_now()
            row.status = DocumentStatus.DELETED.value
            row.deleted_at = now
            row.updated_at = now
            chunks = session.scalars(
                select(DocumentChunkORM).where(
                    DocumentChunkORM.document_id == document_id,
                    DocumentChunkORM.is_active.is_(True),
                )
            ).all()
            for ch in chunks:
                ch.is_active = False
            self._delete_fts_for_document(session, document_id)
            return _to_doc_dto(row)

    def has_active_documents_for_scope(
        self,
        *,
        workspace_id: str | None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        include_global: bool = False,
    ) -> bool:
        scope_clauses: list[Any] = []
        if include_global:
            scope_clauses.append(KnowledgeDocumentORM.scope == DocumentScope.GLOBAL.value)
        if workspace_id:
            scope_clauses.append(
                (KnowledgeDocumentORM.scope == DocumentScope.WORKSPACE.value)
                & (KnowledgeDocumentORM.workspace_id == workspace_id)
            )
        if workspace_id and project_id:
            scope_clauses.append(
                (KnowledgeDocumentORM.scope == DocumentScope.PROJECT.value)
                & (KnowledgeDocumentORM.workspace_id == workspace_id)
                & (KnowledgeDocumentORM.project_id == project_id)
            )
        if workspace_id and conversation_id:
            scope_clauses.append(
                (KnowledgeDocumentORM.scope == DocumentScope.CONVERSATION.value)
                & (KnowledgeDocumentORM.workspace_id == workspace_id)
                & (KnowledgeDocumentORM.conversation_id == conversation_id)
            )
        if not scope_clauses:
            return False

        with self._session_factory() as session:
            cnt = session.scalar(
                select(func.count())
                .select_from(KnowledgeDocumentORM)
                .where(
                    KnowledgeDocumentORM.status == DocumentStatus.ACTIVE.value,
                    or_(*scope_clauses),
                )
            )
            return bool(cnt and cnt > 0)

    def list_eligible_chunks_for_scope(
        self,
        *,
        workspace_id: str | None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        include_global: bool = True,
        filters: MetadataFilter | None = None,
    ) -> list[DocumentChunkDTO]:
        """SQL-enforced scope and metadata eligibility lookup (zero cross-scope leakage)."""
        scope_clauses: list[Any] = []
        if include_global:
            scope_clauses.append(DocumentChunkORM.scope == DocumentScope.GLOBAL.value)
        if workspace_id:
            scope_clauses.append(
                (DocumentChunkORM.scope == DocumentScope.WORKSPACE.value)
                & (DocumentChunkORM.workspace_id == workspace_id)
            )
        if workspace_id and project_id:
            scope_clauses.append(
                (DocumentChunkORM.scope == DocumentScope.PROJECT.value)
                & (DocumentChunkORM.workspace_id == workspace_id)
                & (DocumentChunkORM.project_id == project_id)
            )
        if workspace_id and conversation_id:
            scope_clauses.append(
                (DocumentChunkORM.scope == DocumentScope.CONVERSATION.value)
                & (DocumentChunkORM.workspace_id == workspace_id)
                & (DocumentChunkORM.conversation_id == conversation_id)
            )
        if not scope_clauses:
            return []

        with self._session_factory() as session:
            stmt = (
                select(
                    DocumentChunkORM,
                    KnowledgeDocumentORM.title,
                    KnowledgeDocumentORM.source_uri,
                )
                .join(
                    KnowledgeDocumentORM,
                    DocumentChunkORM.document_id == KnowledgeDocumentORM.id,
                )
                .where(
                    DocumentChunkORM.is_active.is_(True),
                    KnowledgeDocumentORM.status == DocumentStatus.ACTIVE.value,
                    or_(*scope_clauses),
                )
            )
            if filters is not None:
                if filters.document_ids:
                    stmt = stmt.where(
                        DocumentChunkORM.document_id.in_(tuple(filters.document_ids))
                    )
                if filters.source_types:
                    norm_types = tuple(s.strip().lower() for s in filters.source_types if s.strip())
                    if norm_types:
                        stmt = stmt.where(DocumentChunkORM.source_type.in_(norm_types))

            rows = list(
                session.execute(
                    stmt.order_by(
                        DocumentChunkORM.document_id.asc(),
                        DocumentChunkORM.chunk_index.asc(),
                    )
                ).all()
            )
            dtos = [
                _to_chunk_dto(
                    chunk_row,
                    document_title=doc_title,
                    document_source_uri=doc_uri,
                )
                for chunk_row, doc_title, doc_uri in rows
            ]

            if filters is not None:
                if filters.tags:
                    req_tags = {t.strip().lower() for t in filters.tags if t.strip()}
                    dtos = [
                        d
                        for d in dtos
                        if req_tags.issubset({t.lower() for t in d.tags})
                    ]
                if filters.metadata_equals:
                    dtos = [
                        d
                        for d in dtos
                        if all(
                            d.metadata.get(k) == v
                            for k, v in filters.metadata_equals.items()
                        )
                    ]
            return dtos

    def fts_rank_chunks(
        self,
        *,
        query: str,
        eligible_chunk_ids: set[str],
    ) -> dict[str, float]:
        """Run SQLite FTS5 BM25 ranking constrained strictly to ``eligible_chunk_ids``."""
        if not eligible_chunk_ids:
            return {}
        fts_query = sanitize_fts_query(query)
        if not fts_query:
            return {}

        id_list = list(eligible_chunk_ids)
        filtered: list[tuple[str, float]] = []
        with self._session_factory() as session:
            if not self._is_sqlite(session):
                return {}
            for start in range(0, len(id_list), 400):
                batch_ids = id_list[start : start + 400]
                placeholders = ", ".join(f":id_{i}" for i in range(len(batch_ids)))
                params: dict[str, Any] = {"q": fts_query}
                for i, cid in enumerate(batch_ids):
                    params[f"id_{i}"] = cid
                rows = session.execute(
                    text(
                        "SELECT chunk_id, bm25(document_chunks_fts, 0.0, 0.0, 2.0, 1.5, 1.0) AS rank_score "
                        "FROM document_chunks_fts "
                        f"WHERE document_chunks_fts MATCH :q AND chunk_id IN ({placeholders})"
                    ),
                    params,
                ).all()
                for cid, score in rows:
                    filtered.append((cid, abs(float(score))))

        if not filtered:
            return {}
        max_val = max(score for _, score in filtered) or 1.0
        return {cid: round(score / max_val, 4) for cid, score in filtered}

    def vector_rank_chunks(
        self,
        *,
        query_vector: Sequence[float],
        eligible_chunk_ids: set[str],
        embedding_model_key: str,
    ) -> tuple[dict[str, float], int]:
        """Compute exact cosine similarity over SQL-filtered active chunks for ``embedding_model_key``."""
        if not eligible_chunk_ids:
            return {}, 0
        q_norm = VectorCodec.l2_norm(query_vector)
        if q_norm <= 0.0:
            return {}, len(eligible_chunk_ids)

        id_list = list(eligible_chunk_ids)
        scores: dict[str, float] = {}
        found_ids: set[str] = set()
        with self._session_factory() as session:
            # Batch IN clause to remain well under SQLite variable limit
            for start in range(0, len(id_list), 500):
                batch_ids = id_list[start : start + 500]
                rows = session.scalars(
                    select(ChunkEmbeddingORM).where(
                        ChunkEmbeddingORM.chunk_id.in_(batch_ids),
                        ChunkEmbeddingORM.embedding_model_key == embedding_model_key,
                    )
                ).all()
                for emb in rows:
                    found_ids.add(emb.chunk_id)
                    if emb.dimensions != len(query_vector):
                        continue
                    chunk_vec = VectorCodec.unpack_float32(emb.vector_blob)
                    sim = VectorCodec.cosine_similarity(
                        query_vector, q_norm, chunk_vec, float(emb.vector_norm)
                    )
                    # Map cosine [-1, 1] -> [0, 1] cleanly for fusion while preserving ordering
                    scores[emb.chunk_id] = round(max(0.0, sim), 4)

        missing_count = max(0, len(eligible_chunk_ids) - len(found_ids))
        return scores, missing_count
