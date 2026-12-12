"""Typed domain contracts, DTOs, filters, citations, and errors for P7 Retrieval Infrastructure."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from db import DocumentScope, DocumentSourceType, DocumentStatus

RetrievalStrategyLiteral = Literal["lexical", "semantic", "hybrid"]


class DocumentNotFoundError(LookupError):
    """Raised when a requested knowledge document ID does not exist."""

    def __init__(self, document_id: str) -> None:
        super().__init__(f"Document {document_id!r} was not found.")
        self.document_id = document_id


class DocumentDeletedError(RuntimeError):
    """Raised when attempting to re-index or mutate a soft-deleted document."""

    def __init__(self, document_id: str) -> None:
        super().__init__(
            f"Document {document_id!r} has been deleted and cannot be modified."
        )
        self.document_id = document_id


class DocumentScopeError(ValueError):
    """Raised when document scope targets or cross-workspace links are invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class DocumentParseError(ValueError):
    """Raised when an input document cannot be parsed or contains invalid content."""

    def __init__(self, message: str, *, code: str = "document_parse_error") -> None:
        super().__init__(message)
        self.code = code


class UnsupportedMediaTypeError(ValueError):
    """Raised when no parser supports the submitted media/file type."""

    def __init__(self, media_type: str, detail: str | None = None) -> None:
        msg = f"Unsupported document type {media_type!r}."
        if detail:
            msg = f"{msg} {detail}"
        super().__init__(msg)
        self.media_type = media_type


class EmbeddingProviderError(RuntimeError):
    """Raised when an embedding provider request fails or is misconfigured."""

    def __init__(
        self,
        message: str,
        *,
        category: str = "provider_error",
        provider: str | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.provider = provider


class RetrievalStrategyError(RuntimeError):
    """Raised when a strictly requested retrieval mode (e.g., semantic) cannot run."""

    def __init__(self, message: str, *, code: str = "retrieval_unavailable") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ParsedSegment:
    """Single structural slice extracted by a document parser with exact offsets."""

    text: str
    char_start: int
    char_end: int
    page_number: int | None = None
    section_path: str | None = None


@dataclass(frozen=True)
class NormalizedParsedDocument:
    """Normalized text plus ordered structural segments produced by a parser."""

    title: str
    source_type: str
    mime_type: str
    normalized_text: str
    segments: tuple[ParsedSegment, ...]
    page_count: int | None = None
    extracted_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkDraft:
    """Unpersisted chunk produced by ``StructureAwareChunker``."""

    chunk_index: int
    content: str
    content_hash: str
    token_count: int
    char_start: int
    char_end: int
    page_number: int | None = None
    section_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class KnowledgeDocumentDTO:
    """Storage-agnostic representation of an ingested knowledge document."""

    id: str
    scope: str
    workspace_id: str | None
    project_id: str | None
    conversation_id: str | None
    external_source_key: str | None
    title: str
    source_type: str
    source_uri: str | None
    mime_type: str | None
    content_hash: str
    chunk_count: int
    active_version: int
    status: str
    tags: list[str]
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None = None


@dataclass(frozen=True)
class DocumentChunkDTO:
    """Storage-agnostic representation of a persisted document chunk."""

    id: str
    document_id: str
    document_title: str
    document_source_uri: str | None
    scope: str
    workspace_id: str | None
    project_id: str | None
    conversation_id: str | None
    document_version: int
    chunk_index: int
    content: str
    content_hash: str
    token_count: int
    char_start: int
    char_end: int
    page_number: int | None
    section_path: str | None
    source_type: str
    tags: list[str]
    metadata: dict[str, Any]
    is_active: bool
    created_at: datetime


@dataclass(frozen=True)
class IngestionRunDTO:
    """Audit summary of a document ingestion or re-indexing attempt."""

    id: str
    document_id: str
    document_version: int
    content_hash: str
    embedding_model_key: str | None
    status: str
    chunks_written: int
    embeddings_written: int
    error_category: str | None
    error_message: str | None
    duration_ms: float
    created_at: datetime


@dataclass(frozen=True)
class IngestionResult:
    """Result returned after ingesting or re-indexing a document."""

    document: KnowledgeDocumentDTO
    ingestion_status: Literal["created", "updated_reindexed", "skipped_unchanged"]
    chunks_written: int
    embeddings_written: int
    embedding_model_key: str
    is_neural_embedding: bool
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MetadataFilter:
    """Caller-supplied SQL/metadata filter predicates for scoped retrieval."""

    document_ids: tuple[str, ...] = ()
    source_types: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    metadata_equals: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedChunk:
    """Ranked chunk with granular scoring breakdown and provenance."""

    chunk: DocumentChunkDTO
    score: float
    lexical_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    retrieval_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Citation:
    """Structured traceable citation attached to context diagnostics and API responses."""

    citation_id: str
    document_id: str
    chunk_id: str
    title: str
    source_type: str
    source_uri: str | None
    page_number: int | None
    section_path: str | None
    char_start: int
    char_end: int
    chunk_index: int
    score: float


@dataclass(frozen=True)
class RetrievalSearchResult:
    """Complete search output returned by ``RetrievalEngine.search``."""

    items: list[RetrievedChunk]
    total_candidates_scanned: int
    strategy_requested: RetrievalStrategyLiteral
    strategy_used: str
    embedding_model_key: str | None
    is_neural_embedding: bool
    reranked: bool
    latency_ms: float
    warnings: list[str] = field(default_factory=list)


__all__ = [
    "ChunkDraft",
    "Citation",
    "DocumentChunkDTO",
    "DocumentDeletedError",
    "DocumentNotFoundError",
    "DocumentParseError",
    "DocumentScope",
    "DocumentScopeError",
    "DocumentSourceType",
    "DocumentStatus",
    "EmbeddingProviderError",
    "IngestionResult",
    "IngestionRunDTO",
    "KnowledgeDocumentDTO",
    "MetadataFilter",
    "NormalizedParsedDocument",
    "ParsedSegment",
    "RetrievalSearchResult",
    "RetrievalStrategyError",
    "RetrievalStrategyLiteral",
    "RetrievedChunk",
    "UnsupportedMediaTypeError",
]
