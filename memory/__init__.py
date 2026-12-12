"""Harness Lab P6 Persistent Memory Engine package."""

from .engine import MemoryEngine
from .extractor import (
    DeterministicMemoryExtractor,
    ModelAssistedMemoryExtractor,
    is_assistant_suggestion,
)
from .repository import (
    MemoryRepository,
    compute_content_hash,
    normalize_canonical_key,
    sanitize_fts_query,
)
from .retriever import MemoryRetriever
from .types import (
    CATEGORY_MIN_CONFIDENCE,
    ExtractionBatchSummary,
    ExtractionModeLiteral,
    MemoryCandidate,
    MemoryDeletedError,
    MemoryDTO,
    MemoryNotFoundError,
    MemoryProvenanceDTO,
    MemoryScopeError,
    MemorySupersededError,
    MemoryVersionDTO,
    RetrievalResult,
    ScoredMemory,
    SignalClassification,
)

__all__ = [
    "CATEGORY_MIN_CONFIDENCE",
    "DeterministicMemoryExtractor",
    "ExtractionBatchSummary",
    "ExtractionModeLiteral",
    "MemoryCandidate",
    "MemoryDTO",
    "MemoryDeletedError",
    "MemoryEngine",
    "MemoryNotFoundError",
    "MemoryProvenanceDTO",
    "MemoryRepository",
    "MemoryRetriever",
    "MemoryScopeError",
    "MemorySupersededError",
    "MemoryVersionDTO",
    "ModelAssistedMemoryExtractor",
    "RetrievalResult",
    "ScoredMemory",
    "SignalClassification",
    "compute_content_hash",
    "is_assistant_suggestion",
    "normalize_canonical_key",
    "sanitize_fts_query",
]
