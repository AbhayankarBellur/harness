"""Typed domain contracts, DTOs, extraction schemas, and errors for P6 Persistent Memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from db import MemoryCategory, MemoryScope, MemorySourceType, MemoryStatus

ExtractionModeLiteral = Literal["deterministic", "hybrid", "model", "off"]

CATEGORY_MIN_CONFIDENCE: dict[MemoryCategory, float] = {
    MemoryCategory.DURABLE_FACT: 0.70,
    MemoryCategory.USER_PREFERENCE: 0.75,
    MemoryCategory.DECISION: 0.75,
    MemoryCategory.GOAL_PROJECT: 0.70,
    MemoryCategory.TECHNICAL_KNOWLEDGE: 0.70,
    MemoryCategory.WORKFLOW_STATE: 0.65,
}


class MemoryNotFoundError(LookupError):
    """Raised when a requested memory ID does not exist."""

    def __init__(self, memory_id: str) -> None:
        super().__init__(f"Memory {memory_id!r} was not found.")
        self.memory_id = memory_id


class MemoryDeletedError(RuntimeError):
    """Raised when attempting to mutate a soft-deleted memory."""

    def __init__(self, memory_id: str) -> None:
        super().__init__(
            f"Memory {memory_id!r} has been deleted and cannot be updated."
        )
        self.memory_id = memory_id


class MemorySupersededError(RuntimeError):
    """Raised when attempting to update an already superseded memory directly."""

    def __init__(self, memory_id: str, superseded_by_id: str | None = None) -> None:
        super().__init__(
            f"Memory {memory_id!r} was superseded and should not be edited directly."
        )
        self.memory_id = memory_id
        self.superseded_by_id = superseded_by_id


class MemoryScopeError(ValueError):
    """Raised when memory scope targets or cross-workspace links are invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


@dataclass(frozen=True)
class MemoryDTO:
    """Storage-agnostic persistent memory representation."""

    id: str
    category: str
    scope: str
    workspace_id: str | None
    project_id: str | None
    conversation_id: str | None
    owner_user_id: str | None
    canonical_key: str
    content: str
    content_hash: str
    confidence: float
    status: str
    superseded_by_id: str | None
    version: int
    source_type: str
    source_conversation_id: str | None
    source_message_id: str | None
    created_at: datetime
    updated_at: datetime
    last_accessed_at: datetime | None = None
    expires_at: datetime | None = None
    deleted_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryVersionDTO:
    """Immutable revision entry for a persistent memory."""

    id: str
    memory_id: str
    version: int
    content: str
    category: str
    confidence: float
    change_reason: str
    source_conversation_id: str | None
    source_message_id: str | None
    created_at: datetime


@dataclass(frozen=True)
class MemoryProvenanceDTO:
    """Complete lineage and revision history of a single memory."""

    memory: MemoryDTO
    versions: list[MemoryVersionDTO]
    superseded_memories: list[str] = field(default_factory=list)


class SignalClassification(str, Enum):
    """Source epistemic distinction enforced during memory extraction."""

    USER_ASSERTION = "user_assertion"
    USER_CONFIRMED_DECISION = "user_confirmed_decision"
    TOOL_VERIFIED_FACT = "tool_verified_fact"
    ASSISTANT_SUGGESTION = "assistant_suggestion"
    ASSISTANT_CONCLUSION = "assistant_conclusion"


@dataclass(frozen=True)
class MemoryCandidate:
    """Validated candidate memory produced before persistence/dedup."""

    category: MemoryCategory
    content: str
    canonical_key: str
    confidence: float
    signal_type: SignalClassification
    scope: MemoryScope | None = None
    ttl_days: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExtractionBatchSummary:
    """Privacy-safe summary of one post-turn extraction run."""

    status: Literal["completed", "skipped_idempotent", "skipped_off", "failed"]
    extractor_mode: str
    memories_created: int = 0
    memories_updated: int = 0
    memories_superseded: int = 0
    memories_deduplicated: int = 0
    error_category: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class ScoredMemory:
    """Memory candidate scored for relevance and scope specificity."""

    memory: MemoryDTO
    score: float
    lexical_relevance: float
    scope_specificity: float
    recency_score: float
    confidence_score: float
    retrieval_method: str


@dataclass(frozen=True)
class RetrievalResult:
    """Result returned by ``MemoryRetriever.retrieve``."""

    selected: list[ScoredMemory]
    total_candidates_scanned: int
    method: str
    warnings: list[str] = field(default_factory=list)


class ModelCandidateSchema(BaseModel):
    """Single item schema returned by model-assisted extraction."""

    category: Literal[
        "durable_fact",
        "user_preference",
        "decision",
        "goal_project",
        "technical_knowledge",
        "workflow_state",
    ]
    signal_type: Literal[
        "user_assertion",
        "user_confirmed_decision",
        "assistant_suggestion",
        "assistant_conclusion",
    ] = "user_assertion"
    canonical_key: str = Field(..., min_length=2, max_length=120)
    content: str = Field(..., min_length=4, max_length=1000)
    confidence: float = Field(..., ge=0.0, le=1.0)
    workspace_scoped: bool = False


class ModelExtractionResponseSchema(BaseModel):
    """Structured JSON container validated from optional model-assisted extraction."""

    memories: list[ModelCandidateSchema] = Field(default_factory=list)
