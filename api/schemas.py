"""Validated Pydantic v2 request, response, health, and error schemas."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from db import DEFAULT_WORKSPACE_ID
from gateway import RoutingStrategy


class HealthResponse(BaseModel):
    """Basic application liveness payload."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "app_name": "Harness Lab API",
                "version": "0.2.0",
                "environment": "development",
            }
        }
    )

    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    environment: str


class ComponentStatus(BaseModel):
    """Health status of a single application or provider component."""

    status: Literal["healthy", "degraded", "unhealthy"]
    details: dict[str, Any] = Field(default_factory=dict)


class ReadinessResponse(BaseModel):
    """Granular readiness report distinguishing API, gateway, and providers."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ready",
                "request_id": "req-3f8a19c2b4e1",
                "components": {
                    "api": {"status": "healthy", "details": {"environment": "development"}},
                    "gateway": {"status": "healthy", "details": {"registered_models": 5}},
                    "provider:local_vllm": {
                        "status": "healthy",
                        "details": {"reachable": True, "models_count": 1, "latency_ms": 12.4},
                    },
                    "provider:openrouter": {
                        "status": "healthy",
                        "details": {"reachable": True, "models_count": 438, "latency_ms": 145.2},
                    },
                },
            }
        }
    )

    status: Literal["ready", "degraded", "not_ready"]
    request_id: str
    components: dict[str, ComponentStatus]


class RetrievalFiltersRequest(BaseModel):
    """Metadata and source filtering criteria for scoped retrieval."""

    model_config = ConfigDict(extra="forbid")

    document_ids: list[str] = Field(default_factory=list, max_length=100)
    source_types: list[str] = Field(default_factory=list, max_length=20)
    tags: list[str] = Field(default_factory=list, max_length=50)
    metadata_equals: dict[str, Any] = Field(default_factory=dict)


class CitationItem(BaseModel):
    """Traceable source provenance citation for injected document chunks."""

    citation_id: str
    document_id: str
    chunk_id: str
    title: str
    source_type: str
    source_uri: str | None = None
    page_number: int | None = None
    section_path: str | None = None
    char_start: int = 0
    char_end: int = 0
    chunk_index: int = 0
    score: float = 0.0


class AgentRunRequest(BaseModel):
    """Validated request payload for ``POST /v1/agent/run``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "input": "Calculate the total cost of 12 items priced at 250 each using the calculate_total tool.",
                "strategy": "deterministic",
                "provider": "local_vllm",
                "model": "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                "requires_tools": True,
                "max_output_tokens": 512,
                "metadata": {"client_ref": "demo-order-1"},
            }
        },
    )

    input: str = Field(
        ...,
        min_length=1,
        max_length=32000,
        description="User task prompt to execute through the Model Gateway.",
    )
    strategy: RoutingStrategy = Field(
        default=RoutingStrategy.DETERMINISTIC,
        description="Gateway routing strategy: deterministic, semantic, or hybrid.",
    )
    provider: Literal["local_vllm", "openrouter"] | None = Field(
        default=None,
        description="Optional provider preference/constraint.",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description="Optional model key or provider model ID preference.",
    )
    requires_tools: bool | None = Field(
        default=None,
        description="Optional hard constraint requiring tool-calling support.",
    )
    max_output_tokens: int | None = Field(
        default=None,
        ge=1,
        le=16384,
        description="Optional maximum completion token limit.",
    )
    use_retrieval: bool = Field(
        default=False,
        description="Explicitly enable scoped document retrieval injection (defaults to False).",
    )
    workspace_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional workspace scope when use_retrieval=True.",
    )
    project_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional project scope when use_retrieval=True.",
    )
    retrieval_strategy: Literal["lexical", "semantic", "hybrid"] = Field(
        default="hybrid",
        description="Retrieval strategy when use_retrieval=True.",
    )
    retrieval_top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional max chunks to consider for retrieval injection.",
    )
    retrieval_filters: RetrievalFiltersRequest | None = Field(
        default=None,
        description="Optional metadata/tag/source_type filters for retrieval.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional caller metadata attached to the execution record.",
    )

    @field_validator("input")
    @classmethod
    def _validate_non_blank_input(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("input must not be empty or whitespace only.")
        return stripped

    @field_validator("model")
    @classmethod
    def _validate_model_not_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("model must not be whitespace only.")
        return stripped


class ExcludedMessageMetadata(BaseModel):
    """Privacy-safe metadata describing a history message excluded from context."""

    id: str
    role: str
    sequence_number: int
    estimated_tokens: int
    reason: str


class ContextDiagnostics(BaseModel):
    """Model-aware context budgeting and history selection metadata."""

    workspace_id: str | None = None
    project_id: str | None = None
    project_context_included: bool = False
    project_context_tokens: int = 0
    memory_tokens: int = 0
    memories_retrieved: int = 0
    memories_selected: int = 0
    memories_excluded: int = 0
    memory_ids_used: list[str] = Field(default_factory=list)
    retrieval_tokens: int = 0
    chunks_retrieved: int = 0
    chunks_selected: int = 0
    chunks_excluded: int = 0
    retrieval_mode: str | None = None
    citations: list[CitationItem] = Field(default_factory=list)
    conversation_id: str | None = None
    selected_provider: str | None = None
    selected_model: str | None = None
    context_window: int
    total_context_budget: int
    estimated_input_tokens: int
    reserved_output_tokens: int
    safety_margin_tokens: int
    remaining_token_capacity: int
    context_utilization_pct: float
    history_messages_available: int
    history_messages_selected: int
    history_messages_excluded: int
    excluded_messages: list[ExcludedMessageMetadata] = Field(default_factory=list)
    tokens_approximate: bool = True
    estimation_method: str
    warnings: list[str] = Field(default_factory=list)
    rationale: list[str] = Field(default_factory=list)


class AgentExecutionMetadata(BaseModel):
    """Sanitized execution and routing metadata returned to API clients."""

    model_invocation_count: int = 0
    tool_invocation_count: int = 0
    tool_invoked: bool = False
    invoked_tool_names: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    routing_rationale: list[str] = Field(default_factory=list)
    rejected_models: dict[str, list[str]] = Field(default_factory=dict)
    fallback_used: bool = False
    request_metadata: dict[str, Any] = Field(default_factory=dict)
    context: ContextDiagnostics | None = None
    memory_extraction: dict[str, Any] | None = None
    citations: list[CitationItem] = Field(default_factory=list)


class AgentRunResponse(BaseModel):
    """Structured response payload returned by ``POST /v1/agent/run``."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "request_id": "req-7b9d20a1c4e2",
                "status": "completed",
                "output": "The total cost for 12 items priced at 250 each is **$3000**.",
                "selected_provider": "local_vllm",
                "selected_model": "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
                "routing_strategy": "deterministic",
                "execution_duration_ms": 642.15,
                "metadata": {
                    "model_invocation_count": 2,
                    "tool_invocation_count": 1,
                    "tool_invoked": True,
                    "invoked_tool_names": ["calculate_total"],
                    "tool_calls": [
                        {
                            "id": "chatcmpl-tool-1234",
                            "name": "calculate_total",
                            "args": {"unit_price": 250, "quantity": 12},
                        }
                    ],
                    "tool_results": [
                        {
                            "tool_call_id": "chatcmpl-tool-1234",
                            "name": "calculate_total",
                            "content": "{\"total\": 3000}",
                        }
                    ],
                    "token_usage": {
                        "input_tokens": 5704,
                        "output_tokens": 55,
                        "total_tokens": 5759,
                    },
                    "routing_rationale": [
                        "Selected local-vllm/qwen2.5-1.5b-awq (score=100.0)."
                    ],
                    "rejected_models": {},
                    "fallback_used": False,
                    "request_metadata": {"client_ref": "demo-order-1"},
                },
            }
        }
    )

    request_id: str
    status: Literal["completed"] = "completed"
    output: str
    selected_provider: str
    selected_model: str
    routing_strategy: str
    execution_duration_ms: float
    metadata: AgentExecutionMetadata


class ErrorDetail(BaseModel):
    """Normalized error body returned across all API failure statuses."""

    code: str
    category: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Consistent error envelope with request correlation ID."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "request_id": "req-91e4f0b2c810",
                "error": {
                    "code": "no_eligible_model",
                    "category": "routing",
                    "message": "No eligible model satisfies the requested constraints.",
                    "details": {
                        "rejected_models": {
                            "local-vllm/qwen2.5-1.5b-awq": ["provider='local_vllm' not allowed"]
                        }
                    },
                },
            }
        }
    )

    request_id: str
    error: ErrorDetail


# ---------------------------------------------------------------------------
# P3 Conversation Management schemas
# ---------------------------------------------------------------------------


class CreateConversationRequest(BaseModel):
    """Request payload for ``POST /v1/conversations``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "title": "Cost Calculation Session",
                "workspace_id": "ws-default",
                "project_id": "proj-123456abcdef",
                "metadata": {"client": "demo"},
            }
        },
    )

    title: str | None = Field(default=None, max_length=255)
    workspace_id: str | None = Field(default=None, min_length=1, max_length=64)
    project_id: str | None = Field(default=None, min_length=1, max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("workspace_id", "project_id")
    @classmethod
    def _validate_optional_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("Identifier must not be empty or whitespace only.")
        return stripped


class ConversationResponse(BaseModel):
    """Response payload for ``POST /v1/conversations``."""

    id: str
    workspace_id: str = DEFAULT_WORKSPACE_ID
    project_id: str | None = None
    title: str | None
    status: Literal["active", "archived"]
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationDetailResponse(ConversationResponse):
    """Conversation summary with message counts."""

    message_count: int = 0
    completed_message_count: int = 0


class ConversationListResponse(BaseModel):
    """Paginated conversation listing."""

    items: list[ConversationDetailResponse]
    total: int
    limit: int
    offset: int


class MessageItem(BaseModel):
    """Serialized conversation message."""

    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    status: Literal["completed", "failed"]
    sequence_number: int
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class MessageListResponse(BaseModel):
    """Paginated chronological message history."""

    conversation_id: str
    items: list[MessageItem]
    total: int
    limit: int
    offset: int


class SendMessageRequest(BaseModel):
    """Validated request payload for ``POST /v1/conversations/{conversation_id}/messages``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "content": "Calculate the cost of 12 items at 250 each.",
                "strategy": "deterministic",
                "provider": "local_vllm",
                "requires_tools": True,
                "max_output_tokens": 512,
                "metadata": {"turn": 1},
            }
        },
    )

    content: str = Field(..., min_length=1, max_length=32000)
    strategy: RoutingStrategy = Field(default=RoutingStrategy.DETERMINISTIC)
    provider: Literal["local_vllm", "openrouter"] | None = None
    model: str | None = Field(default=None, min_length=1, max_length=256)
    requires_tools: bool | None = None
    max_output_tokens: int | None = Field(default=None, ge=1, le=16384)
    use_memory: bool = Field(
        default=True,
        description="Whether to retrieve and inject eligible persistent memories into turn context.",
    )
    extract_memories: bool | None = Field(
        default=None,
        description="Optional per-turn override enabling/disabling post-turn memory extraction.",
    )
    use_retrieval: bool = Field(
        default=False,
        description="Explicitly enable scoped document retrieval injection for this turn (defaults to False).",
    )
    retrieval_strategy: Literal["lexical", "semantic", "hybrid"] = Field(
        default="hybrid",
        description="Retrieval strategy when use_retrieval=True.",
    )
    retrieval_top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional max chunks to consider for retrieval injection.",
    )
    retrieval_filters: RetrievalFiltersRequest | None = Field(
        default=None,
        description="Optional metadata/tag/source_type filters for retrieval.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("content must not be empty or whitespace only.")
        return stripped

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("model must not be whitespace only.")
        return stripped


class SendMessageResponse(BaseModel):
    """Multi-turn execution response from ``POST /v1/conversations/{conversation_id}/messages``."""

    request_id: str
    conversation_id: str
    status: Literal["completed"] = "completed"
    output: str
    user_message: MessageItem
    assistant_message: MessageItem
    selected_provider: str
    selected_model: str
    routing_strategy: str
    execution_duration_ms: float
    history_messages_used: int
    metadata: AgentExecutionMetadata


# ---------------------------------------------------------------------------
# P5 Workspaces & Projects schemas
# ---------------------------------------------------------------------------

_SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")


class CreateWorkspaceRequest(BaseModel):
    """Request payload for ``POST /v1/workspaces``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "name": "Research Workspace",
                "slug": "research",
                "description": "Isolated project scope for research tasks.",
                "metadata": {"team": "core"},
            }
        },
    )

    name: str = Field(..., min_length=1, max_length=255)
    slug: str | None = Field(default=None, min_length=1, max_length=64)
    description: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _validate_workspace_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("name must not be empty or whitespace only.")
        return stripped

    @field_validator("slug")
    @classmethod
    def _validate_workspace_slug(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip().lower()
        if not stripped or not _SLUG_RE.match(stripped):
            raise ValueError(
                "slug must contain lowercase alphanumeric characters and hyphens only."
            )
        return stripped


class WorkspaceResponse(BaseModel):
    """Workspace resource payload."""

    id: str
    slug: str
    name: str
    description: str | None = None
    status: Literal["active", "archived"]
    is_default: bool = False
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class WorkspaceDetailResponse(WorkspaceResponse):
    """Workspace summary with project and conversation counts."""

    project_count: int = 0
    active_project_count: int = 0
    conversation_count: int = 0


class WorkspaceListResponse(BaseModel):
    """Paginated workspace listing."""

    items: list[WorkspaceDetailResponse]
    total: int
    limit: int
    offset: int


class CreateProjectRequest(BaseModel):
    """Request payload for ``POST /v1/projects``."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "workspace_id": "ws-default",
                "name": "Pricing Assistant",
                "description": "Persistent pricing calculation rules and context.",
                "instructions": "Always show calculations clearly and express totals in INR when asked.",
                "shared_context": "Standard tax discount is 0% unless overridden by user.",
                "metadata": {"domain": "finance"},
            }
        },
    )

    workspace_id: str = Field(default=DEFAULT_WORKSPACE_ID, min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=4000)
    instructions: str | None = Field(default=None, max_length=16000)
    shared_context: str | None = Field(default=None, max_length=32000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("workspace_id", "name")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be empty or whitespace only.")
        return stripped


class UpdateProjectRequest(BaseModel):
    """Partial update payload for ``PATCH /v1/projects/{project_id}``."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=4000)
    instructions: str | None = Field(default=None, max_length=16000)
    shared_context: str | None = Field(default=None, max_length=32000)
    metadata: dict[str, Any] | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("name must not be empty or whitespace only.")
        return stripped

    @model_validator(mode="after")
    def _validate_patch_fields(self) -> UpdateProjectRequest:
        if not self.model_fields_set:
            raise ValueError("At least one updatable field must be provided.")
        if "name" in self.model_fields_set and self.name is None:
            raise ValueError("name cannot be set to null.")
        if "metadata" in self.model_fields_set and self.metadata is None:
            raise ValueError("metadata cannot be set to null.")
        return self


class ProjectResponse(BaseModel):
    """Project resource payload."""

    id: str
    workspace_id: str
    name: str
    description: str | None = None
    instructions: str | None = None
    shared_context: str | None = None
    status: Literal["active", "archived"]
    created_at: datetime
    updated_at: datetime
    archived_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProjectDetailResponse(ProjectResponse):
    """Project summary with conversation counts."""

    conversation_count: int = 0
    active_conversation_count: int = 0


class ProjectListResponse(BaseModel):
    """Paginated project listing."""

    items: list[ProjectDetailResponse]
    total: int
    limit: int
    offset: int


class AssignConversationProjectRequest(BaseModel):
    """Request payload for ``PUT /v1/conversations/{conversation_id}/project``."""

    model_config = ConfigDict(extra="forbid")

    project_id: str = Field(..., min_length=1, max_length=64)

    @field_validator("project_id")
    @classmethod
    def _validate_project_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("project_id must not be empty or whitespace only.")
        return stripped


# ---------------------------------------------------------------------------
# P6 Persistent Memory schemas
# ---------------------------------------------------------------------------

MemoryCategoryLiteral = Literal[
    "durable_fact",
    "user_preference",
    "decision",
    "goal_project",
    "technical_knowledge",
    "workflow_state",
]
MemoryScopeLiteral = Literal["global", "workspace", "project", "conversation"]


class CreateMemoryRequest(BaseModel):
    """Request payload for ``POST /v1/memories``."""

    model_config = ConfigDict(extra="forbid")

    category: MemoryCategoryLiteral
    scope: MemoryScopeLiteral
    workspace_id: str | None = Field(default=None, min_length=1, max_length=64)
    project_id: str | None = Field(default=None, min_length=1, max_length=64)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=64)
    content: str = Field(..., min_length=1, max_length=4000)
    canonical_key: str | None = Field(default=None, min_length=1, max_length=120)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    expires_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def _validate_memory_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("content must not be empty or whitespace only.")
        return stripped


class UpdateMemoryRequest(BaseModel):
    """Manual correction payload for ``PATCH /v1/memories/{memory_id}``."""

    model_config = ConfigDict(extra="forbid")

    content: str | None = Field(default=None, min_length=1, max_length=4000)
    category: MemoryCategoryLiteral | None = None
    canonical_key: str | None = Field(default=None, min_length=1, max_length=120)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    expires_at: datetime | None = None
    metadata: dict[str, Any] | None = None

    @field_validator("content")
    @classmethod
    def _validate_content_patch(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("content must not be empty or whitespace only.")
        return stripped

    @model_validator(mode="after")
    def _validate_non_empty_patch(self) -> UpdateMemoryRequest:
        if not self.model_fields_set:
            raise ValueError("At least one updatable field must be provided.")
        if "content" in self.model_fields_set and self.content is None:
            raise ValueError("content cannot be set to null.")
        if "category" in self.model_fields_set and self.category is None:
            raise ValueError("category cannot be set to null.")
        return self


class MemoryResponse(BaseModel):
    """Persistent memory resource payload."""

    id: str
    category: MemoryCategoryLiteral
    scope: MemoryScopeLiteral
    workspace_id: str | None = None
    project_id: str | None = None
    conversation_id: str | None = None
    owner_user_id: str | None = None
    canonical_key: str
    content: str
    confidence: float
    status: Literal["active", "superseded", "deleted"]
    superseded_by_id: str | None = None
    version: int
    source_type: Literal["deterministic", "model_extracted", "manual"]
    source_conversation_id: str | None = None
    source_message_id: str | None = None
    created_at: datetime
    updated_at: datetime
    last_accessed_at: datetime | None = None
    expires_at: datetime | None = None
    deleted_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryListResponse(BaseModel):
    """Paginated memory search / list response."""

    items: list[MemoryResponse]
    total: int
    limit: int
    offset: int


class MemoryVersionItem(BaseModel):
    """Historical snapshot of a memory's revision."""

    id: str
    memory_id: str
    version: int
    content: str
    category: str
    confidence: float
    change_reason: str
    source_conversation_id: str | None = None
    source_message_id: str | None = None
    created_at: datetime


class MemoryProvenanceResponse(BaseModel):
    """Memory detail with complete revision lineage and supersession links."""

    memory: MemoryResponse
    versions: list[MemoryVersionItem]
    superseded_memories: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# P7 Retrieval Infrastructure schemas
# ---------------------------------------------------------------------------

DocumentScopeLiteral = Literal["global", "workspace", "project", "conversation"]
DocumentSourceTypeLiteral = Literal[
    "text", "markdown", "json", "csv", "html", "code", "pdf", "docx"
]


class IngestDocumentRequest(BaseModel):
    """Request payload for ``POST /v1/documents``."""

    model_config = ConfigDict(extra="forbid")

    scope: DocumentScopeLiteral = "project"
    workspace_id: str | None = Field(default=None, min_length=1, max_length=64)
    project_id: str | None = Field(default=None, min_length=1, max_length=64)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=64)
    external_source_key: str | None = Field(default=None, min_length=1, max_length=255)
    title: str | None = Field(default=None, min_length=1, max_length=512)
    source_type: DocumentSourceTypeLiteral | None = None
    filename: str | None = Field(default=None, min_length=1, max_length=255)
    mime_type: str | None = Field(default=None, min_length=1, max_length=128)
    source_uri: str | None = Field(default=None, max_length=1000)
    content: str = Field(..., min_length=1, max_length=2_000_000)
    tags: list[str] = Field(default_factory=list, max_length=50)
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_size_tokens: int | None = Field(default=None, ge=32, le=4096)
    chunk_overlap_tokens: int | None = Field(default=None, ge=0, le=1024)
    force_reindex: bool = False

    @field_validator("content")
    @classmethod
    def _validate_doc_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be empty or whitespace only.")
        return value

    @model_validator(mode="after")
    def _validate_overlap(self) -> IngestDocumentRequest:
        if (
            self.chunk_size_tokens is not None
            and self.chunk_overlap_tokens is not None
            and self.chunk_overlap_tokens >= self.chunk_size_tokens
        ):
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens.")
        return self


class DocumentResponse(BaseModel):
    """Ingested knowledge document metadata resource."""

    id: str
    scope: DocumentScopeLiteral
    workspace_id: str | None = None
    project_id: str | None = None
    conversation_id: str | None = None
    external_source_key: str | None = None
    title: str
    source_type: str
    source_uri: str | None = None
    mime_type: str | None = None
    content_hash: str
    chunk_count: int
    active_version: int
    status: Literal["active", "indexing", "failed", "deleted"]
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    deleted_at: datetime | None = None


class IngestionRunItem(BaseModel):
    """Audit record for a single document ingestion or re-indexing run."""

    id: str
    document_id: str
    document_version: int
    content_hash: str
    embedding_model_key: str | None = None
    status: str
    chunks_written: int
    embeddings_written: int
    error_category: str | None = None
    error_message: str | None = None
    duration_ms: float
    created_at: datetime


class DocumentDetailResponse(BaseModel):
    """Document detail including recent ingestion runs."""

    document: DocumentResponse
    ingestion_runs: list[IngestionRunItem] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Paginated listing of ingested documents."""

    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class DocumentIngestResponse(BaseModel):
    """Response returned by ``POST /v1/documents``, ``upload``, and ``reindex``."""

    document: DocumentResponse
    ingestion_status: Literal["created", "updated_reindexed", "skipped_unchanged"]
    chunks_written: int
    embeddings_written: int
    embedding_model_key: str
    is_neural_embedding: bool
    warnings: list[str] = Field(default_factory=list)


class DocumentChunkItem(BaseModel):
    """Persisted document chunk with provenance spans."""

    id: str
    document_id: str
    document_title: str
    document_source_uri: str | None = None
    scope: DocumentScopeLiteral
    workspace_id: str | None = None
    project_id: str | None = None
    conversation_id: str | None = None
    document_version: int
    chunk_index: int
    content: str
    content_hash: str
    token_count: int
    char_start: int
    char_end: int
    page_number: int | None = None
    section_path: str | None = None
    source_type: str
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    is_active: bool
    created_at: datetime


class ChunkListResponse(BaseModel):
    """Paginated listing of active chunks belonging to one document."""

    document_id: str
    items: list[DocumentChunkItem]
    total: int
    limit: int
    offset: int


class RetrievalSearchRequest(BaseModel):
    """Request payload for ``POST /v1/retrieval/search``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=4000)
    workspace_id: str | None = Field(default=None, min_length=1, max_length=64)
    project_id: str | None = Field(default=None, min_length=1, max_length=64)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=64)
    include_global: bool = True
    strategy: Literal["lexical", "semantic", "hybrid"] = "hybrid"
    rerank: bool = True
    top_k: int = Field(default=5, ge=1, le=50)
    max_chunks_per_document: int | None = Field(default=None, ge=1, le=20)
    filters: RetrievalFiltersRequest | None = None

    @field_validator("query")
    @classmethod
    def _validate_search_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be empty or whitespace only.")
        return stripped


class RetrievalSearchItem(BaseModel):
    """Ranked chunk hit returned by ``POST /v1/retrieval/search``."""

    chunk: DocumentChunkItem
    citation: CitationItem
    score: float
    lexical_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    retrieval_sources: list[str] = Field(default_factory=list)


class RetrievalSearchResponse(BaseModel):
    """Ranked retrieval results and strategy diagnostics."""

    items: list[RetrievalSearchItem]
    total_candidates_scanned: int
    strategy_requested: Literal["lexical", "semantic", "hybrid"]
    strategy_used: str
    embedding_model_key: str | None = None
    is_neural_embedding: bool = False
    reranked: bool = False
    latency_ms: float
    warnings: list[str] = Field(default_factory=list)
