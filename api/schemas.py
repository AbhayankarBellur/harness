"""Validated Pydantic v2 request, response, health, and error schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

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
                "metadata": {"project": "harness-lab"},
            }
        },
    )

    title: str | None = Field(default=None, max_length=255)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class ConversationResponse(BaseModel):
    """Response payload for ``POST /v1/conversations``."""

    id: str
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
