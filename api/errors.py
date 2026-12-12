"""HTTP error mapping and safe secret-redacted exception responses."""

from __future__ import annotations

from typing import Any

from fastapi import status

from context import ContextBudgetError
from db import (
    ContextLimitExceededError,
    ConversationArchivedError,
    ConversationNotFoundError,
    CrossWorkspaceAssociationError,
    ProjectArchivedError,
    ProjectConflictError,
    ProjectNotFoundError,
    WorkspaceArchivedError,
    WorkspaceConflictError,
    WorkspaceNotFoundError,
)
from gateway import (
    BudgetExceededError,
    ClassificationError,
    ErrorCategory,
    GatewayError,
    ProviderExecutionError,
    RoutingError,
    redact_gateway_secrets,
)
from memory import (
    MemoryDeletedError,
    MemoryNotFoundError,
    MemoryScopeError,
    MemorySupersededError,
)
from retrieval import (
    DocumentDeletedError,
    DocumentNotFoundError,
    DocumentParseError,
    DocumentScopeError,
    EmbeddingProviderError,
    RetrievalStrategyError,
    UnsupportedMediaTypeError,
)

from .schemas import ErrorDetail, ErrorResponse


class PayloadTooLargeError(ValueError):
    """Raised when an uploaded file exceeds configured maximum payload size."""

    def __init__(self, actual_bytes: int, max_bytes: int) -> None:
        super().__init__(
            f"Uploaded payload size ({actual_bytes} bytes) exceeds limit ({max_bytes} bytes)."
        )
        self.actual_bytes = actual_bytes
        self.max_bytes = max_bytes


class APIRequestTimeoutError(RuntimeError):
    """Raised when an API request exceeds the configured wall-clock timeout."""

    def __init__(self, timeout_seconds: float) -> None:
        super().__init__(
            f"Agent request exceeded API timeout of {timeout_seconds:.1f}s."
        )
        self.timeout_seconds = timeout_seconds


class ServiceNotReadyError(RuntimeError):
    """Raised when the API service or Model Gateway is not initialized."""


def _sanitize_details(value: Any) -> Any:
    if isinstance(value, str):
        return redact_gateway_secrets(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_details(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_details(v) for v in value]
    return value


def map_exception_to_http(
    exc: BaseException,
    *,
    request_id: str,
) -> tuple[int, ErrorResponse]:
    """Map internal/gateway exceptions into safe HTTP status codes and payloads."""
    if isinstance(exc, APIRequestTimeoutError):
        return (
            status.HTTP_504_GATEWAY_TIMEOUT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="request_timeout",
                    category=ErrorCategory.TIMEOUT.value,
                    message=str(exc),
                ),
            ),
        )

    if isinstance(exc, ServiceNotReadyError):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="service_unavailable",
                    category="availability",
                    message=redact_gateway_secrets(str(exc)),
                ),
            ),
        )

    if isinstance(exc, ConversationNotFoundError):
        return (
            status.HTTP_404_NOT_FOUND,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="conversation_not_found",
                    category="not_found",
                    message=redact_gateway_secrets(str(exc)),
                    details={"conversation_id": exc.conversation_id},
                ),
            ),
        )

    if isinstance(exc, WorkspaceNotFoundError):
        return (
            status.HTTP_404_NOT_FOUND,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="workspace_not_found",
                    category="not_found",
                    message=redact_gateway_secrets(str(exc)),
                    details={"workspace_id": exc.workspace_id},
                ),
            ),
        )

    if isinstance(exc, WorkspaceArchivedError):
        return (
            status.HTTP_409_CONFLICT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="workspace_archived",
                    category="conflict",
                    message=redact_gateway_secrets(str(exc)),
                    details={"workspace_id": exc.workspace_id},
                ),
            ),
        )

    if isinstance(exc, WorkspaceConflictError):
        return (
            status.HTTP_409_CONFLICT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="workspace_slug_conflict",
                    category="conflict",
                    message=redact_gateway_secrets(str(exc)),
                    details={"slug": exc.slug},
                ),
            ),
        )

    if isinstance(exc, ProjectNotFoundError):
        return (
            status.HTTP_404_NOT_FOUND,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="project_not_found",
                    category="not_found",
                    message=redact_gateway_secrets(str(exc)),
                    details={"project_id": exc.project_id},
                ),
            ),
        )

    if isinstance(exc, ProjectArchivedError):
        return (
            status.HTTP_409_CONFLICT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="project_archived",
                    category="conflict",
                    message=redact_gateway_secrets(str(exc)),
                    details={"project_id": exc.project_id},
                ),
            ),
        )

    if isinstance(exc, ProjectConflictError):
        return (
            status.HTTP_409_CONFLICT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="project_name_conflict",
                    category="conflict",
                    message=redact_gateway_secrets(str(exc)),
                    details={"workspace_id": exc.workspace_id, "name": exc.name},
                ),
            ),
        )

    if isinstance(exc, CrossWorkspaceAssociationError):
        details: dict[str, Any] = {
            "conversation_workspace_id": exc.conversation_workspace_id,
            "project_id": exc.project_id,
            "project_workspace_id": exc.project_workspace_id,
        }
        if exc.conversation_id is not None:
            details["conversation_id"] = exc.conversation_id
        return (
            status.HTTP_409_CONFLICT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="cross_workspace_mismatch",
                    category="conflict",
                    message=redact_gateway_secrets(str(exc)),
                    details=details,
                ),
            ),
        )

    if isinstance(exc, MemoryNotFoundError):
        return (
            status.HTTP_404_NOT_FOUND,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="memory_not_found",
                    category="not_found",
                    message=redact_gateway_secrets(str(exc)),
                    details={"memory_id": exc.memory_id},
                ),
            ),
        )

    if isinstance(exc, MemoryDeletedError):
        return (
            status.HTTP_409_CONFLICT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="memory_deleted",
                    category="conflict",
                    message=redact_gateway_secrets(str(exc)),
                    details={"memory_id": exc.memory_id},
                ),
            ),
        )

    if isinstance(exc, MemorySupersededError):
        return (
            status.HTTP_409_CONFLICT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="memory_superseded",
                    category="conflict",
                    message=redact_gateway_secrets(str(exc)),
                    details={
                        "memory_id": exc.memory_id,
                        "superseded_by_id": exc.superseded_by_id,
                    },
                ),
            ),
        )

    if isinstance(exc, MemoryScopeError):
        return (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="invalid_memory_scope",
                    category="validation",
                    message=redact_gateway_secrets(str(exc)),
                ),
            ),
        )

    if isinstance(exc, DocumentNotFoundError):
        return (
            status.HTTP_404_NOT_FOUND,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="document_not_found",
                    category="not_found",
                    message=redact_gateway_secrets(str(exc)),
                    details={"document_id": exc.document_id},
                ),
            ),
        )

    if isinstance(exc, DocumentDeletedError):
        return (
            status.HTTP_409_CONFLICT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="document_deleted",
                    category="conflict",
                    message=redact_gateway_secrets(str(exc)),
                    details={"document_id": exc.document_id},
                ),
            ),
        )

    if isinstance(exc, DocumentScopeError):
        return (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="invalid_document_scope",
                    category="validation",
                    message=redact_gateway_secrets(str(exc)),
                ),
            ),
        )

    if isinstance(exc, PayloadTooLargeError):
        return (
            status.HTTP_413_CONTENT_TOO_LARGE,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="payload_too_large",
                    category="validation",
                    message=redact_gateway_secrets(str(exc)),
                    details={
                        "actual_bytes": exc.actual_bytes,
                        "max_bytes": exc.max_bytes,
                    },
                ),
            ),
        )

    if isinstance(exc, UnsupportedMediaTypeError):
        return (
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="unsupported_media_type",
                    category="validation",
                    message=redact_gateway_secrets(str(exc)),
                    details={"media_type": exc.media_type},
                ),
            ),
        )

    if isinstance(exc, DocumentParseError):
        return (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code=exc.code,
                    category="validation",
                    message=redact_gateway_secrets(str(exc)),
                ),
            ),
        )

    if isinstance(exc, RetrievalStrategyError):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code=exc.code,
                    category="retrieval",
                    message=redact_gateway_secrets(str(exc)),
                ),
            ),
        )

    if isinstance(exc, EmbeddingProviderError):
        http_status = (
            status.HTTP_504_GATEWAY_TIMEOUT
            if exc.category == ErrorCategory.TIMEOUT.value
            else status.HTTP_503_SERVICE_UNAVAILABLE
            if exc.category == ErrorCategory.AUTH.value
            else status.HTTP_502_BAD_GATEWAY
        )
        return (
            http_status,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="embedding_provider_error",
                    category=exc.category,
                    message=redact_gateway_secrets(str(exc)),
                    details={"provider": exc.provider} if exc.provider else {},
                ),
            ),
        )

    if isinstance(exc, ConversationArchivedError):
        return (
            status.HTTP_409_CONFLICT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="conversation_archived",
                    category="conflict",
                    message=redact_gateway_secrets(str(exc)),
                    details={"conversation_id": exc.conversation_id},
                ),
            ),
        )

    if isinstance(exc, ContextLimitExceededError):
        return (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="context_limit_exceeded",
                    category="context_limit",
                    message=redact_gateway_secrets(str(exc)),
                    details={
                        "message_count": exc.message_count,
                        "max_history_messages": exc.max_messages,
                    },
                ),
            ),
        )

    if isinstance(exc, ContextBudgetError):
        return (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="context_budget_exceeded",
                    category="context_budget",
                    message=redact_gateway_secrets(str(exc)),
                    details={
                        "required_tokens": exc.required_tokens,
                        "available_input_tokens": exc.available_input_tokens,
                        "context_window": exc.context_window,
                    },
                ),
            ),
        )

    if isinstance(exc, RoutingError):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="no_eligible_model",
                    category=exc.category.value,
                    message=redact_gateway_secrets(str(exc)),
                    details={"rejected_models": _sanitize_details(exc.rejected_models)},
                ),
            ),
        )

    if isinstance(exc, BudgetExceededError):
        return (
            status.HTTP_429_TOO_MANY_REQUESTS,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="generation_budget_exhausted",
                    category=exc.category.value,
                    message=redact_gateway_secrets(str(exc)),
                    details={"used": exc.used, "limit": exc.limit},
                ),
            ),
        )

    if isinstance(exc, ClassificationError):
        return (
            status.HTTP_502_BAD_GATEWAY,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="semantic_classification_failed",
                    category=exc.category.value,
                    message=redact_gateway_secrets(str(exc)),
                ),
            ),
        )

    if isinstance(exc, ProviderExecutionError):
        http_status, code = _provider_category_to_http(exc.category)
        details: dict[str, Any] = {}
        if exc.provider:
            details["provider"] = exc.provider
        if exc.model_id:
            details["model"] = exc.model_id
        return (
            http_status,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code=code,
                    category=exc.category.value,
                    message=redact_gateway_secrets(str(exc)),
                    details=details,
                ),
            ),
        )

    if isinstance(exc, GatewayError):
        return (
            status.HTTP_502_BAD_GATEWAY,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="gateway_error",
                    category=exc.category.value,
                    message=redact_gateway_secrets(str(exc)),
                ),
            ),
        )

    if isinstance(exc, ValueError):
        return (
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            ErrorResponse(
                request_id=request_id,
                error=ErrorDetail(
                    code="validation_error",
                    category="validation",
                    message=redact_gateway_secrets(str(exc)),
                ),
            ),
        )

    return (
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        ErrorResponse(
            request_id=request_id,
            error=ErrorDetail(
                code="internal_server_error",
                category="internal",
                message="An unexpected internal error occurred.",
            ),
        ),
    )


def _provider_category_to_http(category: ErrorCategory) -> tuple[int, str]:
    if category == ErrorCategory.TIMEOUT:
        return status.HTTP_504_GATEWAY_TIMEOUT, "provider_timeout"
    if category == ErrorCategory.AUTH:
        return status.HTTP_503_SERVICE_UNAVAILABLE, "provider_auth_error"
    if category == ErrorCategory.RATE_LIMIT:
        return status.HTTP_429_TOO_MANY_REQUESTS, "provider_rate_limited"
    if category == ErrorCategory.BUDGET:
        return status.HTTP_503_SERVICE_UNAVAILABLE, "provider_quota_exceeded"
    if category in (ErrorCategory.CONNECTION, ErrorCategory.SERVER):
        return status.HTTP_502_BAD_GATEWAY, "provider_unavailable"
    if category == ErrorCategory.INVALID_REQUEST:
        return status.HTTP_502_BAD_GATEWAY, "provider_rejected_request"
    return status.HTTP_502_BAD_GATEWAY, "provider_execution_failed"
