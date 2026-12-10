"""FastAPI route definitions delegating strictly to ``AgentAPIService``."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import JSONResponse

from .schemas import (
    AgentRunRequest,
    AgentRunResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationResponse,
    CreateConversationRequest,
    ErrorResponse,
    HealthResponse,
    MessageListResponse,
    ReadinessResponse,
    SendMessageRequest,
    SendMessageResponse,
)
from .service import AgentAPIService

router = APIRouter()


def _get_service(request: Request) -> AgentAPIService:
    return request.app.state.service


def _get_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "req-unknown")


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Application liveness check",
    description="Returns basic API liveness status independent of model providers.",
)
async def health(request: Request) -> HealthResponse:
    return _get_service(request).get_health()


@router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    tags=["Health"],
    summary="Application and provider readiness check",
    description=(
        "Checks API initialization, database connectivity, ModelGateway readiness, "
        "and configured provider connectivity via non-generative /models probes."
    ),
    responses={
        503: {
            "model": ReadinessResponse,
            "description": "Application, database, gateway, or all providers are unavailable.",
        }
    },
)
async def readiness(request: Request) -> JSONResponse:
    request_id = _get_request_id(request)
    status_code, payload = await _get_service(request).get_readiness(
        request_id=request_id
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@router.post(
    "/v1/agent/run",
    response_model=AgentRunResponse,
    tags=["Agent"],
    summary="Execute an agent task through the Model Gateway",
    description=(
        "Routes the prompt using deterministic, semantic, or hybrid routing and executes "
        "the Deep Agents runtime through the Model Gateway."
    ),
    responses={
        422: {"model": ErrorResponse, "description": "Invalid request payload."},
        429: {"model": ErrorResponse, "description": "Provider rate limit or call budget exceeded."},
        502: {"model": ErrorResponse, "description": "Upstream provider or semantic classifier failure."},
        503: {"model": ErrorResponse, "description": "No eligible model or provider auth/config unavailable."},
        504: {"model": ErrorResponse, "description": "Provider or API request timeout exceeded."},
        500: {"model": ErrorResponse, "description": "Unexpected internal error."},
    },
)
async def run_agent(request: Request, body: AgentRunRequest) -> AgentRunResponse:
    request_id = _get_request_id(request)
    return await _get_service(request).run_agent(body, request_id=request_id)


# ---------------------------------------------------------------------------
# P3 Conversation Management routes
# ---------------------------------------------------------------------------


@router.post(
    "/v1/conversations",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Conversations"],
    summary="Create a new persistent conversation",
)
async def create_conversation(
    request: Request, body: CreateConversationRequest
) -> ConversationResponse:
    return await _get_service(request).create_conversation(body)


@router.get(
    "/v1/conversations",
    response_model=ConversationListResponse,
    tags=["Conversations"],
    summary="List conversations ordered by most recent activity",
)
async def list_conversations(
    request: Request,
    limit: int | None = Query(default=None, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    status_filter: Literal["active", "archived"] | None = Query(
        default=None, alias="status"
    ),
) -> ConversationListResponse:
    service = _get_service(request)
    max_limit = service.settings.max_page_limit
    bounded_limit = min(limit, max_limit) if limit is not None else None
    return await service.list_conversations(
        limit=bounded_limit,
        offset=offset,
        status_filter=status_filter,
    )


@router.get(
    "/v1/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    tags=["Conversations"],
    summary="Retrieve conversation details and message counts",
    responses={404: {"model": ErrorResponse, "description": "Conversation not found."}},
)
async def get_conversation(
    request: Request, conversation_id: str
) -> ConversationDetailResponse:
    return await _get_service(request).get_conversation(conversation_id)


@router.get(
    "/v1/conversations/{conversation_id}/messages",
    response_model=MessageListResponse,
    tags=["Conversations"],
    summary="Retrieve paginated chronological message history",
    responses={404: {"model": ErrorResponse, "description": "Conversation not found."}},
)
async def list_messages(
    request: Request,
    conversation_id: str,
    limit: int | None = Query(default=None, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> MessageListResponse:
    service = _get_service(request)
    max_limit = service.settings.max_page_limit
    bounded_limit = min(limit, max_limit) if limit is not None else None
    return await service.list_messages(
        conversation_id,
        limit=bounded_limit,
        offset=offset,
    )


@router.post(
    "/v1/conversations/{conversation_id}/messages",
    response_model=SendMessageResponse,
    tags=["Conversations"],
    summary="Submit a user message and execute a multi-turn agent response",
    responses={
        404: {"model": ErrorResponse, "description": "Conversation not found."},
        409: {"model": ErrorResponse, "description": "Conversation is archived."},
        422: {"model": ErrorResponse, "description": "Invalid payload or history context limit exceeded."},
        429: {"model": ErrorResponse, "description": "Provider rate limit or call budget exceeded."},
        502: {"model": ErrorResponse, "description": "Upstream provider or semantic classifier failure."},
        503: {"model": ErrorResponse, "description": "No eligible model or provider auth/config unavailable."},
        504: {"model": ErrorResponse, "description": "Provider or API request timeout exceeded."},
        500: {"model": ErrorResponse, "description": "Unexpected internal error."},
    },
)
async def send_message(
    request: Request, conversation_id: str, body: SendMessageRequest
) -> SendMessageResponse:
    request_id = _get_request_id(request)
    return await _get_service(request).send_message(
        conversation_id,
        body,
        request_id=request_id,
    )
