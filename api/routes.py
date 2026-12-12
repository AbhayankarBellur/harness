"""FastAPI route definitions delegating strictly to ``AgentAPIService``."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import JSONResponse

from .schemas import (
    AgentRunRequest,
    AgentRunResponse,
    AssignConversationProjectRequest,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationResponse,
    CreateConversationRequest,
    CreateMemoryRequest,
    CreateProjectRequest,
    CreateWorkspaceRequest,
    ErrorResponse,
    HealthResponse,
    MemoryListResponse,
    MemoryProvenanceResponse,
    MemoryResponse,
    MessageListResponse,
    ProjectDetailResponse,
    ProjectListResponse,
    ProjectResponse,
    ReadinessResponse,
    SendMessageRequest,
    SendMessageResponse,
    UpdateMemoryRequest,
    UpdateProjectRequest,
    WorkspaceDetailResponse,
    WorkspaceListResponse,
    WorkspaceResponse,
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
# P5 Workspaces & Projects routes
# ---------------------------------------------------------------------------


@router.get(
    "/v1/workspaces",
    response_model=WorkspaceListResponse,
    tags=["Workspaces"],
    summary="List workspaces (default workspace first)",
)
async def list_workspaces(
    request: Request,
    limit: int | None = Query(default=None, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    status_filter: Literal["active", "archived"] | None = Query(
        default=None, alias="status"
    ),
) -> WorkspaceListResponse:
    service = _get_service(request)
    max_limit = service.settings.max_page_limit
    bounded_limit = min(limit, max_limit) if limit is not None else None
    return await service.list_workspaces(
        limit=bounded_limit,
        offset=offset,
        status_filter=status_filter,
    )


@router.post(
    "/v1/workspaces",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Workspaces"],
    summary="Create a new workspace",
    responses={409: {"model": ErrorResponse, "description": "Workspace slug conflict."}},
)
async def create_workspace(
    request: Request, body: CreateWorkspaceRequest
) -> WorkspaceResponse:
    return await _get_service(request).create_workspace(body)


@router.get(
    "/v1/workspaces/{workspace_id}",
    response_model=WorkspaceDetailResponse,
    tags=["Workspaces"],
    summary="Retrieve workspace metadata and resource counts ('default' resolves default workspace)",
    responses={404: {"model": ErrorResponse, "description": "Workspace not found."}},
)
async def get_workspace(
    request: Request, workspace_id: str
) -> WorkspaceDetailResponse:
    return await _get_service(request).get_workspace(workspace_id)


@router.post(
    "/v1/projects",
    response_model=ProjectResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Projects"],
    summary="Create a project inside a workspace",
    responses={
        404: {"model": ErrorResponse, "description": "Workspace not found."},
        409: {"model": ErrorResponse, "description": "Duplicate project name or archived workspace."},
    },
)
async def create_project(
    request: Request, body: CreateProjectRequest
) -> ProjectResponse:
    return await _get_service(request).create_project(body)


@router.get(
    "/v1/projects",
    response_model=ProjectListResponse,
    tags=["Projects"],
    summary="List projects optionally filtered by workspace or lifecycle status",
)
async def list_projects(
    request: Request,
    workspace_id: str | None = Query(default=None),
    status_filter: Literal["active", "archived"] | None = Query(
        default=None, alias="status"
    ),
    limit: int | None = Query(default=None, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> ProjectListResponse:
    service = _get_service(request)
    max_limit = service.settings.max_page_limit
    bounded_limit = min(limit, max_limit) if limit is not None else None
    return await service.list_projects(
        workspace_id=workspace_id,
        status_filter=status_filter,
        limit=bounded_limit,
        offset=offset,
    )


@router.get(
    "/v1/projects/{project_id}",
    response_model=ProjectDetailResponse,
    tags=["Projects"],
    summary="Retrieve project metadata, instructions, shared context, and counts",
    responses={404: {"model": ErrorResponse, "description": "Project not found."}},
)
async def get_project(
    request: Request, project_id: str
) -> ProjectDetailResponse:
    return await _get_service(request).get_project(project_id)


@router.patch(
    "/v1/projects/{project_id}",
    response_model=ProjectResponse,
    tags=["Projects"],
    summary="Update metadata, instructions, or shared context of an active project",
    responses={
        404: {"model": ErrorResponse, "description": "Project not found."},
        409: {"model": ErrorResponse, "description": "Project is archived or name conflicts."},
    },
)
async def update_project(
    request: Request, project_id: str, body: UpdateProjectRequest
) -> ProjectResponse:
    return await _get_service(request).update_project(project_id, body)


@router.post(
    "/v1/projects/{project_id}/archive",
    response_model=ProjectResponse,
    tags=["Projects"],
    summary="Archive a project while preserving existing conversations and messages",
    responses={404: {"model": ErrorResponse, "description": "Project not found."}},
)
async def archive_project(
    request: Request, project_id: str
) -> ProjectResponse:
    return await _get_service(request).archive_project(project_id)


@router.get(
    "/v1/projects/{project_id}/conversations",
    response_model=ConversationListResponse,
    tags=["Projects"],
    summary="List conversations belonging to a project",
    responses={404: {"model": ErrorResponse, "description": "Project not found."}},
)
async def list_project_conversations(
    request: Request,
    project_id: str,
    limit: int | None = Query(default=None, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    status_filter: Literal["active", "archived"] | None = Query(
        default=None, alias="status"
    ),
) -> ConversationListResponse:
    service = _get_service(request)
    max_limit = service.settings.max_page_limit
    bounded_limit = min(limit, max_limit) if limit is not None else None
    return await service.list_project_conversations(
        project_id,
        limit=bounded_limit,
        offset=offset,
        status_filter=status_filter,
    )


# ---------------------------------------------------------------------------
# P3/P5 Conversation Management routes
# ---------------------------------------------------------------------------


@router.post(
    "/v1/conversations",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Conversations"],
    summary="Create a new persistent conversation",
    responses={
        404: {"model": ErrorResponse, "description": "Workspace or project not found."},
        409: {"model": ErrorResponse, "description": "Archived target or cross-workspace mismatch."},
    },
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
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
) -> ConversationListResponse:
    service = _get_service(request)
    max_limit = service.settings.max_page_limit
    bounded_limit = min(limit, max_limit) if limit is not None else None
    return await service.list_conversations(
        limit=bounded_limit,
        offset=offset,
        status_filter=status_filter,
        workspace_id=workspace_id,
        project_id=project_id,
    )


@router.put(
    "/v1/conversations/{conversation_id}/project",
    response_model=ConversationDetailResponse,
    tags=["Conversations"],
    summary="Associate an existing conversation with an active project in the same workspace",
    responses={
        404: {"model": ErrorResponse, "description": "Conversation or project not found."},
        409: {"model": ErrorResponse, "description": "Archived resource or cross-workspace mismatch."},
    },
)
async def assign_conversation_project(
    request: Request, conversation_id: str, body: AssignConversationProjectRequest
) -> ConversationDetailResponse:
    return await _get_service(request).assign_conversation_project(conversation_id, body)


@router.delete(
    "/v1/conversations/{conversation_id}/project",
    response_model=ConversationDetailResponse,
    tags=["Conversations"],
    summary="Remove project association from a conversation while keeping its workspace and history",
    responses={
        404: {"model": ErrorResponse, "description": "Conversation not found."},
        409: {"model": ErrorResponse, "description": "Conversation is archived."},
    },
)
async def remove_conversation_project(
    request: Request, conversation_id: str
) -> ConversationDetailResponse:
    return await _get_service(request).remove_conversation_project(conversation_id)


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
        404: {"model": ErrorResponse, "description": "Conversation or associated project not found."},
        409: {"model": ErrorResponse, "description": "Conversation or its project is archived."},
        422: {"model": ErrorResponse, "description": "Invalid payload or history/context budget exceeded."},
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


# ---------------------------------------------------------------------------
# P6 Persistent Memory routes
# ---------------------------------------------------------------------------


@router.get(
    "/v1/memories",
    response_model=MemoryListResponse,
    tags=["Memories"],
    summary="List, filter, or search persistent memories",
)
async def list_memories(
    request: Request,
    scope: Literal["global", "workspace", "project", "conversation"] | None = Query(default=None),
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    category: Literal[
        "durable_fact",
        "user_preference",
        "decision",
        "goal_project",
        "technical_knowledge",
        "workflow_state",
    ] | None = Query(default=None),
    status_filter: Literal["active", "superseded", "deleted", "all"] | None = Query(
        default="active", alias="status"
    ),
    include_expired: bool = Query(default=False),
    query: str | None = Query(default=None),
    limit: int | None = Query(default=None, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> MemoryListResponse:
    service = _get_service(request)
    max_limit = service.settings.max_page_limit
    bounded_limit = min(limit, max_limit) if limit is not None else None
    return await service.list_memories(
        scope=scope,
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
        category=category,
        status_filter=status_filter,
        include_expired=include_expired,
        query=query,
        limit=bounded_limit,
        offset=offset,
    )


@router.post(
    "/v1/memories",
    response_model=MemoryResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Memories"],
    summary="Create or manually record a persistent memory",
    responses={
        404: {"model": ErrorResponse, "description": "Target workspace/project/conversation not found."},
        409: {"model": ErrorResponse, "description": "Cross-workspace scope mismatch."},
        422: {"model": ErrorResponse, "description": "Invalid scope targets or payload."},
    },
)
async def create_memory(
    request: Request, body: CreateMemoryRequest
) -> MemoryResponse:
    return await _get_service(request).create_memory(body)


@router.get(
    "/v1/memories/{memory_id}",
    response_model=MemoryResponse,
    tags=["Memories"],
    summary="Retrieve a persistent memory by ID",
    responses={
        404: {"model": ErrorResponse, "description": "Memory not found."},
        422: {"model": ErrorResponse, "description": "Requested scope does not match memory."},
    },
)
async def get_memory(
    request: Request,
    memory_id: str,
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
) -> MemoryResponse:
    return await _get_service(request).get_memory(
        memory_id,
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
    )


@router.patch(
    "/v1/memories/{memory_id}",
    response_model=MemoryResponse,
    tags=["Memories"],
    summary="Update or manually correct an active persistent memory",
    responses={
        404: {"model": ErrorResponse, "description": "Memory not found."},
        409: {"model": ErrorResponse, "description": "Memory is deleted or superseded."},
        422: {"model": ErrorResponse, "description": "Requested scope does not match memory."},
    },
)
async def update_memory(
    request: Request,
    memory_id: str,
    body: UpdateMemoryRequest,
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
) -> MemoryResponse:
    return await _get_service(request).update_memory(
        memory_id,
        body,
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
    )


@router.delete(
    "/v1/memories/{memory_id}",
    response_model=MemoryResponse,
    tags=["Memories"],
    summary="Soft-delete a persistent memory and remove it from retrieval & FTS",
    responses={
        404: {"model": ErrorResponse, "description": "Memory not found."},
        422: {"model": ErrorResponse, "description": "Requested scope does not match memory."},
    },
)
async def delete_memory(
    request: Request,
    memory_id: str,
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
) -> MemoryResponse:
    return await _get_service(request).delete_memory(
        memory_id,
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
    )


@router.get(
    "/v1/memories/{memory_id}/provenance",
    response_model=MemoryProvenanceResponse,
    tags=["Memories"],
    summary="Inspect source references, supersession links, and version history for a memory",
    responses={
        404: {"model": ErrorResponse, "description": "Memory not found."},
        422: {"model": ErrorResponse, "description": "Requested scope does not match memory."},
    },
)
async def get_memory_provenance(
    request: Request,
    memory_id: str,
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
) -> MemoryProvenanceResponse:
    return await _get_service(request).get_memory_provenance(
        memory_id,
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
    )
