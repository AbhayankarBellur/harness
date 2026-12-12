"""FastAPI route definitions delegating strictly to ``AgentAPIService``."""

from __future__ import annotations

from email.parser import BytesParser
from email.policy import default as email_default_policy
import json
from typing import Any, Literal

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import JSONResponse

from .schemas import (
    AgentRunRequest,
    AgentRunResponse,
    AssignConversationProjectRequest,
    ChunkListResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationResponse,
    CreateConversationRequest,
    CreateMemoryRequest,
    CreateProjectRequest,
    CreateWorkspaceRequest,
    DocumentDetailResponse,
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentResponse,
    ErrorResponse,
    HealthResponse,
    IngestDocumentRequest,
    MemoryListResponse,
    MemoryProvenanceResponse,
    MemoryResponse,
    MessageListResponse,
    ProjectDetailResponse,
    ProjectListResponse,
    ProjectResponse,
    ReadinessResponse,
    RetrievalSearchRequest,
    RetrievalSearchResponse,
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


# ---------------------------------------------------------------------------
# P7 Document Ingestion & Retrieval Endpoints
# ---------------------------------------------------------------------------


def _parse_stdlib_upload(
    *,
    content_type: str,
    raw_body: bytes,
) -> tuple[bytes, str | None, str | None, dict[str, str]]:
    """Stdlib multipart/form-data and raw-body parser requiring zero python-multipart dependency."""
    lowered_ct = content_type.lower()
    if "multipart/form-data" not in lowered_ct:
        base_ct = content_type.split(";")[0].strip() if content_type else None
        return raw_body, None, base_ct, {}

    mime_blob = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        + raw_body
    )
    msg = BytesParser(policy=email_default_policy).parsebytes(mime_blob)
    if not msg.is_multipart():
        raise ValueError("Invalid multipart/form-data request payload.")

    file_bytes: bytes | None = None
    filename: str | None = None
    file_ct: str | None = None
    fields: dict[str, str] = {}

    for part in msg.iter_parts():
        disp_name = part.get_param("name", header="Content-Disposition")
        part_filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if part_filename is not None or disp_name == "file":
            file_bytes = payload
            filename = part_filename
            file_ct = part.get_content_type()
        elif disp_name:
            fields[str(disp_name)] = payload.decode("utf-8", errors="replace").strip()

    if file_bytes is None:
        raise ValueError("Multipart upload must include a 'file' part.")
    return file_bytes, filename, file_ct, fields


@router.post(
    "/v1/documents",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Retrieval"],
    summary="Ingest and index a text, markdown, JSON, CSV, HTML, or code document",
    responses={
        404: {"model": ErrorResponse, "description": "Workspace, project, or conversation not found."},
        415: {"model": ErrorResponse, "description": "Unsupported document type."},
        422: {"model": ErrorResponse, "description": "Invalid scope or unparseable document payload."},
    },
)
async def ingest_document(
    request: Request, body: IngestDocumentRequest
) -> JSONResponse:
    res = await _get_service(request).ingest_document(body)
    code = (
        status.HTTP_200_OK
        if res.ingestion_status == "skipped_unchanged"
        else status.HTTP_201_CREATED
    )
    return JSONResponse(status_code=code, content=res.model_dump(mode="json"))


@router.post(
    "/v1/documents/upload",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Retrieval"],
    summary="Upload raw file bytes or multipart/form-data (e.g. PDF, Markdown, CSV, Text) for ingestion",
    responses={
        413: {"model": ErrorResponse, "description": "Uploaded file exceeds size limit."},
        415: {"model": ErrorResponse, "description": "Unsupported file type."},
        422: {"model": ErrorResponse, "description": "Invalid scope or malformed file content."},
    },
)
async def upload_document(
    request: Request,
    scope: Literal["global", "workspace", "project", "conversation"] = Query(default="project"),
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    external_source_key: str | None = Query(default=None),
    title: str | None = Query(default=None),
    source_type: str | None = Query(default=None),
    filename: str | None = Query(default=None),
    tags: str | None = Query(default=None, description="Comma-separated tags"),
    force_reindex: bool = Query(default=False),
) -> JSONResponse:
    raw_body = await request.body()
    content_type = request.headers.get("content-type", "")
    file_bytes, part_filename, part_ct, form_fields = _parse_stdlib_upload(
        content_type=content_type,
        raw_body=raw_body,
    )
    resolved_scope = form_fields.get("scope") or scope
    resolved_ws = form_fields.get("workspace_id") or workspace_id
    resolved_proj = form_fields.get("project_id") or project_id
    resolved_conv = form_fields.get("conversation_id") or conversation_id
    resolved_ext_key = form_fields.get("external_source_key") or external_source_key
    resolved_title = form_fields.get("title") or title
    resolved_stype = form_fields.get("source_type") or source_type
    resolved_fname = part_filename or form_fields.get("filename") or filename
    raw_tags = form_fields.get("tags") or tags or ""
    tag_list = [t.strip() for t in raw_tags.split(",") if t.strip()]
    parsed_meta: dict[str, Any] = {}
    if "metadata_json" in form_fields and form_fields["metadata_json"]:
        loaded_meta = json.loads(form_fields["metadata_json"])
        if not isinstance(loaded_meta, dict):
            raise ValueError("metadata_json must be a JSON object.")
        parsed_meta = loaded_meta

    res = await _get_service(request).ingest_uploaded_document(
        raw_bytes=file_bytes,
        scope=resolved_scope,
        workspace_id=resolved_ws,
        project_id=resolved_proj,
        conversation_id=resolved_conv,
        external_source_key=resolved_ext_key,
        title=resolved_title,
        source_type=resolved_stype,
        filename=resolved_fname,
        mime_type=part_ct,
        tags=tag_list,
        metadata=parsed_meta,
        force_reindex=force_reindex,
    )
    code = (
        status.HTTP_200_OK
        if res.ingestion_status == "skipped_unchanged"
        else status.HTTP_201_CREATED
    )
    return JSONResponse(status_code=code, content=res.model_dump(mode="json"))


@router.get(
    "/v1/documents",
    response_model=DocumentListResponse,
    tags=["Retrieval"],
    summary="List and filter ingested knowledge documents",
)
async def list_documents(
    request: Request,
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    scope: Literal["global", "workspace", "project", "conversation"] | None = Query(default=None),
    source_type: str | None = Query(default=None),
    status_filter: Literal["active", "indexing", "failed", "deleted"] | None = Query(
        default=None, alias="status"
    ),
    tag: str | None = Query(default=None),
    limit: int | None = Query(default=None, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> DocumentListResponse:
    return await _get_service(request).list_documents(
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
        scope=scope,
        source_type=source_type,
        status=status_filter,
        tag=tag,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/v1/documents/{document_id}",
    response_model=DocumentDetailResponse,
    tags=["Retrieval"],
    summary="Retrieve document metadata and recent ingestion audit runs",
    responses={
        404: {"model": ErrorResponse, "description": "Document not found."},
        422: {"model": ErrorResponse, "description": "Requested scope does not match document."},
    },
)
async def get_document(
    request: Request,
    document_id: str,
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
) -> DocumentDetailResponse:
    return await _get_service(request).get_document(
        document_id,
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
    )


@router.get(
    "/v1/documents/{document_id}/chunks",
    response_model=ChunkListResponse,
    tags=["Retrieval"],
    summary="List active document chunks and provenance spans",
    responses={
        404: {"model": ErrorResponse, "description": "Document not found."},
        422: {"model": ErrorResponse, "description": "Requested scope does not match document."},
    },
)
async def list_document_chunks(
    request: Request,
    document_id: str,
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    limit: int | None = Query(default=None, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> ChunkListResponse:
    return await _get_service(request).list_document_chunks(
        document_id,
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/v1/documents/{document_id}/reindex",
    response_model=DocumentIngestResponse,
    tags=["Retrieval"],
    summary="Re-compute vector embeddings for active chunks of a document",
    responses={
        404: {"model": ErrorResponse, "description": "Document not found."},
        409: {"model": ErrorResponse, "description": "Document has been deleted."},
        422: {"model": ErrorResponse, "description": "Requested scope does not match document."},
    },
)
async def reindex_document(
    request: Request,
    document_id: str,
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
) -> DocumentIngestResponse:
    return await _get_service(request).reindex_document(
        document_id,
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
    )


@router.delete(
    "/v1/documents/{document_id}",
    response_model=DocumentResponse,
    tags=["Retrieval"],
    summary="Soft-delete a document and immediately remove its chunks from FTS5 and vector search",
    responses={
        404: {"model": ErrorResponse, "description": "Document not found."},
        422: {"model": ErrorResponse, "description": "Requested scope does not match document."},
    },
)
async def delete_document(
    request: Request,
    document_id: str,
    workspace_id: str | None = Query(default=None),
    project_id: str | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
) -> DocumentResponse:
    return await _get_service(request).delete_document(
        document_id,
        workspace_id=workspace_id,
        project_id=project_id,
        conversation_id=conversation_id,
    )


@router.post(
    "/v1/retrieval/search",
    response_model=RetrievalSearchResponse,
    tags=["Retrieval"],
    summary="Execute scoped lexical, semantic, or hybrid retrieval with optional deterministic reranking",
)
async def search_retrieval(
    request: Request, body: RetrievalSearchRequest
) -> RetrievalSearchResponse:
    return await _get_service(request).search_retrieval(body)
