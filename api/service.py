"""Application service layer coordinating requests with the Model Gateway and persistence."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from typing import Any

from fastapi import status
from sqlalchemy import Engine, text

from context import (
    DEFAULT_DEEP_AGENTS_BUILTIN_TOOL_OVERHEAD_TOKENS,
    ContextAssembly,
    ContextBudgetConfig,
    ContextManager,
    ContextMemoryItem,
    ContextMessage,
    ContextRetrievalItem,
)
from db import (
    DEFAULT_WORKSPACE_ID,
    ConversationDTO,
    ConversationLockManager,
    ConversationNotFoundError,
    ConversationRepository,
    MessageDTO,
    ProjectDTO,
    ProjectNotFoundError,
    WorkspaceDTO,
    WorkspaceNotFoundError,
    create_db_engine,
    create_session_factory,
    run_migrations,
)
from gateway import (
    GenerationBudget,
    ModelGateway,
    ModelSpec,
    RoutingError,
    TaskRequirements,
    redact_gateway_secrets,
)
from memory import (
    MemoryDTO,
    MemoryEngine,
    MemoryNotFoundError,
    MemoryProvenanceDTO,
    MemoryRepository,
    MemoryRetriever,
    MemoryVersionDTO,
    ModelAssistedMemoryExtractor,
)
from retrieval import (
    Citation,
    DocumentChunkDTO,
    IngestionRunDTO,
    KnowledgeDocumentDTO,
    MetadataFilter,
    RetrievalEngine,
    RetrievalRepository,
    build_citations,
    build_default_embedding_provider,
)
from runtime import deep_agents as deep_agents_runtime

from .config import APISettings
from .errors import (
    APIRequestTimeoutError,
    PayloadTooLargeError,
    ServiceNotReadyError,
    map_exception_to_http,
)
from .schemas import (
    AgentExecutionMetadata,
    AgentRunRequest,
    AgentRunResponse,
    AssignConversationProjectRequest,
    ChunkListResponse,
    CitationItem,
    ComponentStatus,
    ContextDiagnostics,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationResponse,
    CreateConversationRequest,
    CreateMemoryRequest,
    CreateProjectRequest,
    CreateWorkspaceRequest,
    DocumentChunkItem,
    DocumentDetailResponse,
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentResponse,
    HealthResponse,
    IngestDocumentRequest,
    IngestionRunItem,
    MemoryListResponse,
    MemoryProvenanceResponse,
    MemoryResponse,
    MemoryVersionItem,
    MessageItem,
    MessageListResponse,
    ProjectDetailResponse,
    ProjectListResponse,
    ProjectResponse,
    ReadinessResponse,
    RetrievalFiltersRequest,
    RetrievalSearchItem,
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


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_gateway_secrets(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v) for v in value]
    return value


def _to_workspace_response(dto: WorkspaceDTO) -> WorkspaceResponse:
    return WorkspaceResponse(
        id=dto.id,
        slug=dto.slug,
        name=dto.name,
        description=dto.description,
        status=dto.status,  # type: ignore[arg-type]
        is_default=dto.is_default,
        created_at=dto.created_at,
        updated_at=dto.updated_at,
        metadata=_sanitize_value(dto.metadata),
    )


def _to_workspace_detail(dto: WorkspaceDTO) -> WorkspaceDetailResponse:
    return WorkspaceDetailResponse(
        id=dto.id,
        slug=dto.slug,
        name=dto.name,
        description=dto.description,
        status=dto.status,  # type: ignore[arg-type]
        is_default=dto.is_default,
        created_at=dto.created_at,
        updated_at=dto.updated_at,
        metadata=_sanitize_value(dto.metadata),
        project_count=dto.project_count,
        active_project_count=dto.active_project_count,
        conversation_count=dto.conversation_count,
    )


def _to_project_response(dto: ProjectDTO) -> ProjectResponse:
    return ProjectResponse(
        id=dto.id,
        workspace_id=dto.workspace_id,
        name=dto.name,
        description=dto.description,
        instructions=dto.instructions,
        shared_context=dto.shared_context,
        status=dto.status,  # type: ignore[arg-type]
        created_at=dto.created_at,
        updated_at=dto.updated_at,
        archived_at=dto.archived_at,
        metadata=_sanitize_value(dto.metadata),
    )


def _to_project_detail(dto: ProjectDTO) -> ProjectDetailResponse:
    return ProjectDetailResponse(
        id=dto.id,
        workspace_id=dto.workspace_id,
        name=dto.name,
        description=dto.description,
        instructions=dto.instructions,
        shared_context=dto.shared_context,
        status=dto.status,  # type: ignore[arg-type]
        created_at=dto.created_at,
        updated_at=dto.updated_at,
        archived_at=dto.archived_at,
        metadata=_sanitize_value(dto.metadata),
        conversation_count=dto.conversation_count,
        active_conversation_count=dto.active_conversation_count,
    )


def _to_conversation_response(dto: ConversationDTO) -> ConversationResponse:
    return ConversationResponse(
        id=dto.id,
        workspace_id=dto.workspace_id,
        project_id=dto.project_id,
        title=dto.title,
        status=dto.status,  # type: ignore[arg-type]
        created_at=dto.created_at,
        updated_at=dto.updated_at,
        last_message_at=dto.last_message_at,
        metadata=_sanitize_value(dto.metadata),
    )


def _to_conversation_detail(dto: ConversationDTO) -> ConversationDetailResponse:
    return ConversationDetailResponse(
        id=dto.id,
        workspace_id=dto.workspace_id,
        project_id=dto.project_id,
        title=dto.title,
        status=dto.status,  # type: ignore[arg-type]
        created_at=dto.created_at,
        updated_at=dto.updated_at,
        last_message_at=dto.last_message_at,
        metadata=_sanitize_value(dto.metadata),
        message_count=dto.message_count,
        completed_message_count=dto.completed_message_count,
    )


def _to_message_item(dto: MessageDTO) -> MessageItem:
    return MessageItem(
        id=dto.id,
        conversation_id=dto.conversation_id,
        role=dto.role,  # type: ignore[arg-type]
        content=dto.content,
        status=dto.status,  # type: ignore[arg-type]
        sequence_number=dto.sequence_number,
        created_at=dto.created_at,
        metadata=_sanitize_value(dto.metadata),
    )


def _to_memory_response(dto: MemoryDTO) -> MemoryResponse:
    return MemoryResponse(
        id=dto.id,
        category=dto.category,  # type: ignore[arg-type]
        scope=dto.scope,  # type: ignore[arg-type]
        workspace_id=dto.workspace_id,
        project_id=dto.project_id,
        conversation_id=dto.conversation_id,
        owner_user_id=dto.owner_user_id,
        canonical_key=dto.canonical_key,
        content=dto.content,
        confidence=dto.confidence,
        status=dto.status,  # type: ignore[arg-type]
        superseded_by_id=dto.superseded_by_id,
        version=dto.version,
        source_type=dto.source_type,  # type: ignore[arg-type]
        source_conversation_id=dto.source_conversation_id,
        source_message_id=dto.source_message_id,
        created_at=dto.created_at,
        updated_at=dto.updated_at,
        last_accessed_at=dto.last_accessed_at,
        expires_at=dto.expires_at,
        deleted_at=dto.deleted_at,
        metadata=_sanitize_value(dto.metadata),
    )


def _to_memory_version_item(dto: MemoryVersionDTO) -> MemoryVersionItem:
    return MemoryVersionItem(
        id=dto.id,
        memory_id=dto.memory_id,
        version=dto.version,
        content=dto.content,
        category=dto.category,
        confidence=dto.confidence,
        change_reason=dto.change_reason,
        source_conversation_id=dto.source_conversation_id,
        source_message_id=dto.source_message_id,
        created_at=dto.created_at,
    )


def _to_document_response(dto: KnowledgeDocumentDTO) -> DocumentResponse:
    return DocumentResponse(
        id=dto.id,
        scope=dto.scope,  # type: ignore[arg-type]
        workspace_id=dto.workspace_id,
        project_id=dto.project_id,
        conversation_id=dto.conversation_id,
        external_source_key=dto.external_source_key,
        title=dto.title,
        source_type=dto.source_type,
        source_uri=dto.source_uri,
        mime_type=dto.mime_type,
        content_hash=dto.content_hash,
        chunk_count=dto.chunk_count,
        active_version=dto.active_version,
        status=dto.status,  # type: ignore[arg-type]
        tags=list(dto.tags),
        metadata=_sanitize_value(dto.metadata),
        created_at=dto.created_at,
        updated_at=dto.updated_at,
        deleted_at=dto.deleted_at,
    )


def _to_ingestion_run_item(dto: IngestionRunDTO) -> IngestionRunItem:
    return IngestionRunItem(
        id=dto.id,
        document_id=dto.document_id,
        document_version=dto.document_version,
        content_hash=dto.content_hash,
        embedding_model_key=dto.embedding_model_key,
        status=dto.status,
        chunks_written=dto.chunks_written,
        embeddings_written=dto.embeddings_written,
        error_category=dto.error_category,
        error_message=dto.error_message,
        duration_ms=dto.duration_ms,
        created_at=dto.created_at,
    )


def _to_chunk_item(dto: DocumentChunkDTO) -> DocumentChunkItem:
    return DocumentChunkItem(
        id=dto.id,
        document_id=dto.document_id,
        document_title=dto.document_title,
        document_source_uri=dto.document_source_uri,
        scope=dto.scope,  # type: ignore[arg-type]
        workspace_id=dto.workspace_id,
        project_id=dto.project_id,
        conversation_id=dto.conversation_id,
        document_version=dto.document_version,
        chunk_index=dto.chunk_index,
        content=dto.content,
        content_hash=dto.content_hash,
        token_count=dto.token_count,
        char_start=dto.char_start,
        char_end=dto.char_end,
        page_number=dto.page_number,
        section_path=dto.section_path,
        source_type=dto.source_type,
        tags=list(dto.tags),
        metadata=_sanitize_value(dto.metadata),
        is_active=dto.is_active,
        created_at=dto.created_at,
    )


def _to_metadata_filter(req: RetrievalFiltersRequest | None) -> MetadataFilter | None:
    if req is None:
        return None
    return MetadataFilter(
        document_ids=tuple(req.document_ids),
        source_types=tuple(req.source_types),
        tags=tuple(req.tags),
        metadata_equals=dict(req.metadata_equals),
    )


def _to_citation_item(cit: Citation) -> CitationItem:
    return CitationItem(
        citation_id=cit.citation_id,
        document_id=cit.document_id,
        chunk_id=cit.chunk_id,
        title=cit.title,
        source_type=cit.source_type,
        source_uri=cit.source_uri,
        page_number=cit.page_number,
        section_path=cit.section_path,
        char_start=cit.char_start,
        char_end=cit.char_end,
        chunk_index=cit.chunk_index,
        score=cit.score,
    )


class AgentAPIService:
    """Thin service facade separating FastAPI HTTP transport from gateway and persistence."""

    def __init__(
        self,
        settings: APISettings,
        gateway: ModelGateway | None = None,
        repository: ConversationRepository | None = None,
        context_manager: ContextManager | None = None,
        memory_engine: MemoryEngine | None = None,
        retrieval_engine: RetrievalEngine | None = None,
    ) -> None:
        self.settings = settings
        self.gateway: ModelGateway | None = gateway
        self.repository: ConversationRepository | None = repository
        self.memory_engine: MemoryEngine | None = memory_engine
        self.retrieval_engine: RetrievalEngine | None = retrieval_engine
        self.context_manager: ContextManager = context_manager or ContextManager(
            ContextBudgetConfig(
                safety_margin_tokens=settings.context_safety_margin_tokens,
                default_output_reserve_tokens=settings.context_output_reserve_tokens,
                max_input_token_budget=settings.context_max_input_tokens,
                max_history_messages=settings.context_max_history_messages,
                max_memory_tokens=settings.memory_max_tokens,
                max_retrieval_tokens=settings.retrieval_max_tokens,
                estimation_mode=settings.context_estimation_mode,  # type: ignore[arg-type]
            )
        )
        self._owned_engine: Engine | None = None
        self.lock_manager = ConversationLockManager()
        self.initialized: bool = False
        self._logger = logging.getLogger("harness_lab.api")

    def startup(self) -> None:
        """Initialize the Model Gateway, repository, and persistent memory engine."""
        if self.gateway is None:
            budget = (
                GenerationBudget(max_calls=self.settings.gateway_max_calls)
                if self.settings.gateway_max_calls is not None
                else None
            )
            self.gateway = ModelGateway(
                budget=budget,
                allow_hybrid_deterministic_fallback=self.settings.allow_hybrid_fallback,
                dotenv_path=self.settings.dotenv_path,
            )

        if self.repository is None:
            if self.settings.db_auto_migrate:
                run_migrations(self.settings.database_url)
            engine = create_db_engine(self.settings.database_url)
            self._owned_engine = engine
            self.repository = ConversationRepository(create_session_factory(engine))
            self.repository.ensure_default_workspace()

        if self.memory_engine is None and self.repository is not None:
            mem_repo = MemoryRepository(self.repository.session_factory)
            retriever = MemoryRetriever(
                mem_repo,
                top_k=self.settings.memory_top_k,
                min_confidence=self.settings.memory_min_confidence,
            )
            model_extractor = (
                ModelAssistedMemoryExtractor(
                    gateway=self.gateway,
                    timeout_seconds=self.settings.memory_extraction_timeout_seconds,
                )
                if self.gateway is not None
                else None
            )
            self.memory_engine = MemoryEngine(
                mem_repo,
                retriever=retriever,
                model_extractor=model_extractor,
                default_extraction_mode=self.settings.memory_extraction_mode,  # type: ignore[arg-type]
            )

        if self.retrieval_engine is None and self.repository is not None:
            ret_repo = RetrievalRepository(self.repository.session_factory)
            emb_provider = build_default_embedding_provider(
                dotenv_path=self.settings.dotenv_path
            )
            self.retrieval_engine = RetrievalEngine(
                ret_repo,
                token_estimator=self.context_manager.estimator,
                embedding_provider=emb_provider,
                default_chunk_size_tokens=self.settings.retrieval_chunk_size_tokens,
                default_chunk_overlap_tokens=self.settings.retrieval_chunk_overlap_tokens,
                default_top_k=self.settings.retrieval_top_k,
                rrf_k=self.settings.retrieval_rrf_k,
            )

        self.initialized = True

    def shutdown(self) -> None:
        """Dispose owned database connections on application shutdown."""
        self.initialized = False
        if self._owned_engine is not None:
            self._owned_engine.dispose()
            self._owned_engine = None

    def get_health(self) -> HealthResponse:
        """Return application liveness independent of provider or DB availability."""
        return HealthResponse(
            status="ok",
            app_name=self.settings.app_name,
            version=self.settings.api_version,
            environment=self.settings.environment,
        )

    def _check_database_component(self) -> ComponentStatus:
        if self.repository is None:
            return ComponentStatus(
                status="unhealthy",
                details={"reason": "ConversationRepository is not initialized."},
            )
        try:
            with self.repository.session_factory() as session:
                session.execute(text("SELECT 1"))
                dialect = session.bind.dialect.name if session.bind else "unknown"
            return ComponentStatus(
                status="healthy",
                details={"backend": dialect},
            )
        except Exception as exc:
            return ComponentStatus(
                status="unhealthy",
                details={"error": redact_gateway_secrets(f"{type(exc).__name__}: {exc}")},
            )

    async def get_readiness(self, *, request_id: str) -> tuple[int, ReadinessResponse]:
        """Check API, database, gateway, and provider availability without model generation."""
        components: dict[str, ComponentStatus] = {
            "api": ComponentStatus(
                status="healthy" if self.initialized else "unhealthy",
                details={"environment": self.settings.environment},
            ),
            "database": self._check_database_component(),
        }

        if (
            not self.initialized
            or self.gateway is None
            or components["database"].status != "healthy"
        ):
            if self.gateway is None:
                components["gateway"] = ComponentStatus(
                    status="unhealthy",
                    details={"reason": "ModelGateway is not initialized."},
                )
            return (
                status.HTTP_503_SERVICE_UNAVAILABLE,
                ReadinessResponse(
                    status="not_ready",
                    request_id=request_id,
                    components=components,
                ),
            )

        registered_models = self.gateway.registry.list_models()
        if not registered_models:
            components["gateway"] = ComponentStatus(
                status="unhealthy",
                details={"reason": "ModelRegistry contains no models."},
            )
            return (
                status.HTTP_503_SERVICE_UNAVAILABLE,
                ReadinessResponse(
                    status="not_ready",
                    request_id=request_id,
                    components=components,
                ),
            )

        components["gateway"] = ComponentStatus(
            status="healthy",
            details={
                "registered_models": len(registered_models),
                "registered_providers": self.gateway.providers.list_providers(),
            },
        )

        reports = await asyncio.to_thread(
            self.gateway.probe_providers,
            timeout=self.settings.readiness_probe_timeout_seconds,
            sync_registry=True,
        )

        reachable_count = 0
        for provider_name, report in reports.items():
            if report.reachable:
                reachable_count += 1
            details: dict[str, Any] = {
                "reachable": report.reachable,
                "models_count": len(report.models_found),
                "latency_ms": report.latency_ms,
            }
            if report.error_category is not None:
                details["error_category"] = report.error_category.value
            if report.error_message:
                details["error"] = redact_gateway_secrets(report.error_message)
            components[f"provider:{provider_name}"] = ComponentStatus(
                status="healthy" if report.reachable else "unhealthy",
                details=details,
            )

        if not reports or reachable_count == 0:
            return (
                status.HTTP_503_SERVICE_UNAVAILABLE,
                ReadinessResponse(
                    status="not_ready",
                    request_id=request_id,
                    components=components,
                ),
            )

        overall_status = "ready" if reachable_count == len(reports) else "degraded"
        return (
            status.HTTP_200_OK,
            ReadinessResponse(
                status=overall_status,
                request_id=request_id,
                components=components,
            ),
        )

    def _resolve_model_preference(
        self,
        gateway: ModelGateway,
        *,
        model: str | None,
        provider: str | None,
        requires_tools: bool | None,
    ) -> str | None:
        if model is None:
            return None

        all_specs = gateway.registry.list_models()
        matched: ModelSpec | None = None

        for spec in all_specs:
            if spec.model_key == model:
                matched = spec
                break

        if matched is None:
            for spec in all_specs:
                if spec.model_id == model and (
                    provider is None or spec.provider == provider
                ):
                    matched = spec
                    break

        if matched is None:
            raise RoutingError(
                f"Requested model {model!r} is not registered"
                + (f" for provider {provider!r}." if provider else "."),
                rejected_models={
                    spec.model_key: [f"does not match requested model={model!r}"]
                    for spec in all_specs
                },
            )

        if provider is not None and matched.provider != provider:
            raise RoutingError(
                f"Requested model {model!r} belongs to provider {matched.provider!r}, "
                f"not {provider!r}.",
                rejected_models={
                    matched.model_key: [
                        f"provider={matched.provider!r} != requested provider={provider!r}"
                    ]
                },
            )

        if requires_tools and not matched.supports_tools:
            raise RoutingError(
                f"Requested model {matched.model_key!r} does not support tool calling.",
                rejected_models={
                    matched.model_key: ["tool calling required but unsupported"]
                },
            )

        return matched.model_key

    def _build_execution_metadata(
        self,
        gw_result: Any,
        request_metadata: dict[str, Any],
        *,
        context_diagnostics: ContextDiagnostics | None = None,
        memory_extraction: dict[str, Any] | None = None,
    ) -> AgentExecutionMetadata:
        agent_meta = gw_result.agent_result.metadata
        record = gw_result.record
        return AgentExecutionMetadata(
            model_invocation_count=int(
                agent_meta.get("model_invocation_count", record.generation_calls)
            ),
            tool_invocation_count=int(
                agent_meta.get("tool_invocation_count", len(record.tool_calls))
            ),
            tool_invoked=record.tool_invoked,
            invoked_tool_names=list(record.invoked_tool_names),
            tool_calls=_sanitize_value(record.tool_calls),
            tool_results=_sanitize_value(record.tool_results),
            token_usage=dict(record.token_usage),
            routing_rationale=[
                redact_gateway_secrets(line) for line in gw_result.decision.rationale
            ],
            rejected_models=_sanitize_value(gw_result.decision.rejected_models),
            fallback_used=gw_result.decision.fallback_used,
            request_metadata=_sanitize_value(request_metadata),
            context=context_diagnostics,
            memory_extraction=memory_extraction,
            citations=list(context_diagnostics.citations) if context_diagnostics else [],
        )

    def _assemble_context_for_decision(
        self,
        *,
        current_input: str,
        history: list[MessageDTO],
        model_spec: ModelSpec,
        requested_output_tokens: int | None,
        conversation_id: str | None,
        request_id: str,
        workspace_id: str | None = None,
        project: ProjectDTO | None = None,
        memories: Sequence[ContextMemoryItem] = (),
        retrieved_chunks: Sequence[ContextRetrievalItem] = (),
        retrieval_mode: str | None = None,
        prioritize_retrieval: bool = False,
        extra_warnings: Sequence[str] = (),
    ) -> tuple[ContextAssembly, ContextDiagnostics]:
        ctx_history = [
            ContextMessage(
                id=msg.id,
                role=msg.role,
                content=msg.content,
                status=msg.status,
                sequence_number=msg.sequence_number,
            )
            for msg in history
        ]
        assembly = self.context_manager.assemble(
            current_input=current_input,
            history=ctx_history,
            model_spec=model_spec,
            system_prompt=deep_agents_runtime.DEFAULT_SYSTEM_PROMPT,
            tool_schema_tokens=DEFAULT_DEEP_AGENTS_BUILTIN_TOOL_OVERHEAD_TOKENS,
            requested_output_tokens=requested_output_tokens,
            workspace_id=workspace_id,
            project_id=project.id if project is not None else None,
            project_name=project.name if project is not None else None,
            project_instructions=project.instructions if project is not None else None,
            project_shared_context=project.shared_context if project is not None else None,
            memories=memories,
            retrieved_chunks=retrieved_chunks,
            retrieval_mode=retrieval_mode,
            prioritize_retrieval=prioritize_retrieval,
        )
        obs = assembly.to_observability_dict(
            conversation_id=conversation_id,
            provider=model_spec.provider,
            model_id=model_spec.model_id,
            workspace_id=workspace_id,
            project_id=project.id if project is not None else None,
        )
        if extra_warnings:
            obs["warnings"] = [*obs["warnings"], *extra_warnings]
        # Privacy-safe context observability log (never includes message bodies, project text, or retrieved chunks)
        self._logger.info(
            json.dumps(
                {
                    "event": "context_assembled",
                    "request_id": request_id,
                    "workspace_id": obs["workspace_id"],
                    "project_id": obs["project_id"],
                    "project_context_included": obs["project_context_included"],
                    "project_context_tokens": obs["project_context_tokens"],
                    "memory_tokens": obs["memory_tokens"],
                    "memories_retrieved": obs["memories_retrieved"],
                    "memories_selected": obs["memories_selected"],
                    "memories_excluded": obs["memories_excluded"],
                    "memory_ids_used": obs["memory_ids_used"],
                    "retrieval_tokens": obs["retrieval_tokens"],
                    "chunks_retrieved": obs["chunks_retrieved"],
                    "chunks_selected": obs["chunks_selected"],
                    "chunks_excluded": obs["chunks_excluded"],
                    "retrieval_mode": obs["retrieval_mode"],
                    "citation_count": len(obs["citations"]),
                    "conversation_id": conversation_id,
                    "provider": model_spec.provider,
                    "model": model_spec.model_id,
                    "context_window": obs["context_window"],
                    "estimated_input_tokens": obs["estimated_input_tokens"],
                    "reserved_output_tokens": obs["reserved_output_tokens"],
                    "history_available": obs["history_messages_available"],
                    "history_selected": obs["history_messages_selected"],
                    "history_excluded": obs["history_messages_excluded"],
                    "utilization_pct": obs["context_utilization_pct"],
                    "warnings": obs["warnings"],
                }
            )
        )
        return assembly, ContextDiagnostics(**obs)

    async def run_agent(
        self,
        request: AgentRunRequest,
        *,
        request_id: str,
    ) -> AgentRunResponse:
        """Execute a single-turn agent task through the Model Gateway with bounded timeout."""
        if not self.initialized or self.gateway is None:
            raise ServiceNotReadyError("API service or ModelGateway is not initialized.")

        gateway = self.gateway
        resolved_model_key = self._resolve_model_preference(
            gateway,
            model=request.model,
            provider=request.provider,
            requires_tools=request.requires_tools,
        )
        requirements = TaskRequirements(
            requires_tools=bool(request.requires_tools),
            allowed_providers=(
                frozenset({request.provider}) if request.provider is not None else None
            ),
            preferred_provider=request.provider,
        )

        timeout_s = self.settings.request_timeout_seconds
        started = time.perf_counter()

        def _invoke() -> tuple[Any, ContextDiagnostics]:
            decision = gateway.resolve_decision(
                request.input,
                model_key=resolved_model_key,
                strategy=request.strategy,
                requirements=requirements,
            )
            context_chunks: list[ContextRetrievalItem] = []
            retrieval_mode: str | None = None
            ret_warnings: list[str] = []
            if request.use_retrieval and self.retrieval_engine is not None:
                ret_res = self.retrieval_engine.search(
                    query=request.input,
                    workspace_id=request.workspace_id or DEFAULT_WORKSPACE_ID,
                    project_id=request.project_id,
                    include_global=True,
                    strategy=request.retrieval_strategy,
                    top_k=request.retrieval_top_k or self.settings.retrieval_top_k,
                    filters=_to_metadata_filter(request.retrieval_filters),
                )
                retrieval_mode = ret_res.strategy_used
                ret_warnings = list(ret_res.warnings)
                citations = build_citations(ret_res.items)
                context_chunks = [
                    ContextRetrievalItem(
                        chunk_id=item.chunk.id,
                        document_id=item.chunk.document_id,
                        citation_id=cit.citation_id,
                        title=item.chunk.document_title,
                        source_type=item.chunk.source_type,
                        content=item.chunk.content,
                        score=item.score,
                        page_number=item.chunk.page_number,
                        section_path=item.chunk.section_path,
                        char_start=item.chunk.char_start,
                        char_end=item.chunk.char_end,
                        chunk_index=item.chunk.chunk_index,
                        source_uri=item.chunk.document_source_uri,
                    )
                    for item, cit in zip(ret_res.items, citations)
                ]

            assembly, diagnostics = self._assemble_context_for_decision(
                current_input=request.input,
                history=[],
                model_spec=decision.selected_model,
                requested_output_tokens=request.max_output_tokens,
                conversation_id=None,
                request_id=request_id,
                workspace_id=request.workspace_id,
                retrieved_chunks=context_chunks,
                retrieval_mode=retrieval_mode,
                prioritize_retrieval=bool(request.use_retrieval),
                extra_warnings=ret_warnings,
            )
            effective_prompt = (
                assembly.effective_system_prompt
                if assembly.chunks_selected > 0
                else None
            )
            result = gateway.run_agent(
                request.input,
                system_prompt=effective_prompt,
                decision=decision,
                timeout=timeout_s,
                max_tokens=request.max_output_tokens,
            )
            return result, diagnostics

        try:
            gw_result, diagnostics = await asyncio.wait_for(
                asyncio.to_thread(_invoke),
                timeout=timeout_s,
            )
        except TimeoutError as exc:
            raise APIRequestTimeoutError(timeout_s) from exc

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        exec_meta = self._build_execution_metadata(
            gw_result,
            request.metadata,
            context_diagnostics=diagnostics,
        )

        return AgentRunResponse(
            request_id=request_id,
            status="completed",
            output=redact_gateway_secrets(gw_result.agent_result.response),
            selected_provider=gw_result.record.provider,
            selected_model=gw_result.record.model_id,
            routing_strategy=gw_result.decision.strategy.value,
            execution_duration_ms=elapsed_ms,
            metadata=exec_meta,
        )

    # -----------------------------------------------------------------------
    # P3 Conversation Management operations
    # -----------------------------------------------------------------------

    def _require_repository(self) -> ConversationRepository:
        if not self.initialized or self.repository is None:
            raise ServiceNotReadyError(
                "API service or ConversationRepository is not initialized."
            )
        return self.repository

    async def create_conversation(
        self, request: CreateConversationRequest
    ) -> ConversationResponse:
        repo = self._require_repository()
        dto = await asyncio.to_thread(
            repo.create_conversation,
            title=request.title,
            metadata=request.metadata,
            workspace_id=request.workspace_id,
            project_id=request.project_id,
        )
        return _to_conversation_response(dto)

    async def list_conversations(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        status_filter: str | None = None,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> ConversationListResponse:
        repo = self._require_repository()
        resolved_limit = (
            limit if limit is not None else self.settings.default_conversation_page_limit
        )
        items, total = await asyncio.to_thread(
            repo.list_conversations,
            limit=resolved_limit,
            offset=offset,
            status=status_filter,
            workspace_id=workspace_id,
            project_id=project_id,
        )
        return ConversationListResponse(
            items=[_to_conversation_detail(item) for item in items],
            total=total,
            limit=resolved_limit,
            offset=offset,
        )

    # -----------------------------------------------------------------------
    # P5 Workspaces & Projects operations
    # -----------------------------------------------------------------------

    async def create_workspace(
        self, request: CreateWorkspaceRequest
    ) -> WorkspaceResponse:
        repo = self._require_repository()
        dto = await asyncio.to_thread(
            repo.create_workspace,
            name=request.name,
            slug=request.slug,
            description=request.description,
            metadata=request.metadata,
        )
        return _to_workspace_response(dto)

    async def list_workspaces(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        status_filter: str | None = None,
    ) -> WorkspaceListResponse:
        repo = self._require_repository()
        resolved_limit = (
            limit if limit is not None else self.settings.default_conversation_page_limit
        )
        items, total = await asyncio.to_thread(
            repo.list_workspaces,
            limit=resolved_limit,
            offset=offset,
            status=status_filter,
        )
        return WorkspaceListResponse(
            items=[_to_workspace_detail(item) for item in items],
            total=total,
            limit=resolved_limit,
            offset=offset,
        )

    async def get_workspace(self, workspace_id: str) -> WorkspaceDetailResponse:
        repo = self._require_repository()
        dto = await asyncio.to_thread(repo.get_workspace, workspace_id)
        if dto is None:
            raise WorkspaceNotFoundError(workspace_id)
        return _to_workspace_detail(dto)

    async def create_project(
        self, request: CreateProjectRequest
    ) -> ProjectResponse:
        repo = self._require_repository()
        dto = await asyncio.to_thread(
            repo.create_project,
            workspace_id=request.workspace_id,
            name=request.name,
            description=request.description,
            instructions=request.instructions,
            shared_context=request.shared_context,
            metadata=request.metadata,
        )
        return _to_project_response(dto)

    async def list_projects(
        self,
        *,
        workspace_id: str | None = None,
        status_filter: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> ProjectListResponse:
        repo = self._require_repository()
        resolved_limit = (
            limit if limit is not None else self.settings.default_conversation_page_limit
        )
        items, total = await asyncio.to_thread(
            repo.list_projects,
            workspace_id=workspace_id,
            status=status_filter,
            limit=resolved_limit,
            offset=offset,
        )
        return ProjectListResponse(
            items=[_to_project_detail(item) for item in items],
            total=total,
            limit=resolved_limit,
            offset=offset,
        )

    async def get_project(self, project_id: str) -> ProjectDetailResponse:
        repo = self._require_repository()
        dto = await asyncio.to_thread(repo.get_project, project_id)
        if dto is None:
            raise ProjectNotFoundError(project_id)
        return _to_project_detail(dto)

    async def update_project(
        self, project_id: str, request: UpdateProjectRequest
    ) -> ProjectResponse:
        repo = self._require_repository()
        updates = {
            field_name: getattr(request, field_name)
            for field_name in request.model_fields_set
        }
        dto = await asyncio.to_thread(
            repo.update_project,
            project_id,
            updates=updates,
        )
        return _to_project_response(dto)

    async def archive_project(self, project_id: str) -> ProjectResponse:
        repo = self._require_repository()
        dto = await asyncio.to_thread(repo.archive_project, project_id)
        return _to_project_response(dto)

    async def list_project_conversations(
        self,
        project_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
        status_filter: str | None = None,
    ) -> ConversationListResponse:
        repo = self._require_repository()
        resolved_limit = (
            limit if limit is not None else self.settings.default_conversation_page_limit
        )
        items, total = await asyncio.to_thread(
            repo.list_project_conversations,
            project_id,
            limit=resolved_limit,
            offset=offset,
            status=status_filter,
        )
        return ConversationListResponse(
            items=[_to_conversation_detail(item) for item in items],
            total=total,
            limit=resolved_limit,
            offset=offset,
        )

    async def assign_conversation_project(
        self,
        conversation_id: str,
        request: AssignConversationProjectRequest,
    ) -> ConversationDetailResponse:
        repo = self._require_repository()

        def _assign() -> ConversationDTO:
            with self.lock_manager.acquire(conversation_id):
                return repo.assign_conversation_project(
                    conversation_id, project_id=request.project_id
                )

        dto = await asyncio.to_thread(_assign)
        return _to_conversation_detail(dto)

    async def remove_conversation_project(
        self, conversation_id: str
    ) -> ConversationDetailResponse:
        repo = self._require_repository()

        def _remove() -> ConversationDTO:
            with self.lock_manager.acquire(conversation_id):
                return repo.remove_conversation_project(conversation_id)

        dto = await asyncio.to_thread(_remove)
        return _to_conversation_detail(dto)

    async def get_conversation(
        self, conversation_id: str
    ) -> ConversationDetailResponse:
        repo = self._require_repository()
        dto = await asyncio.to_thread(repo.get_conversation, conversation_id)
        if dto is None:
            raise ConversationNotFoundError(conversation_id)
        return _to_conversation_detail(dto)

    async def list_messages(
        self,
        conversation_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> MessageListResponse:
        repo = self._require_repository()
        resolved_limit = (
            limit if limit is not None else self.settings.default_message_page_limit
        )
        items, total = await asyncio.to_thread(
            repo.list_messages,
            conversation_id,
            limit=resolved_limit,
            offset=offset,
        )
        return MessageListResponse(
            conversation_id=conversation_id,
            items=[_to_message_item(item) for item in items],
            total=total,
            limit=resolved_limit,
            offset=offset,
        )

    # -----------------------------------------------------------------------
    # P6 Persistent Memory operations
    # -----------------------------------------------------------------------

    def _require_memory_engine(self) -> MemoryEngine:
        if not self.initialized or self.memory_engine is None:
            raise ServiceNotReadyError(
                "API service or MemoryEngine is not initialized."
            )
        return self.memory_engine

    async def create_memory(self, request: CreateMemoryRequest) -> MemoryResponse:
        engine = self._require_memory_engine()
        dto, _ = await asyncio.to_thread(
            engine.repository.upsert_memory,
            category=request.category,
            scope=request.scope,
            workspace_id=request.workspace_id,
            project_id=request.project_id,
            conversation_id=request.conversation_id,
            content=request.content,
            canonical_key=request.canonical_key or "",
            confidence=request.confidence,
            source_type="manual",
            expires_at=request.expires_at,
            metadata=request.metadata,
        )
        return _to_memory_response(dto)

    async def get_memory(
        self,
        memory_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> MemoryResponse:
        engine = self._require_memory_engine()
        dto = await asyncio.to_thread(
            engine.repository.get_memory,
            memory_id,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
        )
        if dto is None:
            raise MemoryNotFoundError(memory_id)
        return _to_memory_response(dto)

    async def list_memories(
        self,
        *,
        scope: str | None = None,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        category: str | None = None,
        status_filter: str | None = "active",
        include_expired: bool = False,
        query: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> MemoryListResponse:
        engine = self._require_memory_engine()
        resolved_limit = (
            limit if limit is not None else self.settings.default_conversation_page_limit
        )
        items, total = await asyncio.to_thread(
            engine.repository.list_memories,
            scope=scope,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
            category=category,
            status=status_filter,
            include_expired=include_expired,
            query=query,
            limit=resolved_limit,
            offset=offset,
        )
        return MemoryListResponse(
            items=[_to_memory_response(item) for item in items],
            total=total,
            limit=resolved_limit,
            offset=offset,
        )

    async def update_memory(
        self,
        memory_id: str,
        request: UpdateMemoryRequest,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> MemoryResponse:
        engine = self._require_memory_engine()
        updates = {
            field_name: getattr(request, field_name)
            for field_name in request.model_fields_set
        }
        dto = await asyncio.to_thread(
            engine.repository.update_memory,
            memory_id,
            updates=updates,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
        )
        return _to_memory_response(dto)

    async def delete_memory(
        self,
        memory_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> MemoryResponse:
        engine = self._require_memory_engine()
        dto = await asyncio.to_thread(
            engine.repository.delete_memory,
            memory_id,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
        )
        return _to_memory_response(dto)

    async def get_memory_provenance(
        self,
        memory_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> MemoryProvenanceResponse:
        engine = self._require_memory_engine()
        prov: MemoryProvenanceDTO = await asyncio.to_thread(
            engine.repository.get_provenance,
            memory_id,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
        )
        return MemoryProvenanceResponse(
            memory=_to_memory_response(prov.memory),
            versions=[_to_memory_version_item(v) for v in prov.versions],
            superseded_memories=list(prov.superseded_memories),
        )

    async def send_message(
        self,
        conversation_id: str,
        request: SendMessageRequest,
        *,
        request_id: str,
    ) -> SendMessageResponse:
        """Execute a multi-turn conversation request with persistent history."""
        if not self.initialized or self.gateway is None or self.repository is None:
            raise ServiceNotReadyError(
                "API service, ModelGateway, or repository is not initialized."
            )

        gateway = self.gateway
        repo = self.repository
        resolved_model_key = self._resolve_model_preference(
            gateway,
            model=request.model,
            provider=request.provider,
            requires_tools=request.requires_tools,
        )
        requirements = TaskRequirements(
            requires_tools=bool(request.requires_tools),
            allowed_providers=(
                frozenset({request.provider}) if request.provider is not None else None
            ),
            preferred_provider=request.provider,
        )

        timeout_s = self.settings.request_timeout_seconds
        started = time.perf_counter()

        def _execute_turn() -> tuple[
            MessageDTO,
            MessageDTO,
            Any,
            int,
            ContextDiagnostics,
            dict[str, Any] | None,
        ]:
            with self.lock_manager.acquire(conversation_id):
                snapshot = repo.begin_user_turn_snapshot(
                    conversation_id,
                    content=request.content,
                    metadata=request.metadata,
                    max_history_messages=self.settings.max_history_messages,
                )
                user_msg = snapshot.user_message
                prior_history = snapshot.prior_history
                project_snapshot = snapshot.project
                try:
                    # Step 1: Resolve eligible model / routing decision
                    decision = gateway.resolve_decision(
                        request.content,
                        model_key=resolved_model_key,
                        strategy=request.strategy,
                        requirements=requirements,
                    )
                    # Step 2a: Retrieve scope-compatible persistent memories (P6)
                    context_memories: list[ContextMemoryItem] = []
                    retrieval_warnings: list[str] = []
                    if request.use_memory and self.memory_engine is not None:
                        retrieval = self.memory_engine.retrieve_for_turn(
                            query=request.content,
                            workspace_id=snapshot.workspace_id,
                            project_id=project_snapshot.id if project_snapshot is not None else None,
                            conversation_id=conversation_id,
                        )
                        retrieval_warnings.extend(retrieval.warnings)
                        context_memories = [
                            ContextMemoryItem(
                                id=item.memory.id,
                                scope=item.memory.scope,
                                category=item.memory.category,
                                content=item.memory.content,
                                confidence=item.memory.confidence,
                                relevance_score=item.score,
                            )
                            for item in retrieval.selected
                        ]

                    # Step 2a-bis: Retrieve scoped external document chunks (P7) only when opted in
                    context_chunks: list[ContextRetrievalItem] = []
                    chunk_retrieval_mode: str | None = None
                    if request.use_retrieval and self.retrieval_engine is not None:
                        doc_search = self.retrieval_engine.search(
                            query=request.content,
                            workspace_id=snapshot.workspace_id,
                            project_id=project_snapshot.id if project_snapshot is not None else None,
                            conversation_id=conversation_id,
                            include_global=True,
                            strategy=request.retrieval_strategy,
                            top_k=request.retrieval_top_k or self.settings.retrieval_top_k,
                            filters=_to_metadata_filter(request.retrieval_filters),
                        )
                        chunk_retrieval_mode = doc_search.strategy_used
                        retrieval_warnings.extend(doc_search.warnings)
                        cits = build_citations(doc_search.items)
                        context_chunks = [
                            ContextRetrievalItem(
                                chunk_id=item.chunk.id,
                                document_id=item.chunk.document_id,
                                citation_id=cit.citation_id,
                                title=item.chunk.document_title,
                                source_type=item.chunk.source_type,
                                content=item.chunk.content,
                                score=item.score,
                                page_number=item.chunk.page_number,
                                section_path=item.chunk.section_path,
                                char_start=item.chunk.char_start,
                                char_end=item.chunk.char_end,
                                chunk_index=item.chunk.chunk_index,
                                source_uri=item.chunk.document_source_uri,
                            )
                            for item, cit in zip(doc_search.items, cits)
                        ]

                    # Step 2b: Assemble model-aware context for selected model, project, memories & documents
                    assembly, diagnostics = self._assemble_context_for_decision(
                        current_input=request.content,
                        history=prior_history,
                        model_spec=decision.selected_model,
                        requested_output_tokens=request.max_output_tokens,
                        conversation_id=conversation_id,
                        request_id=request_id,
                        workspace_id=snapshot.workspace_id,
                        project=project_snapshot,
                        memories=context_memories,
                        retrieved_chunks=context_chunks,
                        retrieval_mode=chunk_retrieval_mode,
                        prioritize_retrieval=bool(request.use_retrieval),
                        extra_warnings=retrieval_warnings,
                    )
                    history_payload = assembly.to_history_payload()
                    effective_prompt = (
                        assembly.effective_system_prompt
                        if (
                            assembly.project_context_included
                            or assembly.memories_selected > 0
                            or assembly.chunks_selected > 0
                        )
                        else None
                    )
                    # Step 3: Execute through gateway with the exact budgeted system prompt
                    gw_result = gateway.run_agent(
                        request.content,
                        history=history_payload,
                        system_prompt=effective_prompt,
                        decision=decision,
                        timeout=timeout_s,
                        max_tokens=request.max_output_tokens,
                    )
                except Exception as exc:
                    _, err_payload = map_exception_to_http(exc, request_id=request_id)
                    repo.fail_user_turn(
                        conversation_id,
                        user_message_id=user_msg.id,
                        error_code=err_payload.error.code,
                        error_category=err_payload.error.category,
                        error_message=err_payload.error.message,
                    )
                    raise

                assistant_meta = {
                    "request_id": request_id,
                    "provider": gw_result.record.provider,
                    "model": gw_result.record.model_id,
                    "routing_strategy": gw_result.decision.strategy.value,
                    "tool_invoked": gw_result.record.tool_invoked,
                    "invoked_tool_names": list(gw_result.record.invoked_tool_names),
                    "citations": [c.model_dump() for c in diagnostics.citations],
                    "context": {
                        "workspace_id": diagnostics.workspace_id,
                        "project_id": diagnostics.project_id,
                        "project_context_included": diagnostics.project_context_included,
                        "project_context_tokens": diagnostics.project_context_tokens,
                        "memory_tokens": diagnostics.memory_tokens,
                        "memories_selected": diagnostics.memories_selected,
                        "retrieval_tokens": diagnostics.retrieval_tokens,
                        "chunks_selected": diagnostics.chunks_selected,
                        "chunks_excluded": diagnostics.chunks_excluded,
                        "retrieval_mode": diagnostics.retrieval_mode,
                        "estimated_input_tokens": diagnostics.estimated_input_tokens,
                        "history_selected": diagnostics.history_messages_selected,
                        "history_excluded": diagnostics.history_messages_excluded,
                    },
                }
                completed_user, assistant_msg = repo.complete_user_turn(
                    conversation_id,
                    user_message_id=user_msg.id,
                    assistant_content=gw_result.agent_result.response,
                    assistant_metadata=assistant_meta,
                )

                # Step 4 (post-completion, non-blocking to turn success): extract durable memories
                extraction_dict: dict[str, Any] | None = None
                should_extract = (
                    (self.settings.memory_extraction_mode != "off")
                    if request.extract_memories is None
                    else request.extract_memories
                )
                if should_extract and self.memory_engine is not None:
                    prior_assistant_content = next(
                        (
                            msg.content
                            for msg in reversed(prior_history)
                            if msg.role == "assistant" and msg.status == "completed"
                        ),
                        "",
                    )
                    ext = self.memory_engine.extract_and_store_turn(
                        workspace_id=snapshot.workspace_id,
                        project_id=project_snapshot.id if project_snapshot is not None else None,
                        conversation_id=conversation_id,
                        user_message_id=completed_user.id,
                        assistant_message_id=assistant_msg.id,
                        user_content=request.content,
                        assistant_content=gw_result.agent_result.response,
                        prior_assistant_content=prior_assistant_content,
                        tool_results=gw_result.record.tool_results,
                    )
                    extraction_dict = {
                        "status": ext.status,
                        "extractor_mode": ext.extractor_mode,
                        "memories_created": ext.memories_created,
                        "memories_updated": ext.memories_updated,
                        "memories_superseded": ext.memories_superseded,
                        "memories_deduplicated": ext.memories_deduplicated,
                    }
                    if ext.error_category is not None:
                        extraction_dict["error_category"] = ext.error_category

                return (
                    completed_user,
                    assistant_msg,
                    gw_result,
                    len(history_payload),
                    diagnostics,
                    extraction_dict,
                )

        try:
            (
                completed_user,
                assistant_msg,
                gw_result,
                history_used,
                diagnostics,
                extraction_dict,
            ) = await asyncio.wait_for(
                asyncio.to_thread(_execute_turn),
                timeout=timeout_s,
            )
        except TimeoutError as exc:
            raise APIRequestTimeoutError(timeout_s) from exc

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        exec_meta = self._build_execution_metadata(
            gw_result,
            request.metadata,
            context_diagnostics=diagnostics,
            memory_extraction=extraction_dict,
        )

        return SendMessageResponse(
            request_id=request_id,
            conversation_id=conversation_id,
            status="completed",
            output=redact_gateway_secrets(gw_result.agent_result.response),
            user_message=_to_message_item(completed_user),
            assistant_message=_to_message_item(assistant_msg),
            selected_provider=gw_result.record.provider,
            selected_model=gw_result.record.model_id,
            routing_strategy=gw_result.decision.strategy.value,
            execution_duration_ms=elapsed_ms,
            history_messages_used=history_used,
            metadata=exec_meta,
        )

    # -----------------------------------------------------------------------
    # P7 Retrieval Infrastructure operations
    # -----------------------------------------------------------------------

    def _require_retrieval_engine(self) -> RetrievalEngine:
        if not self.initialized or self.retrieval_engine is None:
            raise ServiceNotReadyError(
                "API service or RetrievalEngine is not initialized."
            )
        return self.retrieval_engine

    async def ingest_document(
        self, request: IngestDocumentRequest
    ) -> DocumentIngestResponse:
        engine = self._require_retrieval_engine()
        res = await asyncio.to_thread(
            engine.ingest_document,
            content=request.content,
            scope=request.scope,
            workspace_id=request.workspace_id,
            project_id=request.project_id,
            conversation_id=request.conversation_id,
            external_source_key=request.external_source_key,
            title=request.title,
            source_type=request.source_type,
            filename=request.filename,
            mime_type=request.mime_type,
            source_uri=request.source_uri,
            tags=request.tags,
            metadata=request.metadata,
            chunk_size_tokens=request.chunk_size_tokens,
            chunk_overlap_tokens=request.chunk_overlap_tokens,
            force_reindex=request.force_reindex,
        )
        return DocumentIngestResponse(
            document=_to_document_response(res.document),
            ingestion_status=res.ingestion_status,
            chunks_written=res.chunks_written,
            embeddings_written=res.embeddings_written,
            embedding_model_key=res.embedding_model_key,
            is_neural_embedding=res.is_neural_embedding,
            warnings=list(res.warnings),
        )

    async def ingest_uploaded_document(
        self,
        *,
        raw_bytes: bytes,
        scope: str,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        external_source_key: str | None = None,
        title: str | None = None,
        source_type: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        force_reindex: bool = False,
    ) -> DocumentIngestResponse:
        if len(raw_bytes) > self.settings.retrieval_max_upload_bytes:
            raise PayloadTooLargeError(
                len(raw_bytes), self.settings.retrieval_max_upload_bytes
            )
        engine = self._require_retrieval_engine()
        res = await asyncio.to_thread(
            engine.ingest_document,
            content=raw_bytes,
            scope=scope,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
            external_source_key=external_source_key,
            title=title,
            source_type=source_type,
            filename=filename,
            mime_type=mime_type,
            source_uri=filename,
            tags=tags or [],
            metadata=metadata or {},
            force_reindex=force_reindex,
        )
        return DocumentIngestResponse(
            document=_to_document_response(res.document),
            ingestion_status=res.ingestion_status,
            chunks_written=res.chunks_written,
            embeddings_written=res.embeddings_written,
            embedding_model_key=res.embedding_model_key,
            is_neural_embedding=res.is_neural_embedding,
            warnings=list(res.warnings),
        )

    async def list_documents(
        self,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        scope: str | None = None,
        source_type: str | None = None,
        status: str | None = None,
        tag: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> DocumentListResponse:
        engine = self._require_retrieval_engine()
        resolved_limit = min(
            limit or self.settings.default_conversation_page_limit,
            self.settings.max_page_limit,
        )
        docs, total = await asyncio.to_thread(
            engine.repository.list_documents,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
            scope=scope,
            source_type=source_type,
            status=status,
            tag=tag,
            limit=resolved_limit,
            offset=offset,
        )
        return DocumentListResponse(
            items=[_to_document_response(d) for d in docs],
            total=total,
            limit=resolved_limit,
            offset=offset,
        )

    async def get_document(
        self,
        document_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> DocumentDetailResponse:
        engine = self._require_retrieval_engine()
        doc, runs = await asyncio.to_thread(
            engine.repository.get_document,
            document_id,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
        )
        return DocumentDetailResponse(
            document=_to_document_response(doc),
            ingestion_runs=[_to_ingestion_run_item(r) for r in runs],
        )

    async def list_document_chunks(
        self,
        document_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> ChunkListResponse:
        engine = self._require_retrieval_engine()
        resolved_limit = min(
            limit or self.settings.default_message_page_limit,
            self.settings.max_page_limit,
        )
        doc, chunks, total = await asyncio.to_thread(
            engine.repository.list_document_chunks,
            document_id,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
            limit=resolved_limit,
            offset=offset,
        )
        return ChunkListResponse(
            document_id=doc.id,
            items=[_to_chunk_item(c) for c in chunks],
            total=total,
            limit=resolved_limit,
            offset=offset,
        )

    async def reindex_document(
        self,
        document_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> DocumentIngestResponse:
        engine = self._require_retrieval_engine()
        res = await asyncio.to_thread(
            engine.reindex_document,
            document_id,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
        )
        return DocumentIngestResponse(
            document=_to_document_response(res.document),
            ingestion_status=res.ingestion_status,
            chunks_written=res.chunks_written,
            embeddings_written=res.embeddings_written,
            embedding_model_key=res.embedding_model_key,
            is_neural_embedding=res.is_neural_embedding,
            warnings=list(res.warnings),
        )

    async def delete_document(
        self,
        document_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
    ) -> DocumentResponse:
        engine = self._require_retrieval_engine()
        doc = await asyncio.to_thread(
            engine.repository.soft_delete_document,
            document_id,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
        )
        return _to_document_response(doc)

    async def search_retrieval(
        self, request: RetrievalSearchRequest
    ) -> RetrievalSearchResponse:
        engine = self._require_retrieval_engine()
        res = await asyncio.to_thread(
            engine.search,
            query=request.query,
            workspace_id=request.workspace_id,
            project_id=request.project_id,
            conversation_id=request.conversation_id,
            include_global=request.include_global,
            strategy=request.strategy,
            rerank=request.rerank,
            top_k=request.top_k,
            max_chunks_per_document=request.max_chunks_per_document,
            filters=_to_metadata_filter(request.filters),
        )
        cits = build_citations(res.items)
        items = [
            RetrievalSearchItem(
                chunk=_to_chunk_item(hit.chunk),
                citation=_to_citation_item(cit),
                score=hit.score,
                lexical_score=hit.lexical_score,
                vector_score=hit.vector_score,
                rrf_score=hit.rrf_score,
                rerank_score=hit.rerank_score,
                retrieval_sources=list(hit.retrieval_sources),
            )
            for hit, cit in zip(res.items, cits)
        ]
        return RetrievalSearchResponse(
            items=items,
            total_candidates_scanned=res.total_candidates_scanned,
            strategy_requested=res.strategy_requested,
            strategy_used=res.strategy_used,
            embedding_model_key=res.embedding_model_key,
            is_neural_embedding=res.is_neural_embedding,
            reranked=res.reranked,
            latency_ms=res.latency_ms,
            warnings=list(res.warnings),
        )
