"""FastAPI application factory, lifecycle management, logging, and error handlers."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from context import ContextBudgetError, ContextManager
from db import (
    ContextLimitExceededError,
    ConversationArchivedError,
    ConversationNotFoundError,
    ConversationRepository,
    CrossWorkspaceAssociationError,
    ProjectArchivedError,
    ProjectConflictError,
    ProjectNotFoundError,
    WorkspaceArchivedError,
    WorkspaceConflictError,
    WorkspaceNotFoundError,
)
from gateway import GatewayError, ModelGateway, redact_gateway_secrets
from memory import (
    MemoryDeletedError,
    MemoryEngine,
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
    RetrievalEngine,
    RetrievalStrategyError,
    UnsupportedMediaTypeError,
)

from .config import APISettings, load_api_settings
from .errors import (
    APIRequestTimeoutError,
    PayloadTooLargeError,
    ServiceNotReadyError,
    map_exception_to_http,
)
from .routes import router
from .schemas import ErrorDetail, ErrorResponse
from .service import AgentAPIService

REPO_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("harness_lab.api")


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)


def _resolve_request_id(request: Request) -> str:
    incoming = request.headers.get("X-Request-ID", "").strip()
    if incoming and len(incoming) <= 64 and "\n" not in incoming and "\r" not in incoming:
        return redact_gateway_secrets(incoming)
    return f"req-{uuid.uuid4().hex[:12]}"


def create_app(
    *,
    settings: APISettings | None = None,
    gateway: ModelGateway | None = None,
    repository: ConversationRepository | None = None,
    context_manager: ContextManager | None = None,
    memory_engine: MemoryEngine | None = None,
    retrieval_engine: RetrievalEngine | None = None,
) -> FastAPI:
    """Create and configure the Harness Lab FastAPI application."""
    resolved_settings = settings or load_api_settings(dotenv_path=REPO_ROOT / ".env")
    _configure_logging(resolved_settings.log_level)

    service = AgentAPIService(
        resolved_settings,
        gateway=gateway,
        repository=repository,
        context_manager=context_manager,
        memory_engine=memory_engine,
        retrieval_engine=retrieval_engine,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = resolved_settings
        app.state.service = service
        service.startup()
        logger.info(
            json.dumps(
                {
                    "event": "api_startup",
                    "app_name": resolved_settings.app_name,
                    "version": resolved_settings.api_version,
                    "environment": resolved_settings.environment,
                }
            )
        )
        try:
            yield
        finally:
            service.shutdown()
            logger.info(json.dumps({"event": "api_shutdown"}))

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.api_version,
        description=(
            "HTTP API Foundation exposing the Harness Lab Model Gateway and Deep Agents "
            "runtime across local vLLM and OpenRouter providers."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.service = service

    @application.middleware("http")
    async def request_lifecycle_middleware(request: Request, call_next: Any) -> Any:
        request_id = _resolve_request_id(request)
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                }
            )
        )
        return response

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", _resolve_request_id(request))
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": redact_gateway_secrets(str(err.get("msg", ""))),
                "type": err.get("type"),
            }
            for err in exc.errors()
        ]
        payload = ErrorResponse(
            request_id=request_id,
            error=ErrorDetail(
                code="validation_error",
                category="validation",
                message="Request validation failed.",
                details={"errors": sanitized_errors},
            ),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(),
            headers={"X-Request-ID": request_id},
        )

    def _build_mapped_error_response(request: Request, exc: BaseException) -> JSONResponse:
        request_id = getattr(request.state, "request_id", _resolve_request_id(request))
        http_status, payload = map_exception_to_http(exc, request_id=request_id)
        logger.warning(
            json.dumps(
                {
                    "event": "api_error",
                    "request_id": request_id,
                    "status_code": http_status,
                    "error_code": payload.error.code,
                    "category": payload.error.category,
                    "message": payload.error.message,
                }
            )
        )
        return JSONResponse(
            status_code=http_status,
            content=payload.model_dump(),
            headers={"X-Request-ID": request_id},
        )

    for exc_cls in (
        ConversationNotFoundError,
        ConversationArchivedError,
        WorkspaceNotFoundError,
        WorkspaceArchivedError,
        WorkspaceConflictError,
        ProjectNotFoundError,
        ProjectArchivedError,
        ProjectConflictError,
        CrossWorkspaceAssociationError,
        MemoryNotFoundError,
        MemoryDeletedError,
        MemorySupersededError,
        MemoryScopeError,
        DocumentNotFoundError,
        DocumentDeletedError,
        DocumentScopeError,
        PayloadTooLargeError,
        UnsupportedMediaTypeError,
        DocumentParseError,
        RetrievalStrategyError,
        EmbeddingProviderError,
        ContextLimitExceededError,
        ContextBudgetError,
        GatewayError,
        APIRequestTimeoutError,
        ServiceNotReadyError,
        ValueError,
        Exception,
    ):
        application.add_exception_handler(exc_cls, _build_mapped_error_response)

    application.include_router(router)
    return application


app = create_app()
