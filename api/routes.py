"""FastAPI route definitions delegating strictly to ``AgentAPIService``."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .schemas import (
    AgentRunRequest,
    AgentRunResponse,
    ErrorResponse,
    HealthResponse,
    ReadinessResponse,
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
        "Checks API initialization, ModelGateway readiness, and configured provider "
        "connectivity via non-generative /models probes."
    ),
    responses={
        503: {
            "model": ReadinessResponse,
            "description": "Application, gateway, or all providers are unavailable.",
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
