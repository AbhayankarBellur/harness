"""Environment-driven configuration for the Harness Lab HTTP API."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from db import DEFAULT_DATABASE_URL

DEFAULT_APP_NAME = "Harness Lab API"
DEFAULT_API_VERSION = "0.3.0"
DEFAULT_ENVIRONMENT = "development"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_READINESS_TIMEOUT_SECONDS = 3.0
DEFAULT_MAX_HISTORY_MESSAGES = 50
DEFAULT_CONVERSATION_PAGE_LIMIT = 20
DEFAULT_MESSAGE_PAGE_LIMIT = 50
DEFAULT_MAX_PAGE_LIMIT = 200
DEFAULT_CONTEXT_SAFETY_MARGIN = 256
DEFAULT_CONTEXT_OUTPUT_RESERVE = 512
DEFAULT_CONTEXT_ESTIMATION_MODE = "auto"
DEFAULT_MEMORY_EXTRACTION_MODE = "deterministic"
DEFAULT_MEMORY_EXTRACTION_TIMEOUT_SECONDS = 10.0
DEFAULT_MEMORY_MAX_TOKENS = 256
DEFAULT_MEMORY_TOP_K = 6
DEFAULT_MEMORY_MIN_CONFIDENCE = 0.65
DEFAULT_RETRIEVAL_MAX_TOKENS = 256
DEFAULT_RETRIEVAL_TOP_K = 4
DEFAULT_RETRIEVAL_CHUNK_SIZE = 300
DEFAULT_RETRIEVAL_CHUNK_OVERLAP = 40
DEFAULT_RETRIEVAL_RRF_K = 60
DEFAULT_RETRIEVAL_MAX_UPLOAD_BYTES = 5 * 1024 * 1024

_VALID_LOG_LEVELS = frozenset({"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"})
_VALID_ESTIMATION_MODES = frozenset({"auto", "tiktoken", "heuristic"})
_VALID_MEMORY_EXTRACTION_MODES = frozenset({"deterministic", "hybrid", "model", "off"})


@dataclass(frozen=True)
class APISettings:
    """Validated runtime settings for the FastAPI application."""

    app_name: str = DEFAULT_APP_NAME
    api_version: str = DEFAULT_API_VERSION
    environment: str = DEFAULT_ENVIRONMENT
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    log_level: str = DEFAULT_LOG_LEVEL
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    readiness_probe_timeout_seconds: float = DEFAULT_READINESS_TIMEOUT_SECONDS
    gateway_max_calls: int | None = None
    allow_hybrid_fallback: bool = False
    database_url: str = DEFAULT_DATABASE_URL
    db_auto_migrate: bool = True
    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES
    default_conversation_page_limit: int = DEFAULT_CONVERSATION_PAGE_LIMIT
    default_message_page_limit: int = DEFAULT_MESSAGE_PAGE_LIMIT
    max_page_limit: int = DEFAULT_MAX_PAGE_LIMIT
    context_safety_margin_tokens: int = DEFAULT_CONTEXT_SAFETY_MARGIN
    context_output_reserve_tokens: int = DEFAULT_CONTEXT_OUTPUT_RESERVE
    context_max_input_tokens: int | None = None
    context_max_history_messages: int | None = None
    context_estimation_mode: str = DEFAULT_CONTEXT_ESTIMATION_MODE
    memory_extraction_mode: str = DEFAULT_MEMORY_EXTRACTION_MODE
    memory_extraction_timeout_seconds: float = DEFAULT_MEMORY_EXTRACTION_TIMEOUT_SECONDS
    memory_max_tokens: int = DEFAULT_MEMORY_MAX_TOKENS
    memory_top_k: int = DEFAULT_MEMORY_TOP_K
    memory_min_confidence: float = DEFAULT_MEMORY_MIN_CONFIDENCE
    retrieval_max_tokens: int = DEFAULT_RETRIEVAL_MAX_TOKENS
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    retrieval_chunk_size_tokens: int = DEFAULT_RETRIEVAL_CHUNK_SIZE
    retrieval_chunk_overlap_tokens: int = DEFAULT_RETRIEVAL_CHUNK_OVERLAP
    retrieval_rrf_k: int = DEFAULT_RETRIEVAL_RRF_K
    retrieval_max_upload_bytes: int = DEFAULT_RETRIEVAL_MAX_UPLOAD_BYTES
    dotenv_path: Path | None = None


def _parse_int(value: str, name: str, *, minimum: int = 1, maximum: int = 65535) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {parsed}")
    return parsed


def _parse_positive_float(value: str, name: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {parsed}")
    return parsed


def _parse_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean string, got {value!r}")


def load_api_settings(
    env: Mapping[str, str] | None = None,
    *,
    dotenv_path: str | Path | None = None,
) -> APISettings:
    """Load API, gateway, and database settings from environment variables."""
    resolved_dotenv = Path(dotenv_path) if dotenv_path is not None else None
    if env is None:
        load_dotenv(dotenv_path=resolved_dotenv, override=False)
        env = os.environ

    app_name = env.get("HARNESS_API_NAME", "").strip() or DEFAULT_APP_NAME
    api_version = env.get("HARNESS_API_VERSION", "").strip() or DEFAULT_API_VERSION
    environment = env.get("HARNESS_ENV", "").strip() or DEFAULT_ENVIRONMENT
    host = env.get("HARNESS_API_HOST", "").strip() or DEFAULT_HOST

    raw_port = env.get("HARNESS_API_PORT", "").strip()
    port = _parse_int(raw_port, "HARNESS_API_PORT") if raw_port else DEFAULT_PORT

    log_level = (env.get("HARNESS_API_LOG_LEVEL", "").strip() or DEFAULT_LOG_LEVEL).upper()
    if log_level not in _VALID_LOG_LEVELS:
        raise ValueError(
            f"HARNESS_API_LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}, got {log_level!r}"
        )

    raw_timeout = env.get("HARNESS_API_REQUEST_TIMEOUT", "").strip()
    request_timeout = (
        _parse_positive_float(raw_timeout, "HARNESS_API_REQUEST_TIMEOUT")
        if raw_timeout
        else DEFAULT_REQUEST_TIMEOUT_SECONDS
    )

    raw_probe_timeout = env.get("HARNESS_API_READINESS_TIMEOUT", "").strip()
    readiness_timeout = (
        _parse_positive_float(raw_probe_timeout, "HARNESS_API_READINESS_TIMEOUT")
        if raw_probe_timeout
        else DEFAULT_READINESS_TIMEOUT_SECONDS
    )

    raw_max_calls = env.get("HARNESS_GATEWAY_MAX_CALLS", "").strip()
    gateway_max_calls = (
        _parse_int(raw_max_calls, "HARNESS_GATEWAY_MAX_CALLS", minimum=1, maximum=1_000_000)
        if raw_max_calls
        else None
    )

    raw_fallback = env.get("HARNESS_GATEWAY_ALLOW_HYBRID_FALLBACK", "").strip()
    allow_hybrid_fallback = (
        _parse_bool(raw_fallback, "HARNESS_GATEWAY_ALLOW_HYBRID_FALLBACK")
        if raw_fallback
        else False
    )

    database_url = env.get("HARNESS_DATABASE_URL", "").strip() or DEFAULT_DATABASE_URL
    raw_auto_migrate = env.get("HARNESS_DB_AUTO_MIGRATE", "").strip()
    db_auto_migrate = (
        _parse_bool(raw_auto_migrate, "HARNESS_DB_AUTO_MIGRATE")
        if raw_auto_migrate
        else True
    )

    raw_max_hist = env.get("HARNESS_CONVERSATION_MAX_HISTORY_MESSAGES", "").strip()
    max_history_messages = (
        _parse_int(
            raw_max_hist,
            "HARNESS_CONVERSATION_MAX_HISTORY_MESSAGES",
            minimum=1,
            maximum=10_000,
        )
        if raw_max_hist
        else DEFAULT_MAX_HISTORY_MESSAGES
    )

    raw_max_page = env.get("HARNESS_API_MAX_PAGE_LIMIT", "").strip()
    max_page_limit = (
        _parse_int(raw_max_page, "HARNESS_API_MAX_PAGE_LIMIT", minimum=1, maximum=1000)
        if raw_max_page
        else DEFAULT_MAX_PAGE_LIMIT
    )

    raw_conv_limit = env.get("HARNESS_CONVERSATION_PAGE_LIMIT", "").strip()
    default_conv_limit = (
        _parse_int(
            raw_conv_limit,
            "HARNESS_CONVERSATION_PAGE_LIMIT",
            minimum=1,
            maximum=max_page_limit,
        )
        if raw_conv_limit
        else min(DEFAULT_CONVERSATION_PAGE_LIMIT, max_page_limit)
    )

    raw_msg_limit = env.get("HARNESS_MESSAGE_PAGE_LIMIT", "").strip()
    default_msg_limit = (
        _parse_int(
            raw_msg_limit,
            "HARNESS_MESSAGE_PAGE_LIMIT",
            minimum=1,
            maximum=max_page_limit,
        )
        if raw_msg_limit
        else min(DEFAULT_MESSAGE_PAGE_LIMIT, max_page_limit)
    )

    raw_safety = env.get("HARNESS_CONTEXT_SAFETY_MARGIN", "").strip()
    safety_margin = (
        _parse_int(raw_safety, "HARNESS_CONTEXT_SAFETY_MARGIN", minimum=0, maximum=100_000)
        if raw_safety
        else DEFAULT_CONTEXT_SAFETY_MARGIN
    )

    raw_reserve = env.get("HARNESS_CONTEXT_OUTPUT_RESERVE", "").strip()
    output_reserve = (
        _parse_int(raw_reserve, "HARNESS_CONTEXT_OUTPUT_RESERVE", minimum=0, maximum=100_000)
        if raw_reserve
        else DEFAULT_CONTEXT_OUTPUT_RESERVE
    )

    raw_max_input = env.get("HARNESS_CONTEXT_MAX_INPUT_TOKENS", "").strip()
    max_input_tokens = (
        _parse_int(
            raw_max_input,
            "HARNESS_CONTEXT_MAX_INPUT_TOKENS",
            minimum=1,
            maximum=2_000_000,
        )
        if raw_max_input
        else None
    )

    raw_ctx_hist = env.get("HARNESS_CONTEXT_MAX_HISTORY_MESSAGES", "").strip()
    ctx_max_hist = (
        _parse_int(
            raw_ctx_hist,
            "HARNESS_CONTEXT_MAX_HISTORY_MESSAGES",
            minimum=0,
            maximum=10_000,
        )
        if raw_ctx_hist
        else None
    )

    est_mode = (
        env.get("HARNESS_CONTEXT_TOKEN_ESTIMATION_MODE", "").strip().lower()
        or DEFAULT_CONTEXT_ESTIMATION_MODE
    )
    if est_mode not in _VALID_ESTIMATION_MODES:
        raise ValueError(
            f"HARNESS_CONTEXT_TOKEN_ESTIMATION_MODE must be one of "
            f"{sorted(_VALID_ESTIMATION_MODES)}, got {est_mode!r}"
        )

    mem_mode = (
        env.get("HARNESS_MEMORY_EXTRACTION_MODE", "").strip().lower()
        or DEFAULT_MEMORY_EXTRACTION_MODE
    )
    if mem_mode not in _VALID_MEMORY_EXTRACTION_MODES:
        raise ValueError(
            f"HARNESS_MEMORY_EXTRACTION_MODE must be one of "
            f"{sorted(_VALID_MEMORY_EXTRACTION_MODES)}, got {mem_mode!r}"
        )

    raw_mem_timeout = env.get("HARNESS_MEMORY_EXTRACTION_TIMEOUT", "").strip()
    mem_timeout = (
        _parse_positive_float(raw_mem_timeout, "HARNESS_MEMORY_EXTRACTION_TIMEOUT")
        if raw_mem_timeout
        else DEFAULT_MEMORY_EXTRACTION_TIMEOUT_SECONDS
    )

    raw_mem_tokens = env.get("HARNESS_MEMORY_MAX_TOKENS", "").strip()
    mem_max_tokens = (
        _parse_int(raw_mem_tokens, "HARNESS_MEMORY_MAX_TOKENS", minimum=0, maximum=100_000)
        if raw_mem_tokens
        else DEFAULT_MEMORY_MAX_TOKENS
    )

    raw_mem_topk = env.get("HARNESS_MEMORY_TOP_K", "").strip()
    mem_top_k = (
        _parse_int(raw_mem_topk, "HARNESS_MEMORY_TOP_K", minimum=0, maximum=100)
        if raw_mem_topk
        else DEFAULT_MEMORY_TOP_K
    )

    raw_mem_conf = env.get("HARNESS_MEMORY_MIN_CONFIDENCE", "").strip()
    mem_min_conf = (
        _parse_positive_float(raw_mem_conf, "HARNESS_MEMORY_MIN_CONFIDENCE")
        if raw_mem_conf
        else DEFAULT_MEMORY_MIN_CONFIDENCE
    )
    if mem_min_conf > 1.0:
        raise ValueError(
            f"HARNESS_MEMORY_MIN_CONFIDENCE must be <= 1.0, got {mem_min_conf}"
        )

    raw_ret_tokens = env.get("HARNESS_RETRIEVAL_MAX_TOKENS", "").strip()
    ret_max_tokens = (
        _parse_int(raw_ret_tokens, "HARNESS_RETRIEVAL_MAX_TOKENS", minimum=0, maximum=100_000)
        if raw_ret_tokens
        else DEFAULT_RETRIEVAL_MAX_TOKENS
    )

    raw_ret_topk = env.get("HARNESS_RETRIEVAL_TOP_K", "").strip()
    ret_top_k = (
        _parse_int(raw_ret_topk, "HARNESS_RETRIEVAL_TOP_K", minimum=1, maximum=50)
        if raw_ret_topk
        else DEFAULT_RETRIEVAL_TOP_K
    )

    raw_chunk_sz = env.get("HARNESS_RETRIEVAL_CHUNK_SIZE", "").strip()
    ret_chunk_size = (
        _parse_int(raw_chunk_sz, "HARNESS_RETRIEVAL_CHUNK_SIZE", minimum=32, maximum=4096)
        if raw_chunk_sz
        else DEFAULT_RETRIEVAL_CHUNK_SIZE
    )

    raw_chunk_ov = env.get("HARNESS_RETRIEVAL_CHUNK_OVERLAP", "").strip()
    ret_chunk_overlap = (
        _parse_int(
            raw_chunk_ov,
            "HARNESS_RETRIEVAL_CHUNK_OVERLAP",
            minimum=0,
            maximum=ret_chunk_size - 1,
        )
        if raw_chunk_ov
        else min(DEFAULT_RETRIEVAL_CHUNK_OVERLAP, ret_chunk_size - 1)
    )

    raw_rrf_k = env.get("HARNESS_RETRIEVAL_RRF_K", "").strip()
    ret_rrf_k = (
        _parse_int(raw_rrf_k, "HARNESS_RETRIEVAL_RRF_K", minimum=1, maximum=500)
        if raw_rrf_k
        else DEFAULT_RETRIEVAL_RRF_K
    )

    raw_upload_bytes = env.get("HARNESS_RETRIEVAL_MAX_UPLOAD_BYTES", "").strip()
    ret_max_upload = (
        _parse_int(
            raw_upload_bytes,
            "HARNESS_RETRIEVAL_MAX_UPLOAD_BYTES",
            minimum=1024,
            maximum=100_000_000,
        )
        if raw_upload_bytes
        else DEFAULT_RETRIEVAL_MAX_UPLOAD_BYTES
    )

    return APISettings(
        app_name=app_name,
        api_version=api_version,
        environment=environment,
        host=host,
        port=port,
        log_level=log_level,
        request_timeout_seconds=request_timeout,
        readiness_probe_timeout_seconds=readiness_timeout,
        gateway_max_calls=gateway_max_calls,
        allow_hybrid_fallback=allow_hybrid_fallback,
        database_url=database_url,
        db_auto_migrate=db_auto_migrate,
        max_history_messages=max_history_messages,
        default_conversation_page_limit=default_conv_limit,
        default_message_page_limit=default_msg_limit,
        max_page_limit=max_page_limit,
        context_safety_margin_tokens=safety_margin,
        context_output_reserve_tokens=output_reserve,
        context_max_input_tokens=max_input_tokens,
        context_max_history_messages=ctx_max_hist,
        context_estimation_mode=est_mode,
        memory_extraction_mode=mem_mode,
        memory_extraction_timeout_seconds=mem_timeout,
        memory_max_tokens=mem_max_tokens,
        memory_top_k=mem_top_k,
        memory_min_confidence=mem_min_conf,
        retrieval_max_tokens=ret_max_tokens,
        retrieval_top_k=ret_top_k,
        retrieval_chunk_size_tokens=ret_chunk_size,
        retrieval_chunk_overlap_tokens=ret_chunk_overlap,
        retrieval_rrf_k=ret_rrf_k,
        retrieval_max_upload_bytes=ret_max_upload,
        dotenv_path=resolved_dotenv,
    )
