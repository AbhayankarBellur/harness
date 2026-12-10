"""Model-aware token estimation with tiktoken and conservative fallback."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

EstimationMode = Literal["auto", "tiktoken", "heuristic"]

_MESSAGE_FRAMING_TOKENS = 4
_CONVERSATION_PRIMING_TOKENS = 3
_CHARS_PER_TOKEN_CONSERVATIVE = 3.5


@dataclass(frozen=True)
class TokenEstimate:
    """Estimated token count with provenance and approximation flag."""

    tokens: int
    approximate: bool
    method: str


def _resolve_tiktoken_encoding_name(model_id: str | None) -> str:
    lowered = (model_id or "").lower()
    if any(tag in lowered for tag in ("gpt-4o", "gpt-4.1", "o1", "o3", "o4")):
        return "o200k_base"
    return "cl100k_base"


class TokenEstimator:
    """Estimates tokens for text, chat messages, and tool JSON schemas."""

    def __init__(self, mode: EstimationMode = "auto") -> None:
        if mode not in ("auto", "tiktoken", "heuristic"):
            raise ValueError(f"Unsupported token estimation mode: {mode!r}")
        self.mode: EstimationMode = mode
        self._encoders: dict[str, Any] = {}

    def _get_encoder(self, encoding_name: str) -> Any | None:
        if self.mode == "heuristic":
            return None
        if encoding_name in self._encoders:
            return self._encoders[encoding_name]
        try:
            import tiktoken

            enc = tiktoken.get_encoding(encoding_name)
            self._encoders[encoding_name] = enc
            return enc
        except Exception:
            if self.mode == "tiktoken":
                raise
            return None

    def estimate_text(
        self,
        text: str,
        *,
        model_id: str | None = None,
    ) -> TokenEstimate:
        if not text:
            return TokenEstimate(tokens=0, approximate=False, method="empty")

        encoding_name = _resolve_tiktoken_encoding_name(model_id)
        encoder = self._get_encoder(encoding_name)
        if encoder is not None:
            count = len(encoder.encode(text))
            return TokenEstimate(
                tokens=count,
                approximate=True,
                method=f"tiktoken:{encoding_name}",
            )

        fallback_count = max(1, math.ceil(len(text) / _CHARS_PER_TOKEN_CONSERVATIVE))
        return TokenEstimate(
            tokens=fallback_count,
            approximate=True,
            method="heuristic:chars_per_3.5",
        )

    def estimate_message(
        self,
        role: str,
        content: str,
        *,
        model_id: str | None = None,
    ) -> TokenEstimate:
        content_est = self.estimate_text(content, model_id=model_id)
        role_est = self.estimate_text(role, model_id=model_id)
        total = _MESSAGE_FRAMING_TOKENS + role_est.tokens + content_est.tokens
        return TokenEstimate(
            tokens=total,
            approximate=True,
            method=content_est.method,
        )

    def estimate_tool_schemas(
        self,
        tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]] | None = None,
        *,
        model_id: str | None = None,
    ) -> TokenEstimate:
        if not tools:
            return TokenEstimate(tokens=0, approximate=False, method="none")

        schemas: list[dict[str, Any]] = []
        for item in tools:
            if isinstance(item, dict):
                schemas.append(item)
            else:
                schemas.append(convert_to_openai_tool(item))

        serialized = json.dumps(schemas, separators=(",", ":"), ensure_ascii=False)
        return self.estimate_text(serialized, model_id=model_id)

    @property
    def priming_tokens(self) -> int:
        return _CONVERSATION_PRIMING_TOKENS
