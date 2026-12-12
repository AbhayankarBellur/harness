"""Replaceable embedding abstractions: deterministic offline hash embedder & OpenAI-compatible HTTP client."""

from __future__ import annotations

import array
import hashlib
import math
import os
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from gateway.errors import ErrorCategory, redact_gateway_secrets
from gateway.providers import ProviderHealthReport, _probe_models_endpoint

from .types import EmbeddingProviderError

_TOK_RE = re.compile(r"[a-z0-9_]{2,}")


@dataclass(frozen=True)
class EmbeddingSpec:
    """Metadata describing an embedding model and its vector space."""

    model_key: str
    provider: str
    model_id: str
    dimensions: int
    is_neural: bool
    batch_size: int = 32
    timeout_seconds: float = 15.0

    def __post_init__(self) -> None:
        if self.dimensions <= 0:
            raise ValueError("dimensions must be positive.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")


class VectorCodec:
    """Compact float32 binary codec and pure-Python cosine similarity helpers."""

    @staticmethod
    def l2_norm(vector: Sequence[float]) -> float:
        return math.sqrt(sum(float(x) * float(x) for x in vector))

    @staticmethod
    def pack_float32(vector: Sequence[float]) -> tuple[bytes, float]:
        arr = array.array("f", (float(x) for x in vector))
        if sys.byteorder != "little":
            arr.byteswap()
        norm = VectorCodec.l2_norm(arr)
        return arr.tobytes(), float(norm)

    @staticmethod
    def unpack_float32(blob: bytes) -> array.array:
        arr = array.array("f")
        arr.frombytes(blob)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr

    @staticmethod
    def cosine_similarity(
        vec_a: Sequence[float],
        norm_a: float,
        vec_b: Sequence[float],
        norm_b: float,
    ) -> float:
        if norm_a <= 0.0 or norm_b <= 0.0 or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        sim = dot / (norm_a * norm_b)
        return max(-1.0, min(1.0, float(sim)))


class BaseEmbeddingProvider(ABC):
    """Provider-agnostic interface implemented by all embedding backends."""

    spec: EmbeddingSpec

    @abstractmethod
    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> list[list[float]]:
        """Embed a sequence of document/chunk texts in order."""

    def embed_query(
        self,
        text: str,
        *,
        timeout: float | None = None,
    ) -> list[float]:
        """Embed a single query string."""
        res = self.embed_texts([text], timeout=timeout)
        return res[0]

    @abstractmethod
    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        """Probe provider availability without generating embeddings."""


class DeterministicHashEmbeddingProvider(BaseEmbeddingProvider):
    """Zero-dependency offline feature-hashing embedder (NOT neural semantic embeddings).

    Computes deterministic signed projections over lowercased unigrams and
    character trigrams using SHA-256. Explicitly sets ``spec.is_neural = False``
    so callers never confuse hash similarity with neural semantic vectors.
    """

    def __init__(
        self,
        *,
        dimensions: int = 256,
        model_key: str = "local-hash/sha256-ngram-256d",
    ) -> None:
        self.spec = EmbeddingSpec(
            model_key=model_key,
            provider="local_hash",
            model_id="sha256-ngram-hash",
            dimensions=dimensions,
            is_neural=False,
            batch_size=64,
            timeout_seconds=5.0,
        )

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "little") % self.spec.dimensions
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return bucket, sign

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.spec.dimensions
        tokens = _TOK_RE.findall(text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += sign * 1.5
            if len(tok) >= 4:
                for pos in range(len(tok) - 2):
                    tri = tok[pos : pos + 3]
                    t_idx, t_sign = self._hash_feature(f"c3:{tri}")
                    vec[t_idx] += t_sign * 0.35
        norm = VectorCodec.l2_norm(vec)
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> list[list[float]]:
        _ = timeout
        return [self._embed_one(t) for t in texts]

    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        _ = timeout
        return ProviderHealthReport(
            provider=self.spec.provider,
            reachable=True,
            models_found=(self.spec.model_id,),
            latency_ms=0.1,
        )


class OpenAICompatibleEmbeddingProvider(BaseEmbeddingProvider):
    """Neural embedding provider calling any OpenAI-compatible ``/v1/embeddings`` API."""

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        api_key: str = "EMPTY",
        dimensions: int = 384,
        provider_name: str = "openai_compatible",
        model_key: str | None = None,
        batch_size: int = 32,
        timeout_seconds: float = 15.0,
        client_factory: Any = None,
    ) -> None:
        clean_base = base_url.strip().rstrip("/")
        clean_model = model_id.strip()
        if not clean_base or not clean_model:
            raise ValueError("base_url and model_id must be non-empty.")
        self.base_url = clean_base
        self._api_key = api_key.strip() or "EMPTY"
        self._client_factory = client_factory
        self.spec = EmbeddingSpec(
            model_key=model_key or f"{provider_name}/{clean_model}",
            provider=provider_name,
            model_id=clean_model,
            dimensions=dimensions,
            is_neural=True,
            batch_size=batch_size,
            timeout_seconds=timeout_seconds,
        )

    def _build_client(self, timeout: float) -> Any:
        if self._client_factory is not None:
            return self._client_factory(
                base_url=self.base_url,
                api_key=self._api_key,
                timeout=timeout,
            )
        return OpenAI(
            base_url=self.base_url,
            api_key=self._api_key,
            timeout=timeout,
            max_retries=0,
        )

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        resolved_timeout = timeout if timeout is not None else self.spec.timeout_seconds
        client = self._build_client(resolved_timeout)
        out: list[list[float]] = []
        batch_sz = self.spec.batch_size
        try:
            for start in range(0, len(texts), batch_sz):
                batch = list(texts[start : start + batch_sz])
                resp = client.embeddings.create(
                    model=self.spec.model_id,
                    input=batch,
                )
                ordered = sorted(resp.data, key=lambda item: item.index)
                for item in ordered:
                    vec = [float(x) for x in item.embedding]
                    if len(vec) != self.spec.dimensions:
                        raise EmbeddingProviderError(
                            f"Embedding dimension mismatch for {self.spec.model_key}: "
                            f"expected {self.spec.dimensions}, got {len(vec)}.",
                            category="dimension_mismatch",
                            provider=self.spec.provider,
                        )
                    out.append(vec)
        except EmbeddingProviderError:
            raise
        except Exception as exc:
            lowered = str(exc).lower()
            category = (
                ErrorCategory.TIMEOUT.value
                if "timeout" in lowered or "timed out" in lowered
                else ErrorCategory.AUTH.value
                if "401" in lowered or "403" in lowered or "unauthorized" in lowered
                else ErrorCategory.RATE_LIMIT.value
                if "429" in lowered or "rate limit" in lowered
                else ErrorCategory.CONNECTION.value
            )
            raise EmbeddingProviderError(
                redact_gateway_secrets(
                    f"Embedding request failed for {self.spec.model_key}: {exc}"
                ),
                category=category,
                provider=self.spec.provider,
            ) from exc
        return out

    def check_health(self, timeout: float = 5.0) -> ProviderHealthReport:
        headers: dict[str, str] = {}
        if self._api_key and self._api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {self._api_key}"
        return _probe_models_endpoint(
            self.spec.provider,
            f"{self.base_url}/models",
            headers=headers,
            timeout=timeout,
        )


def build_default_embedding_provider(
    env: Mapping[str, str] | None = None,
    *,
    dotenv_path: str | Path | None = None,
) -> BaseEmbeddingProvider:
    """Resolve OpenAI-compatible neural embeddings when configured, else deterministic hash embedder."""
    if env is None:
        load_dotenv(dotenv_path=dotenv_path, override=False)
        env = os.environ

    base_url = env.get("HARNESS_EMBEDDING_BASE_URL", "").strip()
    model_id = env.get("HARNESS_EMBEDDING_MODEL", "").strip()
    if base_url and model_id:
        api_key = env.get("HARNESS_EMBEDDING_API_KEY", "").strip() or "EMPTY"
        raw_dims = env.get("HARNESS_EMBEDDING_DIMENSIONS", "").strip()
        dims = int(raw_dims) if raw_dims else 384
        raw_timeout = env.get("HARNESS_EMBEDDING_TIMEOUT", "").strip()
        timeout_s = float(raw_timeout) if raw_timeout else 15.0
        return OpenAICompatibleEmbeddingProvider(
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            dimensions=dims,
            timeout_seconds=timeout_s,
        )
    raw_hash_dims = env.get("HARNESS_HASH_EMBEDDING_DIMENSIONS", "").strip()
    hash_dims = int(raw_hash_dims) if raw_hash_dims else 256
    return DeterministicHashEmbeddingProvider(dimensions=hash_dims)
