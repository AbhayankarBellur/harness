"""Deterministic second-stage reranking over scoped candidate chunks."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence

from db.models import DocumentScope

from .types import RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9_]{2,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "when",
        "where",
        "how",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "will",
        "would",
        "could",
        "should",
        "about",
        "into",
        "using",
    }
)

_SCOPE_BOOST: dict[str, float] = {
    DocumentScope.CONVERSATION.value: 0.04,
    DocumentScope.PROJECT.value: 0.03,
    DocumentScope.WORKSPACE.value: 0.01,
    DocumentScope.GLOBAL.value: 0.0,
}


def _keywords(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS}


class BaseReranker(ABC):
    """Abstract interface for second-stage retrieval rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
        max_chunks_per_document: int | None = None,
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` reranked chunks with ``rerank_score`` populated."""


class DeterministicSignalReranker(BaseReranker):
    """Zero-GPU second-stage reranker using phrase match, heading alignment, scope & diversity."""

    def __init__(self, *, max_chunks_per_document: int | None = 3) -> None:
        self.default_max_chunks_per_document = max_chunks_per_document

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
        max_chunks_per_document: int | None = None,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []

        q_lower = " ".join(query.lower().split())
        q_terms = _keywords(query)
        raw_words = [w for w in _WORD_RE.findall(q_lower) if w not in _STOPWORDS]
        bigrams = [
            f"{raw_words[i]} {raw_words[i + 1]}" for i in range(len(raw_words) - 1)
        ]

        scored: list[RetrievedChunk] = []
        for item in candidates:
            ch = item.chunk
            content_lower = " ".join(ch.content.lower().split())
            heading_text = f"{ch.document_title} {ch.section_path or ''}".lower()

            # Exact multi-word phrase or bigram match
            phrase_bonus = 0.0
            if len(raw_words) >= 2 and q_lower in content_lower:
                phrase_bonus = 0.22
            elif bigrams and any(bg in content_lower for bg in bigrams):
                phrase_bonus = 0.14

            # Title / section_path keyword alignment
            heading_terms = _keywords(heading_text)
            heading_bonus = (
                0.15 * (len(q_terms & heading_terms) / len(q_terms))
                if q_terms and heading_terms
                else 0.0
            )

            # Query keyword coverage inside chunk body
            body_terms = _keywords(content_lower)
            coverage_bonus = (
                0.10 * (len(q_terms & body_terms) / len(q_terms))
                if q_terms and body_terms
                else 0.0
            )

            scope_bonus = _SCOPE_BOOST.get(ch.scope, 0.0)
            rerank_val = round(
                min(
                    1.0,
                    0.55 * item.score
                    + phrase_bonus
                    + heading_bonus
                    + coverage_bonus
                    + scope_bonus,
                ),
                4,
            )
            scored.append(
                RetrievedChunk(
                    chunk=ch,
                    score=rerank_val,
                    lexical_score=item.lexical_score,
                    vector_score=item.vector_score,
                    rrf_score=item.rrf_score,
                    rerank_score=rerank_val,
                    retrieval_sources=item.retrieval_sources,
                )
            )

        scored.sort(
            key=lambda x: (-x.score, -x.lexical_score, -x.vector_score, x.chunk.chunk_index)
        )

        doc_cap = (
            max_chunks_per_document
            if max_chunks_per_document is not None
            else self.default_max_chunks_per_document
        )
        if doc_cap is None or doc_cap <= 0:
            return scored[:top_k]

        selected: list[RetrievedChunk] = []
        per_doc_counts: dict[str, int] = defaultdict(int)
        for item in scored:
            did = item.chunk.document_id
            if per_doc_counts[did] >= doc_cap:
                continue
            per_doc_counts[did] += 1
            selected.append(item)
            if len(selected) >= top_k:
                break
        return selected
