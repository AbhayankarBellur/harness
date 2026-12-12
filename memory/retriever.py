"""SQLite FTS5 + portable lexical memory retriever with strict scope & relevance gates."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone

from db import MemoryCategory, MemoryScope
from db.models import utc_now

from .repository import MemoryRepository
from .types import MemoryDTO, RetrievalResult, ScoredMemory

_TERM_RE = re.compile(r"[A-Za-z0-9_]{2,}")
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
        "please",
        "calculate",
        "compute",
        "total",
        "cost",
        "many",
    }
)

_SCOPE_WEIGHTS: dict[str, float] = {
    MemoryScope.CONVERSATION.value: 1.0,
    MemoryScope.PROJECT.value: 0.85,
    MemoryScope.WORKSPACE.value: 0.65,
    MemoryScope.GLOBAL.value: 0.45,
}


def _tokenize_keywords(text: str) -> set[str]:
    return {
        tok
        for tok in _TERM_RE.findall(text.lower())
        if tok not in _STOPWORDS
    }


def _portable_lexical_scores(query: str, candidates: list[MemoryDTO]) -> dict[str, float]:
    """Portable BM25/overlap scorer when FTS5 is unavailable or non-SQLite DB is used."""
    q_terms = _tokenize_keywords(query)
    if not q_terms or not candidates:
        return {}

    n_docs = len(candidates)
    doc_terms_list = [
        _tokenize_keywords(f"{mem.content} {mem.canonical_key}") for mem in candidates
    ]
    df: dict[str, int] = {}
    for term in q_terms:
        df[term] = sum(1 for dt in doc_terms_list if term in dt)

    raw_scores: dict[str, float] = {}
    for mem, d_terms in zip(candidates, doc_terms_list):
        overlap = q_terms & d_terms
        if not overlap:
            continue
        score = 0.0
        for term in overlap:
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            score += idf + 1.0
        raw_scores[mem.id] = score / max(1.0, math.sqrt(len(q_terms)))

    if not raw_scores:
        return {}
    max_raw = max(raw_scores.values()) or 1.0
    return {mid: round(min(1.0, val / max_raw), 4) for mid, val in raw_scores.items()}


def _recency_score(updated_at: datetime, now: datetime) -> float:
    ts = updated_at if updated_at.tzinfo is not None else updated_at.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (now - ts).total_seconds() / 86400.0)
    return round(1.0 / (1.0 + age_days / 30.0), 4)


class MemoryRetriever:
    """Selects scope-compatible, non-expired, relevant memories without embeddings."""

    def __init__(
        self,
        repository: MemoryRepository,
        *,
        top_k: int = 6,
        min_confidence: float = 0.65,
        min_lexical_relevance: float = 0.05,
        use_fts: bool = True,
    ) -> None:
        self.repository = repository
        self.top_k = top_k
        self.min_confidence = min_confidence
        self.min_lexical_relevance = min_lexical_relevance
        self.use_fts = use_fts

    def retrieve(
        self,
        *,
        query: str,
        workspace_id: str,
        project_id: str | None,
        conversation_id: str,
        include_global: bool = True,
        limit: int | None = None,
    ) -> RetrievalResult:
        candidates = self.repository.list_eligible_for_scope(
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
            include_global=include_global,
        )
        if not candidates:
            return RetrievalResult(selected=[], total_candidates_scanned=0, method="empty")

        eligible = [m for m in candidates if m.confidence >= self.min_confidence]
        if not eligible:
            return RetrievalResult(
                selected=[],
                total_candidates_scanned=len(candidates),
                method="filtered_confidence",
            )

        warnings: list[str] = []
        fts_scores: dict[str, float] | None = None
        if self.use_fts:
            try:
                fts_scores = self.repository.fts_rank_candidates(query=query)
            except Exception as exc:
                fts_scores = None
                warnings.append(
                    f"FTS5 retrieval failed ({type(exc).__name__}); used portable lexical fallback."
                )

        if fts_scores is not None:
            # Blend normalized FTS5 score with exact keyword overlap fallback for short tokens
            portable = _portable_lexical_scores(query, eligible)
            method = "sqlite_fts5_bm25"
            lexical_map = {
                m.id: max(fts_scores.get(m.id, 0.0), portable.get(m.id, 0.0))
                for m in eligible
            }
        else:
            method = "portable_lexical_bm25"
            lexical_map = _portable_lexical_scores(query, eligible)

        now = utc_now()
        scored: list[ScoredMemory] = []
        for mem in eligible:
            lex = float(lexical_map.get(mem.id, 0.0))
            is_high_conf_active_pref = (
                mem.category == MemoryCategory.USER_PREFERENCE.value
                and mem.scope in (MemoryScope.CONVERSATION.value, MemoryScope.PROJECT.value)
                and mem.confidence >= 0.80
            )
            if lex < self.min_lexical_relevance and not is_high_conf_active_pref:
                continue

            scope_spec = _SCOPE_WEIGHTS.get(mem.scope, 0.5)
            rec = _recency_score(mem.updated_at, now)
            conf = float(mem.confidence)
            total = round(0.45 * lex + 0.25 * scope_spec + 0.15 * rec + 0.15 * conf, 4)
            scored.append(
                ScoredMemory(
                    memory=mem,
                    score=total,
                    lexical_relevance=lex,
                    scope_specificity=scope_spec,
                    recency_score=rec,
                    confidence_score=conf,
                    retrieval_method=method,
                )
            )

        scored.sort(
            key=lambda item: (item.score, item.memory.confidence, item.memory.updated_at),
            reverse=True,
        )
        cap = limit if limit is not None else self.top_k
        selected = scored[: max(0, cap)]
        if selected:
            self.repository.mark_memories_accessed([s.memory.id for s in selected])
        return RetrievalResult(
            selected=selected,
            total_candidates_scanned=len(eligible),
            method=method,
            warnings=warnings,
        )
