"""P7 RetrievalEngine & IngestionPipeline orchestrating parsing, chunking, indexing, hybrid fusion, and reranking."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from typing import Any

from context.estimator import TokenEstimator

from .chunker import StructureAwareChunker
from .embeddings import (
    BaseEmbeddingProvider,
    build_default_embedding_provider,
)
from .parsers import ParserRegistry
from .repository import RetrievalRepository, compute_content_hash
from .reranker import BaseReranker, DeterministicSignalReranker
from .types import (
    Citation,
    DocumentChunkDTO,
    IngestionResult,
    MetadataFilter,
    RetrievalSearchResult,
    RetrievalStrategyError,
    RetrievalStrategyLiteral,
    RetrievedChunk,
)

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
    }
)


def _portable_chunk_lexical_scores(
    query: str, chunks: Sequence[DocumentChunkDTO]
) -> dict[str, float]:
    q_terms = {
        tok for tok in _TERM_RE.findall(query.lower()) if tok not in _STOPWORDS
    }
    if not q_terms or not chunks:
        return {}

    n_docs = len(chunks)
    doc_terms_list = [
        {
            tok
            for tok in _TERM_RE.findall(
                f"{ch.document_title} {ch.section_path or ''} {ch.content}".lower()
            )
            if tok not in _STOPWORDS
        }
        for ch in chunks
    ]
    df = {
        term: sum(1 for dt in doc_terms_list if term in dt)
        for term in q_terms
    }
    raw_scores: dict[str, float] = {}
    for ch, d_terms in zip(chunks, doc_terms_list):
        overlap = q_terms & d_terms
        if not overlap:
            continue
        score = 0.0
        for term in overlap:
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            score += idf + 1.0
        raw_scores[ch.id] = score / max(1.0, math.sqrt(len(q_terms)))

    if not raw_scores:
        return {}
    max_val = max(raw_scores.values()) or 1.0
    return {cid: round(min(1.0, val / max_val), 4) for cid, val in raw_scores.items()}


def build_citations(items: Sequence[RetrievedChunk]) -> list[Citation]:
    """Convert ranked chunks into structured traceable ``Citation`` objects."""
    citations: list[Citation] = []
    for idx, item in enumerate(items, start=1):
        ch = item.chunk
        citations.append(
            Citation(
                citation_id=f"S{idx}",
                document_id=ch.document_id,
                chunk_id=ch.id,
                title=ch.document_title,
                source_type=ch.source_type,
                source_uri=ch.document_source_uri,
                page_number=ch.page_number,
                section_path=ch.section_path,
                char_start=ch.char_start,
                char_end=ch.char_end,
                chunk_index=ch.chunk_index,
                score=item.score,
            )
        )
    return citations


class RetrievalEngine:
    """Coordinator for P7 document ingestion, indexing, hybrid search, and reranking."""

    def __init__(
        self,
        repository: RetrievalRepository,
        *,
        parser_registry: ParserRegistry | None = None,
        token_estimator: TokenEstimator | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
        reranker: BaseReranker | None = None,
        default_chunk_size_tokens: int = 300,
        default_chunk_overlap_tokens: int = 40,
        default_top_k: int = 5,
        rrf_k: int = 60,
    ) -> None:
        self.repository = repository
        self.parser_registry = parser_registry or ParserRegistry()
        self.token_estimator = token_estimator or TokenEstimator(mode="auto")
        self.embedding_provider = embedding_provider or build_default_embedding_provider()
        self.reranker = reranker or DeterministicSignalReranker(max_chunks_per_document=3)
        self.default_chunk_size_tokens = default_chunk_size_tokens
        self.default_chunk_overlap_tokens = default_chunk_overlap_tokens
        self.default_top_k = default_top_k
        self.rrf_k = max(1, rrf_k)

    def ingest_document(
        self,
        *,
        content: str | bytes,
        scope: str,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        external_source_key: str | None = None,
        title: str | None = None,
        source_type: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
        source_uri: str | None = None,
        tags: Sequence[str] = (),
        metadata: dict[str, Any] | None = None,
        chunk_size_tokens: int | None = None,
        chunk_overlap_tokens: int | None = None,
        force_reindex: bool = False,
    ) -> IngestionResult:
        started = time.perf_counter()
        raw_bytes = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        content_hash = compute_content_hash(raw_bytes)

        parsed = self.parser_registry.parse(
            raw_bytes,
            title=title,
            source_type=source_type,
            filename=filename,
            mime_type=mime_type,
        )
        c_size = (
            chunk_size_tokens
            if chunk_size_tokens is not None
            else self.default_chunk_size_tokens
        )
        c_overlap = (
            chunk_overlap_tokens
            if chunk_overlap_tokens is not None
            else self.default_chunk_overlap_tokens
        )
        chunker = StructureAwareChunker(
            token_estimator=self.token_estimator,
            chunk_size_tokens=c_size,
            chunk_overlap_tokens=c_overlap,
        )
        drafts = chunker.chunk(parsed)
        vectors = self.embedding_provider.embed_texts([d.content for d in drafts])
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)

        doc_dto, outcome, chunks_written, emb_written = (
            self.repository.upsert_document_with_chunks(
                scope=scope,
                workspace_id=workspace_id,
                project_id=project_id,
                conversation_id=conversation_id,
                external_source_key=external_source_key or source_uri or filename,
                title=parsed.title,
                source_type=parsed.source_type,
                source_uri=source_uri or filename,
                mime_type=parsed.mime_type,
                content_hash=content_hash,
                tags=tags,
                metadata=metadata or {},
                chunk_drafts=drafts,
                embedding_model_key=self.embedding_provider.spec.model_key,
                vectors=vectors,
                embedding_dimensions=self.embedding_provider.spec.dimensions,
                force_reindex=force_reindex,
                duration_ms=duration_ms,
            )
        )
        warnings: list[str] = []
        if not self.embedding_provider.spec.is_neural:
            warnings.append(
                f"Indexed vectors with offline deterministic hash embedder ({self.embedding_provider.spec.model_key}); not neural semantic embeddings."
            )
        return IngestionResult(
            document=doc_dto,
            ingestion_status=outcome,  # type: ignore[arg-type]
            chunks_written=chunks_written,
            embeddings_written=emb_written,
            embedding_model_key=self.embedding_provider.spec.model_key,
            is_neural_embedding=self.embedding_provider.spec.is_neural,
            warnings=warnings,
        )

    def reindex_document(
        self,
        document_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
    ) -> IngestionResult:
        started = time.perf_counter()
        provider = embedding_provider or self.embedding_provider
        doc_dto, chunks = self.repository.get_active_chunks_for_reindex(
            document_id,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
        )
        vectors = provider.embed_texts([ch.content for ch in chunks])
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        updated_doc = self.repository.save_reindexed_embeddings(
            document_id=doc_dto.id,
            chunk_ids=[ch.id for ch in chunks],
            embedding_model_key=provider.spec.model_key,
            vectors=vectors,
            embedding_dimensions=provider.spec.dimensions,
            duration_ms=duration_ms,
        )
        warnings: list[str] = []
        if not provider.spec.is_neural:
            warnings.append(
                f"Re-indexed with offline deterministic hash embedder ({provider.spec.model_key}); not neural semantic embeddings."
            )
        return IngestionResult(
            document=updated_doc,
            ingestion_status="updated_reindexed",
            chunks_written=0,
            embeddings_written=len(chunks),
            embedding_model_key=provider.spec.model_key,
            is_neural_embedding=provider.spec.is_neural,
            warnings=warnings,
        )

    def search(
        self,
        *,
        query: str,
        workspace_id: str | None = None,
        project_id: str | None = None,
        conversation_id: str | None = None,
        include_global: bool = True,
        strategy: RetrievalStrategyLiteral = "hybrid",
        rerank: bool = True,
        top_k: int | None = None,
        max_chunks_per_document: int | None = None,
        filters: MetadataFilter | None = None,
        embedding_provider: BaseEmbeddingProvider | None = None,
    ) -> RetrievalSearchResult:
        started = time.perf_counter()
        resolved_top_k = top_k if top_k is not None else self.default_top_k
        provider = embedding_provider or self.embedding_provider
        warnings: list[str] = []

        eligible = self.repository.list_eligible_chunks_for_scope(
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
            include_global=include_global,
            filters=filters,
        )
        if not eligible:
            return RetrievalSearchResult(
                items=[],
                total_candidates_scanned=0,
                strategy_requested=strategy,
                strategy_used="empty",
                embedding_model_key=provider.spec.model_key if strategy != "lexical" else None,
                is_neural_embedding=provider.spec.is_neural if strategy != "lexical" else False,
                reranked=False,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        eligible_map = {ch.id: ch for ch in eligible}
        eligible_ids = set(eligible_map.keys())

        lex_scores: dict[str, float] = {}
        vec_scores: dict[str, float] = {}
        used_lexical = False
        used_vector = False

        # 1. Lexical retrieval stage (SQLite FTS5 BM25 + safe portable smoothed-IDF blend)
        if strategy in ("lexical", "hybrid"):
            used_lexical = True
            portable_scores = _portable_chunk_lexical_scores(query, eligible)
            try:
                fts_scores = self.repository.fts_rank_chunks(
                    query=query,
                    eligible_chunk_ids=eligible_ids,
                )
            except Exception as exc:
                warnings.append(
                    f"FTS5 chunk query failed ({type(exc).__name__}); used portable lexical fallback."
                )
                lex_scores = portable_scores
            else:
                if fts_scores:
                    lex_scores = {
                        cid: round(
                            max(fts_scores.get(cid, 0.0), portable_scores.get(cid, 0.0)),
                            4,
                        )
                        for cid in eligible_ids
                        if fts_scores.get(cid, 0.0) > 0.0
                        or portable_scores.get(cid, 0.0) > 0.0
                    }
                else:
                    lex_scores = portable_scores

        # 2. Vector retrieval stage (scoped float32 cosine similarity)
        if strategy in ("semantic", "hybrid"):
            try:
                q_vec = provider.embed_query(query)
                vec_scores, missing = self.repository.vector_rank_chunks(
                    query_vector=q_vec,
                    eligible_chunk_ids=eligible_ids,
                    embedding_model_key=provider.spec.model_key,
                )
                used_vector = True
                if missing > 0:
                    warnings.append(
                        f"{missing} eligible chunk(s) had no embedding for {provider.spec.model_key}."
                    )
                if not provider.spec.is_neural:
                    warnings.append(
                        f"Vector similarity used offline deterministic hash embeddings ({provider.spec.model_key}), not neural semantic embeddings."
                    )
            except Exception as exc:
                if strategy == "semantic":
                    raise RetrievalStrategyError(
                        f"Semantic retrieval failed because embedding provider failed: {exc}",
                        code="semantic_retrieval_unavailable",
                    ) from exc
                warnings.append(
                    f"Embedding query failed ({type(exc).__name__}); degraded to lexical-only within hybrid search."
                )

        # 3. Combine scores into ranked candidate list
        fused: list[RetrievedChunk] = []
        if strategy == "lexical":
            for cid, l_score in lex_scores.items():
                if l_score <= 0.0:
                    continue
                fused.append(
                    RetrievedChunk(
                        chunk=eligible_map[cid],
                        score=l_score,
                        lexical_score=l_score,
                        vector_score=0.0,
                        rrf_score=l_score,
                        rerank_score=0.0,
                        retrieval_sources=("lexical",),
                    )
                )
            strategy_used = "lexical_fts5"
        elif strategy == "semantic":
            for cid, v_score in vec_scores.items():
                if v_score < 0.05:
                    continue
                fused.append(
                    RetrievedChunk(
                        chunk=eligible_map[cid],
                        score=v_score,
                        lexical_score=0.0,
                        vector_score=v_score,
                        rrf_score=v_score,
                        rerank_score=0.0,
                        retrieval_sources=("semantic",),
                    )
                )
            strategy_used = "vector_cosine"
        else:
            lex_ordered = sorted(
                ((cid, s) for cid, s in lex_scores.items() if s > 0.0),
                key=lambda kv: (-kv[1], kv[0]),
            )
            vec_ordered = sorted(
                ((cid, s) for cid, s in vec_scores.items() if s >= 0.05),
                key=lambda kv: (-kv[1], kv[0]),
            )
            lex_rank = {cid: idx for idx, (cid, _) in enumerate(lex_ordered, start=1)}
            vec_rank = {cid: idx for idx, (cid, _) in enumerate(vec_ordered, start=1)}
            candidate_ids = set(lex_rank.keys()) | set(vec_rank.keys())

            max_rrf = 1.0 / (self.rrf_k + 1)
            for cid in candidate_ids:
                sources: list[str] = []
                rrf_raw = 0.0
                if cid in lex_rank:
                    rrf_raw += 0.5 / (self.rrf_k + lex_rank[cid])
                    sources.append("lexical")
                if cid in vec_rank:
                    rrf_raw += 0.5 / (self.rrf_k + vec_rank[cid])
                    sources.append("semantic")
                norm_rrf = round(min(1.0, rrf_raw / max_rrf), 4)
                fused.append(
                    RetrievedChunk(
                        chunk=eligible_map[cid],
                        score=norm_rrf,
                        lexical_score=float(lex_scores.get(cid, 0.0)),
                        vector_score=float(vec_scores.get(cid, 0.0)),
                        rrf_score=norm_rrf,
                        rerank_score=0.0,
                        retrieval_sources=tuple(sources),
                    )
                )
            strategy_used = (
                "hybrid_rrf"
                if (used_lexical and used_vector)
                else "hybrid_lexical_fallback"
            )

        fused.sort(
            key=lambda x: (-x.score, -x.lexical_score, -x.vector_score, x.chunk.chunk_index)
        )

        # 4. Deterministic second-stage reranking (optional toggle)
        final_items: list[RetrievedChunk]
        did_rerank = False
        if rerank and fused:
            final_items = self.reranker.rerank(
                query,
                fused[: max(resolved_top_k * 4, 20)],
                top_k=resolved_top_k,
                max_chunks_per_document=max_chunks_per_document,
            )
            did_rerank = True
        else:
            final_items = fused[:resolved_top_k]

        return RetrievalSearchResult(
            items=final_items,
            total_candidates_scanned=len(eligible),
            strategy_requested=strategy,
            strategy_used=strategy_used,
            embedding_model_key=provider.spec.model_key if used_vector else None,
            is_neural_embedding=provider.spec.is_neural if used_vector else False,
            reranked=did_rerank,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            warnings=warnings,
        )
