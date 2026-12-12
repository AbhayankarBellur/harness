"""MemoryEngine facade coordinating extraction, persistence lifecycle, and retrieval."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from db import MemoryScope, MemorySourceType
from db.models import utc_now

from .extractor import (
    DeterministicMemoryExtractor,
    ModelAssistedMemoryExtractor,
    safe_classify_extraction_error,
)
from .repository import MemoryRepository
from .retriever import MemoryRetriever
from .types import ExtractionBatchSummary, ExtractionModeLiteral, MemoryCandidate, RetrievalResult


class MemoryEngine:
    """Coordinates P6 retrieval and post-turn memory extraction/lifecycle updates."""

    def __init__(
        self,
        repository: MemoryRepository,
        *,
        retriever: MemoryRetriever | None = None,
        deterministic_extractor: DeterministicMemoryExtractor | None = None,
        model_extractor: ModelAssistedMemoryExtractor | None = None,
        default_extraction_mode: ExtractionModeLiteral = "deterministic",
    ) -> None:
        self.repository = repository
        self.retriever = retriever or MemoryRetriever(repository)
        self.deterministic_extractor = (
            deterministic_extractor or DeterministicMemoryExtractor()
        )
        self.model_extractor = model_extractor
        self.default_extraction_mode: ExtractionModeLiteral = default_extraction_mode

    def retrieve_for_turn(
        self,
        *,
        query: str,
        workspace_id: str,
        project_id: str | None,
        conversation_id: str,
        include_global: bool = True,
        limit: int | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant active memories within strict workspace/project/conversation scope."""
        return self.retriever.retrieve(
            query=query,
            workspace_id=workspace_id,
            project_id=project_id,
            conversation_id=conversation_id,
            include_global=include_global,
            limit=limit,
        )

    def _resolve_target_scope(
        self,
        candidate: MemoryCandidate,
        *,
        workspace_id: str,
        project_id: str | None,
        conversation_id: str,
    ) -> tuple[str, str | None, str | None, str | None]:
        # Approved Decision #3:
        # - Project conversation defaults to 'project'
        # - Standalone conversation defaults to 'conversation'
        # - Workspace scope only on explicit candidate signal
        # - Global scope is NEVER assigned automatically
        if candidate.scope == MemoryScope.WORKSPACE:
            return MemoryScope.WORKSPACE.value, workspace_id, None, None
        if project_id is not None:
            return MemoryScope.PROJECT.value, workspace_id, project_id, None
        return MemoryScope.CONVERSATION.value, workspace_id, None, conversation_id

    def extract_and_store_turn(
        self,
        *,
        workspace_id: str,
        project_id: str | None,
        conversation_id: str,
        user_message_id: str,
        assistant_message_id: str,
        user_content: str,
        assistant_content: str,
        prior_assistant_content: str = "",
        tool_results: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        mode: ExtractionModeLiteral | None = None,
    ) -> ExtractionBatchSummary:
        """Idempotently extract durable memories from a completed turn without failing the turn."""
        resolved_mode: ExtractionModeLiteral = mode or self.default_extraction_mode
        if resolved_mode == "off":
            return ExtractionBatchSummary(status="skipped_off", extractor_mode=resolved_mode)

        existing = self.repository.get_extraction_run(
            assistant_message_id=assistant_message_id,
            extractor_mode=resolved_mode,
        )
        if existing is not None:
            return existing

        try:
            candidates: list[MemoryCandidate] = []
            source_map: dict[str, str] = {}

            if resolved_mode in ("deterministic", "hybrid"):
                det = self.deterministic_extractor.extract(
                    user_content=user_content,
                    assistant_content=assistant_content,
                    prior_assistant_content=prior_assistant_content,
                    tool_results=tool_results,
                )
                for c in det:
                    candidates.append(c)
                    source_map[c.canonical_key] = MemorySourceType.DETERMINISTIC.value

            if resolved_mode == "model" or (
                resolved_mode == "hybrid" and not candidates
            ):
                if self.model_extractor is not None:
                    mod = self.model_extractor.extract(
                        user_content=user_content,
                        assistant_content=assistant_content,
                    )
                    for c in mod:
                        if c.canonical_key not in source_map:
                            candidates.append(c)
                            source_map[c.canonical_key] = MemorySourceType.MODEL_EXTRACTED.value

            created = 0
            updated = 0
            superseded = 0
            dedup = 0
            now = utc_now()

            for cand in candidates:
                scope, ws_id, proj_id, conv_id = self._resolve_target_scope(
                    cand,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    conversation_id=conversation_id,
                )
                expires_at = (
                    now + timedelta(days=cand.ttl_days)
                    if cand.ttl_days is not None
                    else None
                )
                merged_meta = {"signal_type": cand.signal_type.value, **cand.metadata}
                _, outcome = self.repository.upsert_memory(
                    category=cand.category.value,
                    scope=scope,
                    content=cand.content,
                    canonical_key=cand.canonical_key,
                    confidence=cand.confidence,
                    source_type=source_map.get(
                        cand.canonical_key, MemorySourceType.DETERMINISTIC.value
                    ),
                    workspace_id=ws_id,
                    project_id=proj_id,
                    conversation_id=conv_id,
                    source_conversation_id=conversation_id,
                    source_message_id=user_message_id,
                    expires_at=expires_at,
                    metadata=merged_meta,
                )
                if outcome == "created":
                    created += 1
                elif outcome == "updated":
                    updated += 1
                elif outcome == "superseded":
                    superseded += 1
                else:
                    dedup += 1

            self.repository.record_extraction_run(
                conversation_id=conversation_id,
                user_message_id=user_message_id,
                assistant_message_id=assistant_message_id,
                extractor_mode=resolved_mode,
                status="completed",
                memories_created=created,
                memories_updated=updated,
                memories_superseded=superseded,
                memories_deduplicated=dedup,
            )
            return ExtractionBatchSummary(
                status="completed",
                extractor_mode=resolved_mode,
                memories_created=created,
                memories_updated=updated,
                memories_superseded=superseded,
                memories_deduplicated=dedup,
            )
        except Exception as exc:
            err_cat, err_msg = safe_classify_extraction_error(exc)
            self.repository.record_extraction_run(
                conversation_id=conversation_id,
                user_message_id=user_message_id,
                assistant_message_id=assistant_message_id,
                extractor_mode=resolved_mode,
                status="failed",
                error_category=err_cat,
                error_message=err_msg,
            )
            return ExtractionBatchSummary(
                status="failed",
                extractor_mode=resolved_mode,
                error_category=err_cat,
                error_message=err_msg,
            )
