"""Structure-aware chunker preserving exact character spans, headings, and pages."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from context.estimator import TokenEstimator

from .types import ChunkDraft, NormalizedParsedDocument, ParsedSegment

_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_subspans(
    segment: ParsedSegment,
    splitter: re.Pattern[str] | None,
) -> list[ParsedSegment]:
    """Split a segment into non-empty pieces whose offsets remain exact within normalized_text."""
    text = segment.text
    if splitter is None:
        return [segment]

    pieces: list[ParsedSegment] = []
    pos = 0
    for match in splitter.finditer(text):
        raw_slice = text[pos : match.start()]
        stripped = raw_slice.strip()
        if stripped:
            lead = len(raw_slice) - len(raw_slice.lstrip())
            trail = len(raw_slice.rstrip())
            pieces.append(
                ParsedSegment(
                    text=text[pos + lead : pos + trail],
                    char_start=segment.char_start + pos + lead,
                    char_end=segment.char_start + pos + trail,
                    page_number=segment.page_number,
                    section_path=segment.section_path,
                )
            )
        pos = match.end()

    tail = text[pos:]
    if tail.strip():
        lead = len(tail) - len(tail.lstrip())
        trail = len(tail.rstrip())
        pieces.append(
            ParsedSegment(
                text=tail[lead:trail],
                char_start=segment.char_start + pos + lead,
                char_end=segment.char_start + pos + trail,
                page_number=segment.page_number,
                section_path=segment.section_path,
            )
        )
    return pieces


class StructureAwareChunker:
    """Builds bounded, provenance-preserving chunks from normalized parsed segments."""

    def __init__(
        self,
        *,
        token_estimator: TokenEstimator | None = None,
        chunk_size_tokens: int = 300,
        chunk_overlap_tokens: int = 40,
        model_id: str | None = None,
    ) -> None:
        if chunk_size_tokens < 32:
            raise ValueError("chunk_size_tokens must be at least 32.")
        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be non-negative and smaller than chunk_size_tokens."
            )
        self.estimator = token_estimator or TokenEstimator(mode="auto")
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.model_id = model_id

    def _count_tokens(self, text: str) -> int:
        return self.estimator.estimate_text(text, model_id=self.model_id).tokens

    def _hard_window_segment(self, seg: ParsedSegment) -> list[ParsedSegment]:
        """Split an oversized single block on word/character spans inside its exact char range."""
        text = seg.text
        words = list(re.finditer(r"\S+", text))
        if len(words) <= 1:
            # Single unbroken token (e.g. URL/base64): slice conservatively by chars
            max_chars = max(64, self.chunk_size_tokens * 3)
            out: list[ParsedSegment] = []
            start_idx = 0
            while start_idx < len(text):
                end_idx = min(len(text), start_idx + max_chars)
                sub = text[start_idx:end_idx]
                out.append(
                    ParsedSegment(
                        text=sub,
                        char_start=seg.char_start + start_idx,
                        char_end=seg.char_start + end_idx,
                        page_number=seg.page_number,
                        section_path=seg.section_path,
                    )
                )
                if end_idx >= len(text):
                    break
                step = max(32, max_chars - self.chunk_overlap_tokens * 3)
                start_idx += step
            return out

        out = []
        idx = 0
        while idx < len(words):
            start_char_rel = words[idx].start()
            end_word_idx = idx
            while end_word_idx < len(words):
                cand_rel_end = words[end_word_idx].end()
                cand_text = text[start_char_rel:cand_rel_end]
                if end_word_idx > idx and self._count_tokens(cand_text) > self.chunk_size_tokens:
                    end_word_idx -= 1
                    break
                if end_word_idx == len(words) - 1:
                    break
                end_word_idx += 1

            end_char_rel = words[end_word_idx].end()
            out.append(
                ParsedSegment(
                    text=text[start_char_rel:end_char_rel],
                    char_start=seg.char_start + start_char_rel,
                    char_end=seg.char_start + end_char_rel,
                    page_number=seg.page_number,
                    section_path=seg.section_path,
                )
            )
            if end_word_idx >= len(words) - 1:
                break

            # Step back by overlap tokens when advancing
            if self.chunk_overlap_tokens <= 0:
                idx = end_word_idx + 1
            else:
                next_idx = end_word_idx + 1
                back_idx = end_word_idx
                while back_idx > idx:
                    overlap_slice = text[words[back_idx].start() : end_char_rel]
                    if self._count_tokens(overlap_slice) >= self.chunk_overlap_tokens:
                        break
                    back_idx -= 1
                idx = max(idx + 1, back_idx)
                if idx > next_idx:
                    idx = next_idx
        return out

    def _expand_atomic_segments(
        self, parsed_doc: NormalizedParsedDocument
    ) -> list[ParsedSegment]:
        atomic: list[ParsedSegment] = []
        for seg in parsed_doc.segments:
            if self._count_tokens(seg.text) <= self.chunk_size_tokens:
                atomic.append(seg)
                continue
            for para in _find_subspans(seg, _PARAGRAPH_SPLIT_RE):
                if self._count_tokens(para.text) <= self.chunk_size_tokens:
                    atomic.append(para)
                    continue
                for sent in _find_subspans(para, _SENTENCE_BREAK_RE):
                    if self._count_tokens(sent.text) <= self.chunk_size_tokens:
                        atomic.append(sent)
                    else:
                        atomic.extend(self._hard_window_segment(sent))
        return atomic

    def chunk(self, parsed_doc: NormalizedParsedDocument) -> list[ChunkDraft]:
        """Produce ordered ``ChunkDraft`` items with exact offsets in ``parsed_doc.normalized_text``."""
        atomic = self._expand_atomic_segments(parsed_doc)
        if not atomic:
            return []

        norm = parsed_doc.normalized_text
        grouped_spans: list[tuple[int, int, int | None, str | None]] = []

        # Group contiguous atomic segments that share section_path + page_number without exceeding budget.
        cur_items: list[ParsedSegment] = []

        def _flush_cur() -> None:
            if not cur_items:
                return
            span_start = cur_items[0].char_start
            span_end = cur_items[-1].char_end
            grouped_spans.append(
                (
                    span_start,
                    span_end,
                    cur_items[0].page_number,
                    cur_items[0].section_path,
                )
            )
            cur_items.clear()

        for seg in atomic:
            if not cur_items:
                cur_items.append(seg)
                continue

            same_page = seg.page_number == cur_items[0].page_number
            same_section = seg.section_path == cur_items[0].section_path
            if same_page and same_section:
                candidate_text = norm[cur_items[0].char_start : seg.char_end]
                if self._count_tokens(candidate_text) <= self.chunk_size_tokens:
                    cur_items.append(seg)
                    continue

            prev_snapshot = list(cur_items)
            _flush_cur()

            # Apply bounded tail overlap inside the same structural section/page
            if self.chunk_overlap_tokens > 0 and same_page and same_section:
                tail_segs: list[ParsedSegment] = []
                for prev_seg in reversed(prev_snapshot):
                    cand = [prev_seg, *tail_segs]
                    cand_text = norm[cand[0].char_start : seg.char_end]
                    tail_only = norm[cand[0].char_start : cand[-1].char_end]
                    if (
                        self._count_tokens(tail_only) <= self.chunk_overlap_tokens
                        and self._count_tokens(cand_text) <= self.chunk_size_tokens
                    ):
                        tail_segs = cand
                    else:
                        break
                cur_items.extend(tail_segs)

            cur_items.append(seg)

        _flush_cur()

        drafts: list[ChunkDraft] = []
        for idx, (c_start, c_end, page, sec) in enumerate(grouped_spans):
            raw_slice = norm[c_start:c_end]
            stripped = raw_slice.strip()
            if not stripped:
                continue
            lead = len(raw_slice) - len(raw_slice.lstrip())
            trail = len(raw_slice.rstrip())
            exact_start = c_start + lead
            exact_end = c_start + trail
            exact_text = norm[exact_start:exact_end]
            meta: dict[str, Any] = {}
            if parsed_doc.extracted_metadata:
                meta["parser_metadata"] = dict(parsed_doc.extracted_metadata)
            drafts.append(
                ChunkDraft(
                    chunk_index=len(drafts),
                    content=exact_text,
                    content_hash=_sha256_text(exact_text),
                    token_count=self._count_tokens(exact_text),
                    char_start=exact_start,
                    char_end=exact_end,
                    page_number=page,
                    section_path=sec,
                    metadata=meta,
                )
            )
        return drafts
