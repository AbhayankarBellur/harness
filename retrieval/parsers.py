"""Standard-library and optional PDF/DOCX document parsers with structural metadata."""

from __future__ import annotations

import csv
import io
import json
import re
from abc import ABC, abstractmethod
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from db import DocumentSourceType

from .types import (
    DocumentParseError,
    NormalizedParsedDocument,
    ParsedSegment,
    UnsupportedMediaTypeError,
)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")
_CODE_DEF_RE = re.compile(
    r"^\s*(?:async\s+def|def|class|function|export\s+(?:function|class)|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)"
)

_EXT_TO_SOURCE_TYPE: dict[str, str] = {
    ".txt": DocumentSourceType.TEXT.value,
    ".log": DocumentSourceType.TEXT.value,
    ".md": DocumentSourceType.MARKDOWN.value,
    ".markdown": DocumentSourceType.MARKDOWN.value,
    ".json": DocumentSourceType.JSON.value,
    ".jsonl": DocumentSourceType.JSON.value,
    ".csv": DocumentSourceType.CSV.value,
    ".html": DocumentSourceType.HTML.value,
    ".htm": DocumentSourceType.HTML.value,
    ".py": DocumentSourceType.CODE.value,
    ".js": DocumentSourceType.CODE.value,
    ".ts": DocumentSourceType.CODE.value,
    ".tsx": DocumentSourceType.CODE.value,
    ".jsx": DocumentSourceType.CODE.value,
    ".sql": DocumentSourceType.CODE.value,
    ".yaml": DocumentSourceType.CODE.value,
    ".yml": DocumentSourceType.CODE.value,
    ".toml": DocumentSourceType.CODE.value,
    ".sh": DocumentSourceType.CODE.value,
    ".pdf": DocumentSourceType.PDF.value,
    ".docx": DocumentSourceType.DOCX.value,
}

_MIME_TO_SOURCE_TYPE: dict[str, str] = {
    "text/plain": DocumentSourceType.TEXT.value,
    "text/markdown": DocumentSourceType.MARKDOWN.value,
    "text/x-markdown": DocumentSourceType.MARKDOWN.value,
    "application/json": DocumentSourceType.JSON.value,
    "text/csv": DocumentSourceType.CSV.value,
    "application/csv": DocumentSourceType.CSV.value,
    "text/html": DocumentSourceType.HTML.value,
    "application/xhtml+xml": DocumentSourceType.HTML.value,
    "application/pdf": DocumentSourceType.PDF.value,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": (
        DocumentSourceType.DOCX.value
    ),
    "text/x-python": DocumentSourceType.CODE.value,
    "application/javascript": DocumentSourceType.CODE.value,
}

_DEFAULT_MIME_BY_SOURCE_TYPE: dict[str, str] = {
    DocumentSourceType.TEXT.value: "text/plain",
    DocumentSourceType.MARKDOWN.value: "text/markdown",
    DocumentSourceType.JSON.value: "application/json",
    DocumentSourceType.CSV.value: "text/csv",
    DocumentSourceType.HTML.value: "text/html",
    DocumentSourceType.CODE.value: "text/plain",
    DocumentSourceType.PDF.value: "application/pdf",
    DocumentSourceType.DOCX.value: (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
}


def _decode_text_bytes(raw_bytes: bytes) -> str:
    if b"\x00" in raw_bytes:
        raise DocumentParseError(
            "Binary null bytes encountered in text document payload.",
            code="binary_payload_for_text",
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _build_joined_segments(
    parts: list[tuple[str, int | None, str | None]],
    *,
    separator: str = "\n\n",
) -> tuple[str, tuple[ParsedSegment, ...]]:
    """Join raw text parts into one canonical document while recording exact offsets."""
    non_empty = [
        (chunk.strip("\n"), page, sec)
        for chunk, page, sec in parts
        if chunk and chunk.strip()
    ]
    if not non_empty:
        return "", ()

    out_pieces: list[str] = []
    segments: list[ParsedSegment] = []
    cursor = 0
    for idx, (text_block, page, sec) in enumerate(non_empty):
        if idx > 0:
            out_pieces.append(separator)
            cursor += len(separator)
        start = cursor
        out_pieces.append(text_block)
        cursor += len(text_block)
        segments.append(
            ParsedSegment(
                text=text_block,
                char_start=start,
                char_end=cursor,
                page_number=page,
                section_path=sec,
            )
        )
    return "".join(out_pieces), tuple(segments)


class BaseDocumentParser(ABC):
    """Abstract interface for format-specific document parsers."""

    source_type: str

    @abstractmethod
    def parse(
        self,
        raw_bytes: bytes,
        *,
        title: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        """Decode and extract structured text + provenance segments."""


class PlainTextParser(BaseDocumentParser):
    """Stdlib parser for plain text supporting explicit form-feed page breaks."""

    source_type = DocumentSourceType.TEXT.value

    def parse(
        self,
        raw_bytes: bytes,
        *,
        title: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        text = _decode_text_bytes(raw_bytes).strip()
        if not text:
            raise DocumentParseError("Text document contains no readable content.")
        raw_pages = text.split("\f")
        has_pages = len(raw_pages) > 1
        parts: list[tuple[str, int | None, str | None]] = [
            (page_txt, (idx + 1 if has_pages else None), None)
            for idx, page_txt in enumerate(raw_pages)
            if page_txt.strip()
        ]
        normalized, segments = _build_joined_segments(parts)
        return NormalizedParsedDocument(
            title=title or filename or "Untitled Text Document",
            source_type=self.source_type,
            mime_type=mime_type or _DEFAULT_MIME_BY_SOURCE_TYPE[self.source_type],
            normalized_text=normalized,
            segments=segments,
            page_count=len(raw_pages) if has_pages else None,
        )


class MarkdownParser(BaseDocumentParser):
    """Stdlib heading-hierarchy Markdown parser tracking fenced code blocks."""

    source_type = DocumentSourceType.MARKDOWN.value

    def parse(
        self,
        raw_bytes: bytes,
        *,
        title: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        text = _decode_text_bytes(raw_bytes)
        if not text.strip():
            raise DocumentParseError("Markdown document contains no readable content.")

        heading_stack: list[tuple[int, str]] = []
        in_fence = False
        buffer_lines: list[str] = []
        parts: list[tuple[str, int | None, str | None]] = []
        first_h1: str | None = None
        current_section: str | None = None

        def _flush() -> None:
            block = "\n".join(buffer_lines).strip()
            buffer_lines.clear()
            if block:
                parts.append((block, None, current_section))

        for line in text.split("\n"):
            if _FENCE_RE.match(line):
                in_fence = not in_fence
                buffer_lines.append(line)
                continue
            if not in_fence:
                m = _HEADING_RE.match(line)
                if m:
                    _flush()
                    level = len(m.group(1))
                    heading_text = m.group(2).strip()
                    if level == 1 and first_h1 is None:
                        first_h1 = heading_text
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading_text))
                    current_section = " > ".join(h for _, h in heading_stack)
                    buffer_lines.append(line)
                    continue
            buffer_lines.append(line)
        _flush()

        normalized, segments = _build_joined_segments(parts)
        if not normalized:
            raise DocumentParseError("Markdown document produced empty content.")
        return NormalizedParsedDocument(
            title=title or first_h1 or filename or "Untitled Markdown Document",
            source_type=self.source_type,
            mime_type=mime_type or _DEFAULT_MIME_BY_SOURCE_TYPE[self.source_type],
            normalized_text=normalized,
            segments=segments,
            extracted_metadata={"heading_count": len(parts)},
        )


class JsonDocumentParser(BaseDocumentParser):
    """Stdlib JSON / JSONL parser preserving structural paths cleanly."""

    source_type = DocumentSourceType.JSON.value

    def parse(
        self,
        raw_bytes: bytes,
        *,
        title: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        text = _decode_text_bytes(raw_bytes).strip()
        if not text:
            raise DocumentParseError("JSON document is empty.")

        parsed_obj: Any
        try:
            parsed_obj = json.loads(text)
        except json.JSONDecodeError as single_err:
            # Try JSONL line-by-line
            lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
            if len(lines) > 1:
                try:
                    parsed_obj = [json.loads(ln) for ln in lines]
                except json.JSONDecodeError as line_err:
                    raise DocumentParseError(
                        f"Invalid JSON/JSONL content: {line_err}"
                    ) from line_err
            else:
                raise DocumentParseError(f"Invalid JSON content: {single_err}") from single_err

        parts: list[tuple[str, int | None, str | None]] = []
        if isinstance(parsed_obj, dict):
            for key, val in parsed_obj.items():
                formatted = json.dumps(val, indent=2, ensure_ascii=False)
                parts.append((f"{key}:\n{formatted}", None, str(key)))
        elif isinstance(parsed_obj, list):
            for idx, item in enumerate(parsed_obj):
                formatted = json.dumps(item, indent=2, ensure_ascii=False)
                parts.append((f"item[{idx}]:\n{formatted}", None, f"item[{idx}]"))
        else:
            parts.append((json.dumps(parsed_obj, ensure_ascii=False), None, "root"))

        normalized, segments = _build_joined_segments(parts)
        if not normalized:
            raise DocumentParseError("JSON document contained no non-empty values.")
        return NormalizedParsedDocument(
            title=title or filename or "Untitled JSON Document",
            source_type=self.source_type,
            mime_type=mime_type or _DEFAULT_MIME_BY_SOURCE_TYPE[self.source_type],
            normalized_text=normalized,
            segments=segments,
        )


class CsvDocumentParser(BaseDocumentParser):
    """Stdlib CSV parser preserving column headers across row groups."""

    source_type = DocumentSourceType.CSV.value

    def parse(
        self,
        raw_bytes: bytes,
        *,
        title: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        text = _decode_text_bytes(raw_bytes).strip()
        if not text:
            raise DocumentParseError("CSV document is empty.")

        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
        if not rows:
            raise DocumentParseError("CSV document has no rows.")

        headers = [h.strip() or f"col_{i}" for i, h in enumerate(rows[0])]
        data_rows = rows[1:] if len(rows) > 1 else []
        parts: list[tuple[str, int | None, str | None]] = []
        if not data_rows:
            parts.append((", ".join(headers), None, "headers"))
        else:
            for r_idx, row in enumerate(data_rows, start=1):
                pairs = [
                    f"{headers[c] if c < len(headers) else f'col_{c}'}: {val.strip()}"
                    for c, val in enumerate(row)
                    if val.strip()
                ]
                if pairs:
                    parts.append((" | ".join(pairs), None, f"row {r_idx}"))

        normalized, segments = _build_joined_segments(parts)
        if not normalized:
            raise DocumentParseError("CSV document contains no readable cells.")
        return NormalizedParsedDocument(
            title=title or filename or "Untitled CSV Table",
            source_type=self.source_type,
            mime_type=mime_type or _DEFAULT_MIME_BY_SOURCE_TYPE[self.source_type],
            normalized_text=normalized,
            segments=segments,
            extracted_metadata={"columns": headers, "row_count": len(data_rows)},
        )


class _StdlibHtmlExtractor(HTMLParser):
    """HTML parser stripping scripts/styles and preserving heading section context."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._heading_level: int | None = None
        self._heading_buf: list[str] = []
        self._title_buf: list[str] = []
        self._heading_stack: list[tuple[int, str]] = []
        self._text_buf: list[str] = []
        self.parts: list[tuple[str, int | None, str | None]] = []
        self.html_title: str | None = None

    def _current_section(self) -> str | None:
        return " > ".join(h for _, h in self._heading_stack) if self._heading_stack else None

    def _flush_text(self) -> None:
        raw = " ".join("".join(self._text_buf).split()).strip()
        self._text_buf.clear()
        if raw:
            self.parts.append((raw, None, self._current_section()))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.lower()
        if lowered in {"script", "style", "noscript"}:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if lowered == "title":
            self._in_title = True
        elif lowered in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._flush_text()
            self._heading_level = int(lowered[1])
            self._heading_buf.clear()
        elif lowered in {"p", "div", "li", "tr", "br", "section", "article"}:
            self._flush_text()

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if lowered == "title":
            self._in_title = False
            candidate = " ".join("".join(self._title_buf).split()).strip()
            if candidate:
                self.html_title = candidate
        elif lowered in {"h1", "h2", "h3", "h4", "h5", "h6"} and self._heading_level is not None:
            heading = " ".join("".join(self._heading_buf).split()).strip()
            level = self._heading_level
            self._heading_level = None
            self._heading_buf.clear()
            if heading:
                while self._heading_stack and self._heading_stack[-1][0] >= level:
                    self._heading_stack.pop()
                self._heading_stack.append((level, heading))
                self.parts.append((heading, None, self._current_section()))
        elif lowered in {"p", "div", "li", "tr", "section", "article"}:
            self._flush_text()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_buf.append(data)
            return
        if self._heading_level is not None:
            self._heading_buf.append(data)
            return
        self._text_buf.append(data)

    def finish(self) -> None:
        self._flush_text()


class HtmlDocumentParser(BaseDocumentParser):
    """Stdlib HTML parser using ``html.parser.HTMLParser``."""

    source_type = DocumentSourceType.HTML.value

    def parse(
        self,
        raw_bytes: bytes,
        *,
        title: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        text = _decode_text_bytes(raw_bytes)
        if not text.strip():
            raise DocumentParseError("HTML document is empty.")
        extractor = _StdlibHtmlExtractor()
        extractor.feed(text)
        extractor.close()
        extractor.finish()

        normalized, segments = _build_joined_segments(extractor.parts)
        if not normalized:
            raise DocumentParseError("HTML document contained no visible text.")
        return NormalizedParsedDocument(
            title=title or extractor.html_title or filename or "Untitled HTML Document",
            source_type=self.source_type,
            mime_type=mime_type or _DEFAULT_MIME_BY_SOURCE_TYPE[self.source_type],
            normalized_text=normalized,
            segments=segments,
        )


class CodeDocumentParser(BaseDocumentParser):
    """Stdlib source-code parser tracking top-level symbol boundaries."""

    source_type = DocumentSourceType.CODE.value

    def parse(
        self,
        raw_bytes: bytes,
        *,
        title: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        text = _decode_text_bytes(raw_bytes)
        if not text.strip():
            raise DocumentParseError("Code document contains no content.")

        current_symbol: str | None = "module"
        buf: list[str] = []
        parts: list[tuple[str, int | None, str | None]] = []

        def _flush() -> None:
            block = "\n".join(buf).strip("\n")
            buf.clear()
            if block.strip():
                parts.append((block, None, current_symbol))

        for line in text.split("\n"):
            if not line.startswith((" ", "\t")):
                m = _CODE_DEF_RE.match(line)
                if m:
                    _flush()
                    current_symbol = m.group(1)
            buf.append(line)
        _flush()

        normalized, segments = _build_joined_segments(parts)
        return NormalizedParsedDocument(
            title=title or filename or "Untitled Code File",
            source_type=self.source_type,
            mime_type=mime_type or _DEFAULT_MIME_BY_SOURCE_TYPE[self.source_type],
            normalized_text=normalized,
            segments=segments,
        )


class PdfDocumentParser(BaseDocumentParser):
    """Optional ``pypdf`` PDF parser preserving exact 1-indexed page numbers."""

    source_type = DocumentSourceType.PDF.value

    def parse(
        self,
        raw_bytes: bytes,
        *,
        title: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise UnsupportedMediaTypeError(
                "application/pdf",
                "Install optional 'pdf' extra (`uv sync --extra pdf`) to enable PDF ingestion.",
            ) from exc

        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            page_count = len(reader.pages)
            parts: list[tuple[str, int | None, str | None]] = []
            for idx, page in enumerate(reader.pages, start=1):
                extracted = (page.extract_text() or "").replace("\r\n", "\n").strip()
                if extracted:
                    parts.append((extracted, idx, f"page {idx}"))
        except UnsupportedMediaTypeError:
            raise
        except Exception as exc:
            raise DocumentParseError(f"Failed to parse PDF document: {exc}") from exc

        normalized, segments = _build_joined_segments(parts)
        if not normalized:
            raise DocumentParseError("PDF document yielded no extractable text.")

        meta_title = None
        if getattr(reader, "metadata", None) and getattr(reader.metadata, "title", None):
            meta_title = str(reader.metadata.title).strip() or None

        return NormalizedParsedDocument(
            title=title or meta_title or filename or "Untitled PDF Document",
            source_type=self.source_type,
            mime_type=mime_type or _DEFAULT_MIME_BY_SOURCE_TYPE[self.source_type],
            normalized_text=normalized,
            segments=segments,
            page_count=page_count,
            extracted_metadata={"pdf_pages": page_count},
        )


class DocxDocumentParser(BaseDocumentParser):
    """Optional DOCX parser hook (raises clear 415/422 if python-docx is absent)."""

    source_type = DocumentSourceType.DOCX.value

    def parse(
        self,
        raw_bytes: bytes,
        *,
        title: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        try:
            import docx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise UnsupportedMediaTypeError(
                "docx",
                "Optional dependency 'python-docx' is not installed.",
            ) from exc

        try:
            doc = docx.Document(io.BytesIO(raw_bytes))
            parts: list[tuple[str, int | None, str | None]] = []
            current_section: str | None = None
            for para in doc.paragraphs:
                txt = (para.text or "").strip()
                if not txt:
                    continue
                style_name = getattr(getattr(para, "style", None), "name", "") or ""
                if style_name.lower().startswith("heading"):
                    current_section = txt
                parts.append((txt, None, current_section))
        except Exception as exc:
            raise DocumentParseError(f"Failed to parse DOCX document: {exc}") from exc

        normalized, segments = _build_joined_segments(parts)
        if not normalized:
            raise DocumentParseError("DOCX document contains no readable paragraphs.")
        return NormalizedParsedDocument(
            title=title or filename or "Untitled DOCX Document",
            source_type=self.source_type,
            mime_type=mime_type or _DEFAULT_MIME_BY_SOURCE_TYPE[self.source_type],
            normalized_text=normalized,
            segments=segments,
        )


class ParserRegistry:
    """Dispatches raw document bytes or strings to format-specific parsers."""

    def __init__(self) -> None:
        self._parsers: dict[str, BaseDocumentParser] = {}
        self.register(PlainTextParser())
        self.register(MarkdownParser())
        self.register(JsonDocumentParser())
        self.register(CsvDocumentParser())
        self.register(HtmlDocumentParser())
        self.register(CodeDocumentParser())
        self.register(PdfDocumentParser())
        self.register(DocxDocumentParser())

    def register(self, parser: BaseDocumentParser) -> None:
        self._parsers[parser.source_type] = parser

    def resolve_source_type(
        self,
        *,
        source_type: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> str:
        if source_type:
            cleaned = source_type.strip().lower()
            if cleaned not in self._parsers:
                raise UnsupportedMediaTypeError(cleaned)
            return cleaned
        if filename:
            ext = Path(filename.strip()).suffix.lower()
            if ext in _EXT_TO_SOURCE_TYPE:
                return _EXT_TO_SOURCE_TYPE[ext]
            if ext:
                raise UnsupportedMediaTypeError(ext)
        if mime_type:
            base_mime = mime_type.split(";")[0].strip().lower()
            if base_mime in _MIME_TO_SOURCE_TYPE:
                return _MIME_TO_SOURCE_TYPE[base_mime]
            raise UnsupportedMediaTypeError(base_mime)
        return DocumentSourceType.TEXT.value

    def parse(
        self,
        content: str | bytes,
        *,
        title: str | None = None,
        source_type: str | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> NormalizedParsedDocument:
        resolved_type = self.resolve_source_type(
            source_type=source_type,
            filename=filename,
            mime_type=mime_type,
        )
        raw_bytes = (
            content.encode("utf-8") if isinstance(content, str) else bytes(content)
        )
        if not raw_bytes.strip():
            raise DocumentParseError("Document content must not be empty.")
        parser = self._parsers[resolved_type]
        return parser.parse(
            raw_bytes,
            title=title,
            filename=filename,
            mime_type=mime_type,
        )
