"""PDF text and metadata parser with guarded pypdf and pure-stdlib fallback."""

from __future__ import annotations

import io
import re
import zlib
from dataclasses import dataclass

from documind.core.exceptions import CorruptDocumentError
from documind.core.utils import normalize_whitespace
from documind.parsing.base import (
    BaseParser,
    DocumentMetadata,
    DocumentNode,
    NodeType,
    ParsedDocument,
)

try:
    import pypdf  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    pypdf = None

_INFO_FIELD_RE = {
    "title": re.compile(rb"/Title\s*\(([^)]{1,512})\)"),
    "author": re.compile(rb"/Author\s*\(([^)]{1,256})\)"),
    "subject": re.compile(rb"/Subject\s*\(([^)]{1,512})\)"),
    "creator": re.compile(rb"/Creator\s*\(([^)]{1,256})\)"),
    "created_at": re.compile(rb"/CreationDate\s*\(([^)]{1,64})\)"),
    "modified_at": re.compile(rb"/ModDate\s*\(([^)]{1,64})\)"),
}
_PAGE_OBJ_RE = re.compile(rb"/Type\s*/Page(?![a-zA-Z])")
_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_TEXT_BLOCK_RE = re.compile(rb"BT(.*?)ET", re.DOTALL)
_TJ_STRING_RE = re.compile(rb"\((?:\\.|[^\\)])*\)")
_TJ_ARRAY_RE = re.compile(rb"\[(.*?)\]\s*TJ", re.DOTALL)
_LITERAL_SHOW_RE = re.compile(rb"\(((?:\\.|[^\\)])*)\)\s*Tj")


@dataclass(frozen=True)
class PDFParserConfig:
    """Configuration options controlling PDF extraction."""

    max_pages: int = 1000
    prefer_pypdf: bool = True
    preserve_whitespace: bool = False


def _unescape_pdf_string(raw: bytes) -> str:
    """Decode common PDF literal string escapes into Unicode text."""
    out = bytearray()
    i = 0
    length = len(raw)
    escapes = {
        ord("n"): 10,
        ord("r"): 13,
        ord("t"): 9,
        ord("b"): 8,
        ord("f"): 12,
        ord("("): ord("("),
        ord(")"): ord(")"),
        ord("\\"): ord("\\"),
    }
    while i < length:
        byte = raw[i]
        if byte == ord("\\") and i + 1 < length:
            nxt = raw[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:
                oct_digits = raw[i + 1 : i + 4]
                digits = bytes(d for d in oct_digits if 48 <= d <= 55)
                if digits:
                    out.append(int(digits, 8) & 0xFF)
                    i += 1 + len(digits)
                    continue
            i += 2
            continue
        out.append(byte)
        i += 1
    if out.startswith(b"\xfe\xff"):
        return out[2:].decode("utf-16-be", errors="replace")
    return out.decode("latin-1", errors="replace")


def _extract_metadata_stdlib(payload: bytes) -> DocumentMetadata:
    values: dict[str, str] = {}
    for field_name, pattern in _INFO_FIELD_RE.items():
        match = pattern.search(payload)
        if match:
            values[field_name] = _unescape_pdf_string(match.group(1)).strip()
    page_count = len(_PAGE_OBJ_RE.findall(payload)) or 1
    return DocumentMetadata(
        title=values.get("title", ""),
        author=values.get("author", ""),
        subject=values.get("subject", ""),
        creator=values.get("creator", ""),
        created_at=values.get("created_at"),
        modified_at=values.get("modified_at"),
        page_count=page_count,
    )


def _extract_text_from_stream(stream_data: bytes) -> str:
    fragments: list[str] = []
    for block_match in _TEXT_BLOCK_RE.finditer(stream_data):
        block = block_match.group(1)
        block_lines: list[str] = []
        for match in _LITERAL_SHOW_RE.finditer(block):
            block_lines.append(_unescape_pdf_string(match.group(1)))
        for arr_match in _TJ_ARRAY_RE.finditer(block):
            parts = [
                _unescape_pdf_string(s.group(0)[1:-1])
                for s in _TJ_STRING_RE.finditer(arr_match.group(1))
            ]
            if parts:
                block_lines.append("".join(parts))
        if block_lines:
            fragments.append(" ".join(block_lines))
    return "\n".join(fragments)


def _extract_pages_stdlib(payload: bytes, max_pages: int) -> list[str]:
    texts: list[str] = []
    for match in _STREAM_RE.finditer(payload):
        raw_stream = match.group(1)
        decoded = raw_stream
        try:
            decoded = zlib.decompress(raw_stream)
        except zlib.error:
            pass
        if b"BT" not in decoded or b"ET" not in decoded:
            continue
        text = _extract_text_from_stream(decoded)
        if text.strip():
            texts.append(text.strip())
            if len(texts) >= max_pages:
                break
    return texts


class PDFParser(BaseParser):
    """Parses PDF files using pypdf when installed, else a pure-stdlib fallback."""

    name = "pdf"
    supported_mime_types = frozenset({"application/pdf"})
    supported_extensions = frozenset({".pdf"})

    def __init__(self, config: PDFParserConfig | None = None) -> None:
        self.config = config or PDFParserConfig()

    def _validate_header(self, payload: bytes, filename: str) -> None:
        if not payload or b"%PDF-" not in payload[:1024]:
            raise CorruptDocumentError(
                f"Invalid PDF header in '{filename}'",
                details={"filename": filename},
            )

    def _parse_with_pypdf(self, payload: bytes, filename: str) -> ParsedDocument:
        reader = pypdf.PdfReader(io.BytesIO(payload))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception as exc:
                raise CorruptDocumentError(f"Encrypted PDF cannot be opened: {filename}", cause=exc) from exc

        meta_raw = reader.metadata or {}
        num_pages = len(reader.pages)
        metadata = DocumentMetadata(
            title=str(meta_raw.get("/Title") or "").strip(),
            author=str(meta_raw.get("/Author") or "").strip(),
            subject=str(meta_raw.get("/Subject") or "").strip(),
            creator=str(meta_raw.get("/Creator") or "").strip(),
            created_at=str(meta_raw.get("/CreationDate")) if meta_raw.get("/CreationDate") else None,
            modified_at=str(meta_raw.get("/ModDate")) if meta_raw.get("/ModDate") else None,
            page_count=num_pages,
        )

        nodes: list[DocumentNode] = []
        warnings: list[str] = []
        limit = min(num_pages, self.config.max_pages)
        if num_pages > self.config.max_pages:
            warnings.append(f"PDF truncated to max_pages={self.config.max_pages} (total={num_pages})")

        for page_idx in range(limit):
            extracted = reader.pages[page_idx].extract_text() or ""
            cleaned = (
                extracted
                if self.config.preserve_whitespace
                else normalize_whitespace(extracted, preserve_newlines=True)
            )
            if cleaned:
                for para in [p.strip() for p in cleaned.split("\n\n") if p.strip()]:
                    nodes.append(
                        DocumentNode(
                            node_type=NodeType.PARAGRAPH,
                            text=para,
                            page_number=page_idx + 1,
                        )
                    )
        doc = ParsedDocument(
            filename=filename,
            mime_type="application/pdf",
            parser_name=f"{self.name}:pypdf",
            nodes=nodes,
            metadata=metadata,
            warnings=warnings,
        )
        doc.recompute_word_count()
        return doc

    def _parse_stdlib(self, payload: bytes, filename: str) -> ParsedDocument:
        metadata = _extract_metadata_stdlib(payload)
        raw_blocks = _extract_pages_stdlib(payload, self.config.max_pages)
        nodes: list[DocumentNode] = []
        for idx, block in enumerate(raw_blocks, start=1):
            cleaned = (
                block
                if self.config.preserve_whitespace
                else normalize_whitespace(block, preserve_newlines=True)
            )
            if cleaned:
                nodes.append(
                    DocumentNode(
                        node_type=NodeType.PARAGRAPH,
                        text=cleaned,
                        page_number=idx,
                    )
                )
        warnings = ["pypdf not installed; used built-in stdlib PDF fallback extractor"]
        doc = ParsedDocument(
            filename=filename,
            mime_type="application/pdf",
            parser_name=f"{self.name}:stdlib",
            nodes=nodes,
            metadata=metadata,
            warnings=warnings,
        )
        doc.recompute_word_count()
        return doc

    def parse(self, payload: bytes, *, filename: str, mime_type: str | None = None) -> ParsedDocument:
        """Parse PDF bytes into a normalized ParsedDocument."""
        self._validate_header(payload, filename)
        if self.config.prefer_pypdf and pypdf is not None:
            return self._parse_with_pypdf(payload, filename)
        return self._parse_stdlib(payload, filename)
