"""Normalized document AST, parser protocol, and format-dispatching registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from documind.core.exceptions import UnsupportedFormatError
from documind.core.utils import detect_mime_from_bytes, detect_mime_from_extension


class NodeType(str, Enum):
    """Structural block types in the normalized DocuMind document AST."""

    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    SLIDE = "slide"
    NOTE = "note"
    CODE = "code"
    QUOTE = "quote"
    PAGE_BREAK = "page_break"
    SHEET = "sheet"


@dataclass(frozen=True)
class TableData:
    """Normalized tabular representation attached to TABLE or SHEET nodes."""

    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    caption: str = ""
    sheet_name: str = ""

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        if self.headers:
            return len(self.headers)
        return max((len(r) for r in self.rows), default=0)

    def to_markdown(self, *, max_rows: int = 50) -> str:
        """Render the table as GitHub-flavored Markdown."""
        lines: list[str] = []
        if self.headers:
            lines.append("| " + " | ".join(self.headers) + " |")
            lines.append("| " + " | ".join("---" for _ in self.headers) + " |")
        for row in self.rows[:max_rows]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)


@dataclass
class DocumentNode:
    """Single structural node in a ParsedDocument AST."""

    node_type: NodeType
    text: str = ""
    level: int | None = None
    page_number: int | None = None
    section_path: tuple[str, ...] = ()
    table: TableData | None = None
    children: list[DocumentNode] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the AST node recursively into a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "node_type": self.node_type.value,
            "text": self.text,
            "level": self.level,
            "page_number": self.page_number,
            "section_path": list(self.section_path),
            "metadata": dict(self.metadata),
        }
        if self.table is not None:
            data["table"] = {
                "headers": list(self.table.headers),
                "rows": [list(r) for r in self.table.rows],
                "caption": self.table.caption,
                "sheet_name": self.table.sheet_name,
            }
        if self.children:
            data["children"] = [child.to_dict() for child in self.children]
        return data


@dataclass
class DocumentMetadata:
    """Normalized metadata extracted from document properties/headers."""

    title: str = ""
    author: str = ""
    subject: str = ""
    creator: str = ""
    language: str = ""
    created_at: str | None = None
    modified_at: str | None = None
    page_count: int | None = None
    word_count: int = 0
    keywords: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """Complete normalized output returned by any DocumentParser."""

    filename: str
    mime_type: str
    parser_name: str
    nodes: list[DocumentNode] = field(default_factory=list)
    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)
    warnings: list[str] = field(default_factory=list)

    def full_text(self, *, separator: str = "\n\n") -> str:
        """Flatten all textual and tabular nodes into plain text."""
        parts: list[str] = []
        for node in self._iter_nodes(self.nodes):
            if node.text.strip():
                parts.append(node.text.strip())
            elif node.table is not None:
                rendered = node.table.to_markdown()
                if rendered:
                    parts.append(rendered)
        return separator.join(parts)

    def _iter_nodes(self, nodes: list[DocumentNode]) -> list[DocumentNode]:
        flat: list[DocumentNode] = []
        for node in nodes:
            flat.append(node)
            if node.children:
                flat.extend(self._iter_nodes(node.children))
        return flat

    @property
    def tables(self) -> list[TableData]:
        """Return all TableData payloads present in the AST."""
        return [n.table for n in self._iter_nodes(self.nodes) if n.table is not None]

    def headings(self) -> list[DocumentNode]:
        """Return all heading and title nodes in document order."""
        return [
            n
            for n in self._iter_nodes(self.nodes)
            if n.node_type in {NodeType.TITLE, NodeType.HEADING}
        ]

    def recompute_word_count(self) -> int:
        """Compute and update metadata.word_count from flattened text."""
        count = len(self.full_text().split())
        self.metadata.word_count = count
        return count

    def to_dict(self) -> dict[str, Any]:
        """Serialize the parsed document into a JSON-compatible dictionary."""
        return {
            "filename": self.filename,
            "mime_type": self.mime_type,
            "parser_name": self.parser_name,
            "metadata": {
                "title": self.metadata.title,
                "author": self.metadata.author,
                "subject": self.metadata.subject,
                "creator": self.metadata.creator,
                "language": self.metadata.language,
                "created_at": self.metadata.created_at,
                "modified_at": self.metadata.modified_at,
                "page_count": self.metadata.page_count,
                "word_count": self.metadata.word_count,
                "keywords": list(self.metadata.keywords),
                "extra": dict(self.metadata.extra),
            },
            "nodes": [n.to_dict() for n in self.nodes],
            "warnings": list(self.warnings),
        }


@runtime_checkable
class DocumentParser(Protocol):
    """Protocol implemented by all DocuMind document parsers."""

    name: str
    supported_mime_types: frozenset[str]
    supported_extensions: frozenset[str]

    def can_parse(self, filename: str, mime_type: str | None = None) -> bool:
        ...

    def parse(self, payload: bytes, *, filename: str, mime_type: str | None = None) -> ParsedDocument:
        ...


class BaseParser(ABC):
    """Reusable base class providing extension and MIME matching helpers."""

    name: str = "base"
    supported_mime_types: frozenset[str] = frozenset()
    supported_extensions: frozenset[str] = frozenset()

    def can_parse(self, filename: str, mime_type: str | None = None) -> bool:
        ext = Path(filename).suffix.lower()
        if ext and ext in self.supported_extensions:
            return True
        if mime_type and mime_type.lower().split(";", 1)[0].strip() in self.supported_mime_types:
            return True
        return False

    @abstractmethod
    def parse(self, payload: bytes, *, filename: str, mime_type: str | None = None) -> ParsedDocument:
        """Parse raw bytes into a normalized ParsedDocument."""


class ParserRegistry:
    """Dispatches raw document payloads to the first matching registered parser."""

    def __init__(self) -> None:
        self._parsers: list[DocumentParser] = []

    def register(self, parser: DocumentParser) -> None:
        """Register a parser instance."""
        self._parsers.append(parser)

    def resolve(self, filename: str, mime_type: str | None = None, payload: bytes = b"") -> DocumentParser:
        """Find the best matching parser or raise UnsupportedFormatError."""
        resolved_mime = mime_type
        if not resolved_mime and payload:
            resolved_mime = detect_mime_from_bytes(payload[:512], filename=filename)
        if not resolved_mime:
            resolved_mime = detect_mime_from_extension(filename)

        for parser in self._parsers:
            if parser.can_parse(filename, resolved_mime):
                return parser
        raise UnsupportedFormatError(
            f"No parser registered for '{filename}' ({resolved_mime})",
            details={"filename": filename, "mime_type": resolved_mime},
        )

    def parse(self, payload: bytes, *, filename: str, mime_type: str | None = None) -> ParsedDocument:
        """Resolve a parser and parse payload into a ParsedDocument."""
        parser = self.resolve(filename, mime_type=mime_type, payload=payload)
        return parser.parse(payload, filename=filename, mime_type=mime_type)

    def supported_formats(self) -> dict[str, list[str]]:
        """Return mapping of parser names to their supported extensions."""
        return {p.name: sorted(p.supported_extensions) for p in self._parsers}
