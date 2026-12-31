"""Pure-stdlib OOXML DOCX parser using zipfile and xml.etree.ElementTree."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile

from documind.core.exceptions import CorruptDocumentError
from documind.core.utils import normalize_whitespace
from documind.parsing.base import (
    BaseParser,
    DocumentMetadata,
    DocumentNode,
    NodeType,
    ParsedDocument,
    TableData,
)

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_CP_NS = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
_DCTERMS_NS = "http://purl.org/dc/terms/"

_HEADING_RE = re.compile(r"^heading\s*([1-9])$", re.IGNORECASE)


def _qname(ns: str, tag: str) -> str:
    return f"{{{ns}}}{tag}"


def _extract_paragraph_text(elem: ET.Element) -> str:
    parts: list[str] = []
    for node in elem.iter():
        if node.tag == _qname(_W_NS, "t") and node.text:
            parts.append(node.text)
        elif node.tag == _qname(_W_NS, "tab"):
            parts.append("\t")
        elif node.tag in {_qname(_W_NS, "br"), _qname(_W_NS, "cr")}:
            parts.append("\n")
    return "".join(parts)


def _detect_paragraph_style(p_elem: ET.Element) -> tuple[NodeType, int | None]:
    p_pr = p_elem.find(_qname(_W_NS, "pPr"))
    if p_pr is None:
        return NodeType.PARAGRAPH, None

    p_style = p_pr.find(_qname(_W_NS, "pStyle"))
    if p_style is not None:
        val = (p_style.attrib.get(_qname(_W_NS, "val")) or "").strip()
        lower = val.lower()
        if lower == "title":
            return NodeType.TITLE, 1
        match = _HEADING_RE.match(val)
        if match:
            return NodeType.HEADING, int(match.group(1))
        if "list" in lower:
            return NodeType.LIST_ITEM, None
        if "quote" in lower:
            return NodeType.QUOTE, None

    if p_pr.find(_qname(_W_NS, "numPr")) is not None:
        return NodeType.LIST_ITEM, None
    return NodeType.PARAGRAPH, None


def _parse_table(tbl_elem: ET.Element) -> TableData | None:
    rows: list[tuple[str, ...]] = []
    for tr in tbl_elem.findall(_qname(_W_NS, "tr")):
        cells: list[str] = []
        for tc in tr.findall(_qname(_W_NS, "tc")):
            para_texts = [
                normalize_whitespace(_extract_paragraph_text(p), preserve_newlines=False)
                for p in tc.findall(_qname(_W_NS, "p"))
            ]
            cells.append(" ".join(t for t in para_texts if t))
        if any(cells):
            rows.append(tuple(cells))
    if not rows:
        return None
    headers = rows[0]
    data_rows = tuple(rows[1:])
    return TableData(headers=headers, rows=data_rows)


def _parse_core_properties(zf: zipfile.ZipFile) -> DocumentMetadata:
    if "docProps/core.xml" not in zf.namelist():
        return DocumentMetadata()
    try:
        root = ET.fromstring(zf.read("docProps/core.xml"))
    except ET.ParseError:
        return DocumentMetadata()

    def text_of(ns: str, tag: str) -> str:
        el = root.find(_qname(ns, tag))
        return (el.text or "").strip() if el is not None else ""

    raw_keywords = text_of(_CP_NS, "keywords")
    keywords = tuple(k.strip() for k in raw_keywords.split(",") if k.strip())
    return DocumentMetadata(
        title=text_of(_DC_NS, "title"),
        author=text_of(_DC_NS, "creator"),
        subject=text_of(_DC_NS, "subject"),
        language=text_of(_DC_NS, "language"),
        created_at=text_of(_DCTERMS_NS, "created") or None,
        modified_at=text_of(_DCTERMS_NS, "modified") or None,
        keywords=keywords,
    )


class DOCXParser(BaseParser):
    """Extracts structured AST nodes and core properties from OOXML .docx files."""

    name = "docx"
    supported_mime_types = frozenset(
        {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
    )
    supported_extensions = frozenset({".docx"})

    def __init__(self, *, extract_tables: bool = True, extract_headers_footers: bool = False) -> None:
        self.extract_tables = extract_tables
        self.extract_headers_footers = extract_headers_footers

    def _parse_xml_part(self, zf: zipfile.ZipFile, member: str) -> ET.Element:
        try:
            return ET.fromstring(zf.read(member))
        except (KeyError, ET.ParseError) as exc:
            raise CorruptDocumentError(f"Invalid OOXML part '{member}': {exc}", cause=exc) from exc

    def _extract_part_text_nodes(
        self,
        zf: zipfile.ZipFile,
        member: str,
        node_type: NodeType,
        label: str,
    ) -> list[DocumentNode]:
        root = self._parse_xml_part(zf, member)
        nodes: list[DocumentNode] = []
        for p in root.iter(_qname(_W_NS, "p")):
            text = normalize_whitespace(_extract_paragraph_text(p), preserve_newlines=True)
            if text:
                nodes.append(
                    DocumentNode(node_type=node_type, text=text, metadata={"part": label})
                )
        return nodes

    def parse(self, payload: bytes, *, filename: str, mime_type: str | None = None) -> ParsedDocument:
        """Parse DOCX bytes into a normalized ParsedDocument."""
        try:
            zf = zipfile.ZipFile(io.BytesIO(payload), mode="r")
        except zipfile.BadZipFile as exc:
            raise CorruptDocumentError(f"Corrupt DOCX archive '{filename}': {exc}", cause=exc) from exc

        with zf:
            names = set(zf.namelist())
            if "word/document.xml" not in names:
                raise CorruptDocumentError(f"Missing word/document.xml in '{filename}'")

            metadata = _parse_core_properties(zf)
            doc_root = self._parse_xml_part(zf, "word/document.xml")
            body = doc_root.find(_qname(_W_NS, "body"))
            if body is None:
                raise CorruptDocumentError(f"Missing w:body element in '{filename}'")

            nodes: list[DocumentNode] = []
            section_stack: list[tuple[int, str]] = []

            for child in body:
                if child.tag == _qname(_W_NS, "p"):
                    raw_text = _extract_paragraph_text(child)
                    text = normalize_whitespace(raw_text, preserve_newlines=True)
                    if not text:
                        continue
                    node_type, level = _detect_paragraph_style(child)
                    if node_type in {NodeType.TITLE, NodeType.HEADING}:
                        heading_level = level or 1
                        while section_stack and section_stack[-1][0] >= heading_level:
                            section_stack.pop()
                        section_stack.append((heading_level, text))
                        if node_type == NodeType.TITLE and not metadata.title:
                            metadata.title = text
                    nodes.append(
                        DocumentNode(
                            node_type=node_type,
                            text=text,
                            level=level,
                            section_path=tuple(title for _, title in section_stack),
                        )
                    )
                elif child.tag == _qname(_W_NS, "tbl") and self.extract_tables:
                    table = _parse_table(child)
                    if table is not None:
                        nodes.append(
                            DocumentNode(
                                node_type=NodeType.TABLE,
                                table=table,
                                section_path=tuple(title for _, title in section_stack),
                            )
                        )

            if self.extract_headers_footers:
                for member in sorted(names):
                    if member.startswith("word/header") and member.endswith(".xml"):
                        nodes.extend(
                            self._extract_part_text_nodes(zf, member, NodeType.NOTE, "header")
                        )
                    elif member.startswith("word/footer") and member.endswith(".xml"):
                        nodes.extend(
                            self._extract_part_text_nodes(zf, member, NodeType.NOTE, "footer")
                        )

            if "word/footnotes.xml" in names:
                metadata.extra["has_footnotes"] = True
            if "word/comments.xml" in names:
                metadata.extra["has_comments"] = True

        doc = ParsedDocument(
            filename=filename,
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            parser_name=self.name,
            nodes=nodes,
            metadata=metadata,
        )
        doc.recompute_word_count()
        return doc
