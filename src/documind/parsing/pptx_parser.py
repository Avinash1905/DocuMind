"""Pure-stdlib OOXML PPTX slide, table, and speaker-notes parser."""

from __future__ import annotations

import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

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

_P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_DC_NS = "http://purl.org/dc/elements/1.1/"
_CP_NS = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
_DCTERMS_NS = "http://purl.org/dc/terms/"
_SLIDE_NUM_RE = re.compile(r"slide(\d+)\.xml$", re.IGNORECASE)


@dataclass(frozen=True)
class SlideContent:
    """Structured content extracted from a single PowerPoint slide."""

    slide_number: int
    title: str
    body_paragraphs: tuple[str, ...] = ()
    tables: tuple[TableData, ...] = ()
    speaker_notes: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


def _extract_txbody_paragraphs(elem: ET.Element) -> list[str]:
    paragraphs: list[str] = []
    for p in elem.findall(f"{{{_A_NS}}}p"):
        parts: list[str] = []
        for child in p.iter():
            if child.tag == f"{{{_A_NS}}}t" and child.text:
                parts.append(child.text)
            elif child.tag == f"{{{_A_NS}}}br":
                parts.append("\n")
        cleaned = normalize_whitespace("".join(parts), preserve_newlines=True)
        if cleaned:
            paragraphs.append(cleaned)
    return paragraphs


def _parse_graphic_table(tbl_elem: ET.Element) -> TableData | None:
    rows: list[tuple[str, ...]] = []
    for tr in tbl_elem.findall(f"{{{_A_NS}}}tr"):
        cells: list[str] = []
        for tc in tr.findall(f"{{{_A_NS}}}tc"):
            tx_body = tc.find(f"{{{_A_NS}}}txBody")
            text = " ".join(_extract_txbody_paragraphs(tx_body)) if tx_body is not None else ""
            cells.append(text)
        if any(cells):
            rows.append(tuple(cells))
    if not rows:
        return None
    return TableData(headers=rows[0], rows=tuple(rows[1:]))


def _read_rels(zf: zipfile.ZipFile, rels_path: str) -> dict[str, tuple[str, str]]:
    """Return mapping of relationship Id -> (Type, normalized Target path)."""
    if rels_path not in zf.namelist():
        return {}
    root = ET.fromstring(zf.read(rels_path))
    base_dir = posixpath.dirname(posixpath.dirname(rels_path))
    rels: dict[str, tuple[str, str]] = {}
    for rel in root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
        rid = rel.attrib.get("Id", "")
        rtype = rel.attrib.get("Type", "")
        target = rel.attrib.get("Target", "")
        if target.startswith("/"):
            resolved = target.lstrip("/")
        else:
            resolved = posixpath.normpath(posixpath.join(base_dir, target))
        rels[rid] = (rtype, resolved)
    return rels


def _parse_core_metadata(zf: zipfile.ZipFile, fallback_title: str) -> DocumentMetadata:
    if "docProps/core.xml" not in zf.namelist():
        return DocumentMetadata(title=fallback_title)
    try:
        root = ET.fromstring(zf.read("docProps/core.xml"))
    except ET.ParseError:
        return DocumentMetadata(title=fallback_title)

    def text_of(ns: str, tag: str) -> str:
        el = root.find(f"{{{ns}}}{tag}")
        return (el.text or "").strip() if el is not None else ""

    raw_keywords = text_of(_CP_NS, "keywords")
    return DocumentMetadata(
        title=text_of(_DC_NS, "title") or fallback_title,
        author=text_of(_DC_NS, "creator"),
        subject=text_of(_DC_NS, "subject"),
        created_at=text_of(_DCTERMS_NS, "created") or None,
        modified_at=text_of(_DCTERMS_NS, "modified") or None,
        keywords=tuple(k.strip() for k in raw_keywords.split(",") if k.strip()),
    )


def _ordered_slide_paths(zf: zipfile.ZipFile) -> list[str]:
    names = set(zf.namelist())
    if "ppt/presentation.xml" in names:
        pres_root = ET.fromstring(zf.read("ppt/presentation.xml"))
        pres_rels = _read_rels(zf, "ppt/_rels/presentation.xml.rels")
        ordered: list[str] = []
        for sld_id in pres_root.iter(f"{{{_P_NS}}}sldId"):
            rid = sld_id.attrib.get(f"{{{_R_NS}}}id", "")
            rel = pres_rels.get(rid)
            if rel and rel[1] in names:
                ordered.append(rel[1])
        if ordered:
            return ordered

    def sort_key(path: str) -> int:
        match = _SLIDE_NUM_RE.search(path)
        return int(match.group(1)) if match else 0

    return sorted(
        (n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")),
        key=sort_key,
    )


def _extract_notes(zf: zipfile.ZipFile, slide_path: str) -> str:
    slide_file = posixpath.basename(slide_path)
    rels_path = f"ppt/slides/_rels/{slide_file}.rels"
    rels = _read_rels(zf, rels_path)
    for rtype, target in rels.values():
        if "notesSlide" in rtype and target in zf.namelist():
            root = ET.fromstring(zf.read(target))
            chunks: list[str] = []
            for tx_body in root.iter(f"{{{_P_NS}}}txBody"):
                chunks.extend(_extract_txbody_paragraphs(tx_body))
            return "\n".join(chunks).strip()
    return ""


class PPTXParser(BaseParser):
    """Parses OOXML .pptx presentations into slide AST nodes with speaker notes."""

    name = "pptx"
    supported_mime_types = frozenset(
        {"application/vnd.openxmlformats-officedocument.presentationml.presentation"}
    )
    supported_extensions = frozenset({".pptx"})

    def __init__(self, *, extract_notes: bool = True, extract_tables: bool = True) -> None:
        self.extract_notes = extract_notes
        self.extract_tables = extract_tables

    def _parse_slide(self, zf: zipfile.ZipFile, slide_path: str, slide_number: int) -> SlideContent:
        root = ET.fromstring(zf.read(slide_path))
        title = ""
        body_paragraphs: list[str] = []
        tables: list[TableData] = []

        for sp in root.iter(f"{{{_P_NS}}}sp"):
            ph = sp.find(f".//{{{_P_NS}}}ph")
            ph_type = ph.attrib.get("type", "").lower() if ph is not None else ""
            tx_body = sp.find(f"{{{_P_NS}}}txBody")
            if tx_body is None:
                continue
            paragraphs = _extract_txbody_paragraphs(tx_body)
            if not paragraphs:
                continue
            if ph_type in {"title", "ctrtitle"} and not title:
                title = " ".join(paragraphs)
            else:
                body_paragraphs.extend(paragraphs)

        if self.extract_tables:
            for tbl in root.iter(f"{{{_A_NS}}}tbl"):
                parsed_tbl = _parse_graphic_table(tbl)
                if parsed_tbl is not None:
                    tables.append(parsed_tbl)

        notes = _extract_notes(zf, slide_path) if self.extract_notes else ""
        return SlideContent(
            slide_number=slide_number,
            title=title,
            body_paragraphs=tuple(body_paragraphs),
            tables=tuple(tables),
            speaker_notes=notes,
        )

    def parse(self, payload: bytes, *, filename: str, mime_type: str | None = None) -> ParsedDocument:
        """Parse PPTX bytes into a normalized ParsedDocument."""
        try:
            zf = zipfile.ZipFile(io.BytesIO(payload), mode="r")
        except zipfile.BadZipFile as exc:
            raise CorruptDocumentError(f"Corrupt PPTX archive '{filename}': {exc}", cause=exc) from exc

        nodes: list[DocumentNode] = []
        with zf:
            slide_paths = _ordered_slide_paths(zf)
            if not slide_paths:
                raise CorruptDocumentError(f"No slides found in PPTX '{filename}'")
            metadata = _parse_core_metadata(zf, fallback_title=Path(filename).stem)
            metadata.page_count = len(slide_paths)

            for idx, slide_path in enumerate(slide_paths, start=1):
                slide = self._parse_slide(zf, slide_path, idx)
                children: list[DocumentNode] = []
                section = (slide.title,) if slide.title else (f"Slide {idx}",)
                if slide.title:
                    children.append(
                        DocumentNode(
                            node_type=NodeType.HEADING,
                            text=slide.title,
                            level=1,
                            page_number=idx,
                            section_path=section,
                        )
                    )
                for para in slide.body_paragraphs:
                    children.append(
                        DocumentNode(
                            node_type=NodeType.PARAGRAPH,
                            text=para,
                            page_number=idx,
                            section_path=section,
                        )
                    )
                for tbl in slide.tables:
                    children.append(
                        DocumentNode(
                            node_type=NodeType.TABLE,
                            table=tbl,
                            page_number=idx,
                            section_path=section,
                        )
                    )
                if slide.speaker_notes:
                    children.append(
                        DocumentNode(
                            node_type=NodeType.NOTE,
                            text=slide.speaker_notes,
                            page_number=idx,
                            section_path=section,
                            metadata={"kind": "speaker_notes"},
                        )
                    )
                nodes.append(
                    DocumentNode(
                        node_type=NodeType.SLIDE,
                        text="",
                        page_number=idx,
                        section_path=section,
                        children=children,
                        metadata={"slide_number": idx, "title": slide.title},
                    )
                )

        doc = ParsedDocument(
            filename=filename,
            mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            parser_name=self.name,
            nodes=nodes,
            metadata=metadata,
        )
        doc.recompute_word_count()
        return doc
