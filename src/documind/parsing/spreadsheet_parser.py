"""Pure-stdlib CSV/TSV and OOXML XLSX parser with column schema inference."""

from __future__ import annotations

import csv
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from documind.core.exceptions import CorruptDocumentError
from documind.parsing.base import (
    BaseParser,
    DocumentMetadata,
    DocumentNode,
    NodeType,
    ParsedDocument,
    TableData,
)

_SS_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")
_BOOL_LITERALS = {"true", "false", "yes", "no"}


class ColumnType(str, Enum):
    """Inferred logical data type for a spreadsheet column."""

    EMPTY = "empty"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATE = "date"
    STRING = "string"


@dataclass(frozen=True)
class ColumnSchema:
    """Inferred schema summary for a single column."""

    name: str
    inferred_type: ColumnType
    nullable: bool
    non_null_count: int
    distinct_count: int
    sample_values: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.inferred_type.value,
            "nullable": self.nullable,
            "non_null_count": self.non_null_count,
            "distinct_count": self.distinct_count,
            "sample_values": list(self.sample_values),
        }


@dataclass(frozen=True)
class SheetSchema:
    """Inferred schema summary for a full sheet or CSV table."""

    sheet_name: str
    row_count: int
    columns: tuple[ColumnSchema, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sheet_name": self.sheet_name,
            "row_count": self.row_count,
            "columns": [c.to_dict() for c in self.columns],
        }


@dataclass(frozen=True)
class SpreadsheetParserConfig:
    """Configuration limits for spreadsheet ingestion."""

    max_rows_per_sheet: int = 50_000
    max_columns: int = 500
    has_header: bool = True
    encoding: str = "utf-8-sig"
    infer_schema: bool = True


def _col_letters_to_index(letters: str) -> int:
    index = 0
    for ch in letters.upper():
        index = index * 26 + (ord(ch) - ord("A") + 1)
    return index - 1


def _is_date_string(value: str) -> bool:
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            datetime.strptime(value, fmt)
            return True
        except ValueError:
            continue
    return False


def infer_column_type(values: list[str]) -> ColumnType:
    """Infer the tightest ColumnType matching all non-empty string values."""
    non_empty = [v.strip() for v in values if v.strip() != ""]
    if not non_empty:
        return ColumnType.EMPTY
    if all(v.lower() in _BOOL_LITERALS for v in non_empty):
        return ColumnType.BOOLEAN
    try:
        for v in non_empty:
            int(v.replace(",", ""))
        return ColumnType.INTEGER
    except ValueError:
        pass
    try:
        for v in non_empty:
            float(v.replace(",", ""))
        return ColumnType.FLOAT
    except ValueError:
        pass
    if all(_is_date_string(v) for v in non_empty):
        return ColumnType.DATE
    return ColumnType.STRING


def infer_sheet_schema(table: TableData) -> SheetSchema:
    """Infer ColumnSchema descriptors for every column of a TableData payload."""
    col_count = table.column_count
    columns: list[ColumnSchema] = []
    for idx in range(col_count):
        header = table.headers[idx] if idx < len(table.headers) else f"column_{idx + 1}"
        col_values = [row[idx] if idx < len(row) else "" for row in table.rows]
        non_null = [v for v in col_values if v.strip() != ""]
        nullable = len(non_null) < len(col_values)
        distinct = len(set(non_null))
        samples = tuple(dict.fromkeys(non_null))[:3]
        columns.append(
            ColumnSchema(
                name=header,
                inferred_type=infer_column_type(col_values),
                nullable=nullable,
                non_null_count=len(non_null),
                distinct_count=distinct,
                sample_values=samples,
            )
        )
    return SheetSchema(
        sheet_name=table.sheet_name or "sheet",
        row_count=table.row_count,
        columns=tuple(columns),
    )


def _read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    shared: list[str] = []
    for si in root.findall(f"{{{_SS_NS}}}si"):
        parts = [t.text or "" for t in si.iter(f"{{{_SS_NS}}}t")]
        shared.append("".join(parts))
    return shared


def _sheet_targets(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    if "xl/workbook.xml" not in zf.namelist():
        raise CorruptDocumentError("Missing xl/workbook.xml in XLSX archive")
    wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
    rels: dict[str, str] = {}
    if "xl/_rels/workbook.xml.rels" in zf.namelist():
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        for rel in rels_root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
            rid = rel.attrib.get("Id", "")
            target = rel.attrib.get("Target", "").lstrip("/")
            if not target.startswith("xl/"):
                target = f"xl/{target}"
            rels[rid] = target

    sheets: list[tuple[str, str]] = []
    for idx, sheet in enumerate(wb_root.iter(f"{{{_SS_NS}}}sheet"), start=1):
        name = sheet.attrib.get("name") or f"Sheet{idx}"
        rid = sheet.attrib.get(f"{{{_REL_NS}}}id", "")
        target = rels.get(rid, f"xl/worksheets/sheet{idx}.xml")
        if target in zf.namelist():
            sheets.append((name, target))
    return sheets


class SpreadsheetParser(BaseParser):
    """Parses CSV, TSV, and OOXML XLSX files into TableData AST nodes with schemas."""

    name = "spreadsheet"
    supported_mime_types = frozenset(
        {
            "text/csv",
            "text/tab-separated-values",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        }
    )
    supported_extensions = frozenset({".csv", ".tsv", ".xlsx"})

    def __init__(self, config: SpreadsheetParserConfig | None = None) -> None:
        self.config = config or SpreadsheetParserConfig()

    def _rows_to_node(self, sheet_name: str, rows: list[list[str]]) -> DocumentNode:
        trimmed = [tuple(r[: self.config.max_columns]) for r in rows]
        if self.config.has_header and trimmed:
            headers = trimmed[0]
            body = tuple(trimmed[1 : self.config.max_rows_per_sheet + 1])
        else:
            max_cols = max((len(r) for r in trimmed), default=0)
            headers = tuple(f"col_{i + 1}" for i in range(max_cols))
            body = tuple(trimmed[: self.config.max_rows_per_sheet])
        table = TableData(headers=headers, rows=body, sheet_name=sheet_name)
        meta: dict[str, Any] = {"sheet_name": sheet_name, "row_count": table.row_count}
        if self.config.infer_schema:
            meta["schema"] = infer_sheet_schema(table).to_dict()
        return DocumentNode(node_type=NodeType.TABLE, table=table, metadata=meta)

    def _parse_delimited(self, payload: bytes, filename: str, delimiter: str | None) -> ParsedDocument:
        text = payload.decode(self.config.encoding, errors="replace")
        if delimiter is None:
            sample = text[:4096]
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                delimiter = dialect.delimiter
            except csv.Error:
                delimiter = ","
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        rows = [row for _, row in zip(range(self.config.max_rows_per_sheet + 1), reader) if row]
        sheet_name = Path(filename).stem
        node = self._rows_to_node(sheet_name, rows)
        mime = "text/tab-separated-values" if delimiter == "\t" else "text/csv"
        doc = ParsedDocument(
            filename=filename,
            mime_type=mime,
            parser_name=f"{self.name}:csv",
            nodes=[node],
            metadata=DocumentMetadata(title=sheet_name, page_count=1),
        )
        doc.recompute_word_count()
        return doc

    def _parse_xlsx(self, payload: bytes, filename: str) -> ParsedDocument:
        try:
            zf = zipfile.ZipFile(io.BytesIO(payload), mode="r")
        except zipfile.BadZipFile as exc:
            raise CorruptDocumentError(f"Corrupt XLSX archive '{filename}': {exc}", cause=exc) from exc

        nodes: list[DocumentNode] = []
        schemas: list[dict[str, Any]] = []
        with zf:
            shared_strings = _read_shared_strings(zf)
            sheets = _sheet_targets(zf)
            for sheet_name, target in sheets:
                root = ET.fromstring(zf.read(target))
                rows: list[list[str]] = []
                for row_el in root.iter(f"{{{_SS_NS}}}row"):
                    if len(rows) > self.config.max_rows_per_sheet:
                        break
                    row_cells: dict[int, str] = {}
                    max_col = -1
                    for cell in row_el.findall(f"{{{_SS_NS}}}c"):
                        ref = cell.attrib.get("r", "")
                        match = _CELL_REF_RE.match(ref)
                        col_idx = _col_letters_to_index(match.group(1)) if match else max_col + 1
                        max_col = max(max_col, col_idx)
                        cell_type = cell.attrib.get("t", "")
                        v_el = cell.find(f"{{{_SS_NS}}}v")
                        is_el = cell.find(f"{{{_SS_NS}}}is")
                        value = ""
                        if cell_type == "s" and v_el is not None and v_el.text is not None:
                            s_idx = int(v_el.text)
                            value = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
                        elif cell_type == "inlineStr" and is_el is not None:
                            value = "".join(t.text or "" for t in is_el.iter(f"{{{_SS_NS}}}t"))
                        elif cell_type == "b" and v_el is not None:
                            value = "true" if v_el.text == "1" else "false"
                        elif v_el is not None and v_el.text is not None:
                            value = v_el.text
                        row_cells[col_idx] = value
                    if max_col >= 0:
                        rows.append([row_cells.get(i, "") for i in range(max_col + 1)])
                node = self._rows_to_node(sheet_name, rows)
                nodes.append(node)
                if "schema" in node.metadata:
                    schemas.append(node.metadata["schema"])

        doc = ParsedDocument(
            filename=filename,
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            parser_name=f"{self.name}:xlsx",
            nodes=nodes,
            metadata=DocumentMetadata(
                title=Path(filename).stem,
                page_count=len(nodes),
                extra={"sheets": schemas} if schemas else {},
            ),
        )
        doc.recompute_word_count()
        return doc

    def parse(self, payload: bytes, *, filename: str, mime_type: str | None = None) -> ParsedDocument:
        """Dispatch CSV, TSV, or XLSX parsing based on extension/MIME."""
        ext = Path(filename).suffix.lower()
        if ext == ".xlsx" or (
            mime_type == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ):
            return self._parse_xlsx(payload, filename)
        delimiter = "\t" if ext == ".tsv" or mime_type == "text/tab-separated-values" else None
        return self._parse_delimited(payload, filename, delimiter)
