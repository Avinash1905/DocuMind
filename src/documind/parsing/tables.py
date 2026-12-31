"""Table grid reconstruction from cell spans and CSV/Markdown export."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import io
import re


@dataclass(slots=True)
class TableCell:
    """Positioned cell input for geometric grid reconstruction."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    rowspan: int = 1
    colspan: int = 1


@dataclass(slots=True)
class ReconstructedTable:
    """Normalized 2D table with optional header row."""

    rows: list[list[str]] = field(default_factory=list)
    has_header: bool = False
    caption: str = ""

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    @property
    def num_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)

    def header(self) -> list[str]:
        """Return the header row if detected, otherwise synthetic column names."""
        if self.has_header and self.rows:
            return list(self.rows[0])
        return [f"col_{i}" for i in range(self.num_cols)]

    def body_rows(self) -> list[list[str]]:
        """Return data rows excluding the header row."""
        if self.has_header and self.rows:
            return [list(r) for r in self.rows[1:]]
        return [list(r) for r in self.rows]

    def to_records(self) -> list[dict[str, str]]:
        """Convert rows into dictionaries keyed by header names."""
        cols = self.header()
        records: list[dict[str, str]] = []
        for row in self.body_rows():
            padded = row + [""] * (len(cols) - len(row))
            records.append(dict(zip(cols, padded[: len(cols)])))
        return records

    def to_csv(self, *, delimiter: str = ",") -> str:
        """Serialize the table as RFC 4180 CSV."""
        buffer = io.StringIO()
        writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
        for row in self.rows:
            writer.writerow(row)
        return buffer.getvalue()

    def to_markdown(self) -> str:
        """Serialize the table as a GitHub-flavored Markdown table."""
        if not self.rows:
            return ""
        col_count = self.num_cols
        norm = [
            [cell.replace("|", "\\|").replace("\n", " ").strip() for cell in row]
            + [""] * (col_count - len(row))
            for row in self.rows
        ]
        head = self.header() if self.has_header else [f"Col {i + 1}" for i in range(col_count)]
        data = norm[1:] if self.has_header else norm
        lines = [
            "| " + " | ".join(head) + " |",
            "| " + " | ".join("---" for _ in head) + " |",
        ]
        for row in data:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)


class TableReconstructor:
    """Reconstruct rectangular tables from cell coordinates or delimited text."""

    _SEP_LINE_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")
    _NUM_RE = re.compile(r"^[+-]?\$?\d[\d,]*(?:\.\d+)?%?$")

    def __init__(self, row_tolerance: float = 8.0, col_tolerance: float = 12.0) -> None:
        self.row_tolerance = row_tolerance
        self.col_tolerance = col_tolerance

    def from_cells(self, cells: list[TableCell], *, caption: str = "") -> ReconstructedTable:
        """Cluster cell coordinates into row/column axes and populate a 2D grid."""
        if not cells:
            return ReconstructedTable(caption=caption)

        row_axes = self._cluster_positions([c.y0 for c in cells], self.row_tolerance)
        col_axes = self._cluster_positions([c.x0 for c in cells], self.col_tolerance)
        n_rows = len(row_axes)
        n_cols = len(col_axes)

        grid: list[list[str]] = [["" for _ in range(n_cols)] for _ in range(n_rows)]
        for cell in cells:
            r_idx = self._nearest_axis(cell.y0, row_axes)
            c_idx = self._nearest_axis(cell.x0, col_axes)
            value = " ".join(cell.text.split())
            r_end = min(n_rows, r_idx + max(1, cell.rowspan))
            c_end = min(n_cols, c_idx + max(1, cell.colspan))
            for r in range(r_idx, r_end):
                for c in range(c_idx, c_end):
                    if not grid[r][c]:
                        grid[r][c] = value
                    elif value and r == r_idx and c == c_idx:
                        grid[r][c] = f"{grid[r][c]} {value}".strip()

        has_header = self._detect_header(grid)
        return ReconstructedTable(rows=grid, has_header=has_header, caption=caption)

    def from_markdown(self, markdown_text: str, *, caption: str = "") -> ReconstructedTable:
        """Parse a pipe-delimited Markdown table into a `ReconstructedTable`."""
        raw_lines = [ln.strip() for ln in markdown_text.splitlines() if ln.strip() and "|" in ln]
        rows: list[list[str]] = []
        has_header = False
        for idx, line in enumerate(raw_lines):
            if self._SEP_LINE_RE.match(line):
                if idx == 1:
                    has_header = True
                continue
            stripped = line.strip("|")
            cells = [cell.replace("\\|", "|").strip() for cell in re.split(r"(?<!\\)\|", stripped)]
            rows.append(cells)

        max_cols = max((len(r) for r in rows), default=0)
        padded = [r + [""] * (max_cols - len(r)) for r in rows]
        if not has_header:
            has_header = self._detect_header(padded)
        return ReconstructedTable(rows=padded, has_header=has_header, caption=caption)

    def from_aligned_text(self, text: str, *, caption: str = "") -> ReconstructedTable:
        """Split whitespace-aligned columnar text into a normalized table."""
        rows: list[list[str]] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            parts = [p.strip() for p in re.split(r"\s{2,}|\t+", line.strip()) if p.strip()]
            if parts:
                rows.append(parts)
        max_cols = max((len(r) for r in rows), default=0)
        padded = [r + [""] * (max_cols - len(r)) for r in rows]
        return ReconstructedTable(rows=padded, has_header=self._detect_header(padded), caption=caption)

    @staticmethod
    def _cluster_positions(values: list[float], tolerance: float) -> list[float]:
        ordered = sorted(values)
        clusters: list[list[float]] = [[ordered[0]]]
        for val in ordered[1:]:
            if val - clusters[-1][-1] <= tolerance:
                clusters[-1].append(val)
            else:
                clusters.append([val])
        return [sum(c) / len(c) for c in clusters]

    @staticmethod
    def _nearest_axis(value: float, axes: list[float]) -> int:
        return min(range(len(axes)), key=lambda i: abs(axes[i] - value))

    def _detect_header(self, rows: list[list[str]]) -> bool:
        if len(rows) < 2:
            return False
        first = rows[0]
        if not any(cell.strip() for cell in first):
            return False
        first_numeric = sum(1 for c in first if self._NUM_RE.match(c.strip()))
        body_cells = [c.strip() for r in rows[1:] for c in r if c.strip()]
        if not body_cells:
            return False
        body_numeric = sum(1 for c in body_cells if self._NUM_RE.match(c))
        if first_numeric == 0 and body_numeric > 0:
            return True
        return first_numeric == 0 and all(len(c) <= 40 for c in first if c.strip())
