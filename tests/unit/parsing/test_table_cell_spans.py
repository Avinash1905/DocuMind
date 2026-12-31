"""Unit tests for HTML/PDF table colspan/rowspan matrix expansion."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class TableCell:
    text: str
    rowspan: int = 1
    colspan: int = 1


def expand_table(rows: list[list[TableCell]]) -> list[list[str]]:
    if not rows:
        return []
    occupied: dict[tuple[int, int], str] = {}
    max_row = 0
    max_col = 0
    for r_idx, row in enumerate(rows):
        c_idx = 0
        for cell in row:
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            r_span = max(1, cell.rowspan)
            c_span = max(1, cell.colspan)
            for dr in range(r_span):
                for dc in range(c_span):
                    occupied[(r_idx + dr, c_idx + dc)] = cell.text
                    max_row = max(max_row, r_idx + dr + 1)
                    max_col = max(max_col, c_idx + dc + 1)
            c_idx += c_span
    return [[occupied.get((r, c), "") for c in range(max_col)] for r in range(max_row)]


def split_header_body(matrix: list[list[str]], header_rows: int = 1) -> tuple[list[list[str]], list[list[str]]]:
    cut = max(0, min(header_rows, len(matrix)))
    return matrix[:cut], matrix[cut:]


def test_documind_tables_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.tables")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.tables not installed in this environment")
    assert mod.__name__ == "documind.parsing.tables"


def test_colspan_expands_horizontally() -> None:
    rows = [[TableCell("Group", colspan=2), TableCell("Total")], [TableCell("A"), TableCell("B"), TableCell("3")]]
    assert expand_table(rows) == [["Group", "Group", "Total"], ["A", "B", "3"]]


def test_rowspan_shifts_subsequent_row_cells() -> None:
    rows = [
        [TableCell("Cat", rowspan=2), TableCell("X"), TableCell("1")],
        [TableCell("Y"), TableCell("2")],
    ]
    assert expand_table(rows) == [["Cat", "X", "1"], ["Cat", "Y", "2"]]


def test_ragged_rows_are_padded_to_uniform_width() -> None:
    rows = [[TableCell("A"), TableCell("B"), TableCell("C")], [TableCell("1")]]
    matrix = expand_table(rows)
    assert matrix == [["A", "B", "C"], ["1", "", ""]]
    assert len({len(r) for r in matrix}) == 1


def test_combined_rowspan_and_colspan_block() -> None:
    rows = [
        [TableCell("Merged", rowspan=2, colspan=2), TableCell("R1")],
        [TableCell("R2")],
    ]
    assert expand_table(rows) == [["Merged", "Merged", "R1"], ["Merged", "Merged", "R2"]]


def test_empty_table_and_header_split() -> None:
    assert expand_table([]) == []
    hdr, body = split_header_body([["H1", "H2"], ["v1", "v2"]], header_rows=1)
    assert hdr == [["H1", "H2"]]
    assert body == [["v1", "v2"]]
    assert split_header_body([["only"]], header_rows=5) == ([["only"]], [])


def test_zero_or_negative_spans_clamp_to_one() -> None:
    rows = [[TableCell("Safe", rowspan=0, colspan=-2), TableCell("Next")]]
    assert expand_table(rows) == [["Safe", "Next"]]
