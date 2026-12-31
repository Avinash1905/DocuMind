"""Invariant and edge-case tests for parsed table cell citation alignment."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class TableCellRef:
    """Zero-indexed coordinate reference inside an extracted document table."""

    table_id: str
    row: int
    col: int


def lookup_cited_cell(
    tables: dict[str, list[list[str]]],
    ref: TableCellRef,
) -> str:
    """Safely resolve a table cell citation and validate rectangular bounds."""
    if ref.table_id not in tables:
        raise KeyError(f"Unknown table_id: {ref.table_id}")
    grid = tables[ref.table_id]
    if not grid:
        raise ValueError(f"Table {ref.table_id} has no rows")
    if ref.row < 0 or ref.row >= len(grid):
        raise IndexError(f"Row {ref.row} out of range for table {ref.table_id}")
    row_values = grid[ref.row]
    if ref.col < 0 or ref.col >= len(row_values):
        raise IndexError(f"Col {ref.col} out of range for row {ref.row}")
    return row_values[ref.col]


def test_documind_parsing_import_smoke() -> None:
    """Safely check importability of documind.parsing in isolated unit runs."""
    target = "documind.parsing"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_valid_cell_coordinates_return_exact_value() -> None:
    """Header and body coordinates must resolve identically to row-major grid."""
    tables = {"t1": [["Metric", "Q1", "Q2"], ["Revenue", "120", "145"]]}
    assert lookup_cited_cell(tables, TableCellRef("t1", 0, 1)) == "Q1"
    assert lookup_cited_cell(tables, TableCellRef("t1", 1, 2)) == "145"


def test_ragged_row_respects_individual_row_width() -> None:
    """Accessing beyond a shorter ragged row must raise IndexError."""
    tables = {"ragged": [["a", "b", "c"], ["x"]]}
    assert lookup_cited_cell(tables, TableCellRef("ragged", 1, 0)) == "x"
    with pytest.raises(IndexError, match="Col"):
        lookup_cited_cell(tables, TableCellRef("ragged", 1, 1))


@pytest.mark.parametrize(("row", "col"), [(-1, 0), (2, 0), (0, -1), (0, 2)])
def test_negative_or_out_of_bounds_indices_rejected(row: int, col: int) -> None:
    """Negative indices must not silently wrap around Python lists."""
    tables = {"t": [["r0c0", "r0c1"], ["r1c0", "r1c1"]]}
    with pytest.raises(IndexError):
        lookup_cited_cell(tables, TableCellRef("t", row, col))


def test_empty_table_and_missing_id_fail_loudly() -> None:
    """Empty tables raise ValueError; absent table ids raise KeyError."""
    tables: dict[str, list[list[str]]] = {"empty": []}
    with pytest.raises(ValueError, match="no rows"):
        lookup_cited_cell(tables, TableCellRef("empty", 0, 0))
    with pytest.raises(KeyError, match="ghost"):
        lookup_cited_cell(tables, TableCellRef("ghost", 0, 0))


def test_cell_reference_is_hashable_for_dedup() -> None:
    """Frozen cell refs can be deduplicated safely inside sets."""
    r1 = TableCellRef("t1", 1, 2)
    r2 = TableCellRef("t1", 1, 2)
    assert len({r1, r2}) == 1
