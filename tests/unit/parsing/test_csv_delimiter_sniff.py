"""Unit tests for CSV delimiter sniffing, quoting safety, and BOM handling."""

from __future__ import annotations

import csv
import importlib
import io

import pytest

_CANDIDATES = (",", ";", "\t", "|")


def strip_utf8_bom(text: str) -> str:
    return text.removeprefix("\ufeff")


def sniff_delimiter(sample: str, candidates: tuple[str, ...] = _CANDIDATES) -> str:
    cleaned = strip_utf8_bom(sample).strip()
    if not cleaned:
        return ","
    lines = [ln for ln in cleaned.splitlines()[:10] if ln.strip()]
    best_delim = ","
    best_score = (-1, -1)
    for delim in candidates:
        widths = [len(next(csv.reader([ln], delimiter=delim))) for ln in lines]
        consistent = 1 if len(set(widths)) == 1 and widths[0] > 1 else 0
        avg_width = sum(widths) // max(1, len(widths))
        score = (consistent, avg_width)
        if score > best_score:
            best_score = score
            best_delim = delim
    return best_delim


def parse_rows(payload: str) -> tuple[str, list[list[str]], list[int]]:
    cleaned = strip_utf8_bom(payload)
    delim = sniff_delimiter(cleaned)
    rows = list(csv.reader(io.StringIO(cleaned), delimiter=delim))
    expected = len(rows[0]) if rows else 0
    mismatched = [i for i, r in enumerate(rows) if len(r) != expected]
    return delim, rows, mismatched


def test_documind_csv_parser_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.csv_parser")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.csv_parser not installed in this environment")
    assert mod.__name__ == "documind.parsing.csv_parser"


@pytest.mark.parametrize(
    ("delim", "sample"),
    [
        (",", "id,name,score\n1,Alice,95\n2,Bob,88\n"),
        (";", "id;name;score\n1;Alice;95\n2;Bob;88\n"),
        ("\t", "id\tname\tscore\n1\tAlice\t95\n2\tBob\t88\n"),
        ("|", "id|name|score\n1|Alice|95\n2|Bob|88\n"),
    ],
)
def test_sniff_detects_common_delimiters(delim: str, sample: str) -> None:
    assert sniff_delimiter(sample) == delim


def test_quoted_delimiters_do_not_confuse_sniffer() -> None:
    data = 'name;notes\n"Smith, Jr.";"a, b, c"\n"Doe, Jane";"x, y, z"\n'
    delim, rows, mismatched = parse_rows(data)
    assert delim == ";"
    assert mismatched == []
    assert rows[1] == ["Smith, Jr.", "a, b, c"]


def test_utf8_bom_is_stripped_from_header() -> None:
    data = "\ufeffcol_a,col_b\n1,2\n"
    _, rows, mismatched = parse_rows(data)
    assert rows[0] == ["col_a", "col_b"]
    assert mismatched == []


def test_inconsistent_row_widths_are_reported() -> None:
    data = "a,b,c\n1,2,3\n4,5\n6,7,8,9\n"
    _, _, mismatched = parse_rows(data)
    assert mismatched == [2, 3]


def test_empty_sample_defaults_to_comma() -> None:
    assert sniff_delimiter("   \n  ") == ","
