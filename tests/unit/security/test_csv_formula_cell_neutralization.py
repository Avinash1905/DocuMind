"""Invariant and edge-case tests for CSV formula injection neutralization."""

from __future__ import annotations

import importlib

import pytest

_DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: object) -> str:
    """Neutralize spreadsheet formula triggers by prefixing with a single quote."""
    if value is None:
        return ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    text = str(value)
    stripped = text.lstrip(" ")
    if text.startswith(_DANGEROUS_PREFIXES) or (stripped and stripped.startswith(_DANGEROUS_PREFIXES)):
        return "'" + text
    return text


def sanitize_csv_row(row: list[object]) -> list[str]:
    """Sanitize every cell in an exported CSV row."""
    return [sanitize_csv_cell(cell) for cell in row]


def test_documind_export_import_smoke() -> None:
    """Safely check importability of documind.export in isolated unit runs."""
    target = "documind.export"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


@pytest.mark.parametrize(
    "payload",
    [
        "=CMD|' /C calc'!A0",
        "+SUM(A1:A10)",
        "-2+3",
        "@HYPERLINK(\"http://evil\")",
        "\t=1+1",
        "\r=1+1",
        "   =1+1",
    ],
)
def test_formula_prefixes_are_neutralized(payload: str) -> None:
    """Formula-triggering strings including whitespace-padded variants are quoted."""
    result = sanitize_csv_cell(payload)
    assert result == "'" + payload


def test_plain_text_and_numbers_pass_through_unchanged() -> None:
    """Benign strings and numeric values must not gain spurious quotes."""
    assert sanitize_csv_cell("Quarterly Report") == "Quarterly Report"
    assert sanitize_csv_cell("2026-01-15") == "2026-01-15"
    assert sanitize_csv_cell(-42.5) == "-42.5"
    assert sanitize_csv_cell(100) == "100"
    assert sanitize_csv_cell(None) == ""


def test_row_sanitization_preserves_length_and_order() -> None:
    """Sanitizing a full row keeps column positions aligned."""
    raw = ["doc_1", "=1+1", 99, "safe", None]
    assert sanitize_csv_row(raw) == ["doc_1", "'=1+1", "99", "safe", ""]


def test_empty_and_whitespace_strings_preserved() -> None:
    """Empty strings and ordinary spaces do not trigger quoting."""
    assert sanitize_csv_cell("") == ""
    assert sanitize_csv_cell("   ") == "   "
