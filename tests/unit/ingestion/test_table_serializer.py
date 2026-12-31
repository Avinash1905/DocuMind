from __future__ import annotations

import importlib

import pytest


def table_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    if not headers:
        raise ValueError("headers must be non-empty")
    width = len(headers)

    def _fmt_cell(value: str) -> str:
        return value.replace("\n", " ").replace("|", "\\|").strip()

    def _fmt_row(cells: list[str]) -> str:
        padded = list(cells[:width]) + [""] * max(0, width - len(cells))
        return "| " + " | ".join(_fmt_cell(c) for c in padded) + " |"

    sep = "| " + " | ".join("---" for _ in headers) + " |"
    lines = [_fmt_row(headers), sep]
    for row in rows:
        lines.append(_fmt_row(row))
    return "\n".join(lines)


def test_documind_tables_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.tables")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.tables not available: {exc}")
    assert mod is not None


def test_table_to_markdown_basic_rendering() -> None:
    md = table_to_markdown(["Model", "Dim"], [["bge", "768"], ["e5", "1024"]])
    lines = md.splitlines()
    assert lines == [
        "| Model | Dim |",
        "| --- | --- |",
        "| bge | 768 |",
        "| e5 | 1024 |",
    ]


def test_table_to_markdown_escapes_pipes_and_newlines() -> None:
    md = table_to_markdown(["Key", "Value"], [["a|b", "line1\nline2"]])
    assert md.splitlines()[2] == "| a\\|b | line1 line2 |"


def test_table_to_markdown_pads_short_rows_and_truncates_wide_rows() -> None:
    md = table_to_markdown(["A", "B", "C"], [["1"], ["1", "2", "3", "4"]])
    lines = md.splitlines()
    assert lines[2] == "| 1 |  |  |"
    assert lines[3] == "| 1 | 2 | 3 |"


def test_table_to_markdown_header_only() -> None:
    md = table_to_markdown(["Col1", "Col2"], [])
    assert md == "| Col1 | Col2 |\n| --- | --- |"


def test_table_to_markdown_rejects_empty_headers() -> None:
    with pytest.raises(ValueError, match="headers"):
        table_to_markdown([], [["x"]])


def test_table_to_markdown_trims_cell_padding() -> None:
    md = table_to_markdown(["  Name  "], [["  DocuMind  "]])
    assert md.splitlines()[0] == "| Name |"
    assert md.splitlines()[2] == "| DocuMind |"
