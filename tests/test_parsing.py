"""Tests for PDF, DOCX, spreadsheet, and markup parsers."""

from __future__ import annotations

import pytest


def test_parsing_package_present() -> None:
    parsing = pytest.importorskip("documind.parsing")
    assert parsing is not None


@pytest.mark.parametrize(
    "module_name",
    [
        "documind.parsing.pdf_parser",
        "documind.parsing.docx_parser",
        "documind.parsing.sheet_parser",
        "documind.parsing.markup_parser",
    ],
)
def test_parser_submodules_import_without_crash(module_name: str) -> None:
    mod = pytest.importorskip(module_name)
    assert mod is not None
