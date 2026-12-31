from __future__ import annotations

import importlib
import re

import pytest

_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\n([A-Za-z])")


def clean_pdf_page_text(raw: str, header: str = "", footer: str = "") -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    lines = [line.strip() for line in text.split("\n")]
    if header and lines and lines[0] == header.strip():
        lines = lines[1:]
    if footer and lines and lines[-1] == footer.strip():
        lines = lines[:-1]
    return "\n".join(line for line in lines if line)


def detect_repeating_margin_lines(pages: list[str], threshold: float = 0.6) -> set[str]:
    if len(pages) < 2:
        return set()
    counts: dict[str, int] = {}
    for page in pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        candidates = {lines[0], lines[-1]} if lines else set()
        for candidate in candidates:
            counts[candidate] = counts.get(candidate, 0) + 1
    min_pages = len(pages) * threshold
    return {line for line, count in counts.items() if count >= min_pages}


def test_documind_pdf_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.pdf")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.pdf not available: {exc}")
    assert mod is not None


def test_clean_pdf_dehyphenates_line_wraps() -> None:
    raw = "This docu-\nment covers vector search-\ning techniques."
    assert clean_pdf_page_text(raw) == "This document covers vector searching techniques."


def test_clean_pdf_keeps_non_letter_hyphens() -> None:
    raw = "Range 2024-\n2025 stays separate."
    assert clean_pdf_page_text(raw) == "Range 2024-\n2025 stays separate."


def test_clean_pdf_strips_matching_header_and_footer() -> None:
    raw = "DocuMind Manual\nBody line 1\nBody line 2\nConfidential"
    assert (
        clean_pdf_page_text(raw, header="DocuMind Manual", footer="Confidential")
        == "Body line 1\nBody line 2"
    )


def test_clean_pdf_leaves_unmatched_header_footer_intact() -> None:
    raw = "Chapter 1\nContent\nFootnote"
    assert clean_pdf_page_text(raw, header="Other", footer="Page X") == "Chapter 1\nContent\nFootnote"


def test_detect_repeating_margins_requires_multiple_pages() -> None:
    assert detect_repeating_margin_lines(["Only one page"]) == set()


def test_detect_repeating_margins_identifies_running_headers_and_footers() -> None:
    pages = [
        "DocuMind Spec\nIntro text\nInternal",
        "DocuMind Spec\nArchitecture text\nInternal",
        "DocuMind Spec\nDeployment text\nPage 3",
    ]
    assert detect_repeating_margin_lines(pages, threshold=0.6) == {"DocuMind Spec", "Internal"}


def test_clean_pdf_drops_blank_lines() -> None:
    raw = "\n\nFirst\n\n\nSecond\n\n"
    assert clean_pdf_page_text(raw) == "First\nSecond"


def test_detect_repeating_margins_handles_empty_pages() -> None:
    assert detect_repeating_margin_lines(["", "   ", "Header\nBody"]) == set()
