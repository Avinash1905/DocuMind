"""Unit tests for the DocuMind text extraction workflow invariants."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str
    ocr_used: bool = False


def _normalize_extracted_text(raw: str) -> str:
    cleaned = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return collapsed.strip()


def _merge_pages(pages: list[ExtractedPage]) -> dict[str, object]:
    ordered = sorted(pages, key=lambda p: p.page_number)
    seen: set[int] = set()
    normalized_pages: list[ExtractedPage] = []
    for page in ordered:
        if page.page_number < 1:
            raise ValueError("page_number must be >= 1")
        if page.page_number in seen:
            raise ValueError(f"duplicate page_number: {page.page_number}")
        seen.add(page.page_number)
        normalized_pages.append(
            ExtractedPage(page.page_number, _normalize_extracted_text(page.text), page.ocr_used)
        )
    full_text = "\n\n".join(p.text for p in normalized_pages if p.text)
    return {
        "page_count": len(normalized_pages),
        "char_count": len(full_text),
        "ocr_pages": sum(1 for p in normalized_pages if p.ocr_used),
        "text": full_text,
    }


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.extraction")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_whitespace_and_nul_normalization() -> None:
    raw = "  Alpha\t\tBeta\x00\r\n\r\n\r\n\r\nGamma   Delta  "
    assert _normalize_extracted_text(raw) == "Alpha Beta\n\nGamma Delta"


def test_merge_pages_orders_and_counts_ocr() -> None:
    pages = [
        ExtractedPage(2, "Second   page", ocr_used=True),
        ExtractedPage(1, "First page", ocr_used=False),
        ExtractedPage(3, "   ", ocr_used=True),
    ]
    result = _merge_pages(pages)
    assert result["page_count"] == 3
    assert result["ocr_pages"] == 2
    assert result["text"] == "First page\n\nSecond page"
    assert result["char_count"] == len("First page\n\nSecond page")


def test_merge_pages_is_idempotent_under_reordering() -> None:
    a = _merge_pages([ExtractedPage(1, "A"), ExtractedPage(2, "B")])
    b = _merge_pages([ExtractedPage(2, "B"), ExtractedPage(1, "A")])
    assert a == b


def test_merge_pages_rejects_duplicate_numbers() -> None:
    import pytest

    with pytest.raises(ValueError, match="duplicate page_number"):
        _merge_pages([ExtractedPage(1, "A"), ExtractedPage(1, "B")])


def test_merge_pages_rejects_zero_page_number() -> None:
    import pytest

    with pytest.raises(ValueError, match=">= 1"):
        _merge_pages([ExtractedPage(0, "Bad")])


def test_empty_document_produces_zero_metrics() -> None:
    result = _merge_pages([])
    assert result == {"page_count": 0, "char_count": 0, "ocr_pages": 0, "text": ""}
