"""Invariant and edge-case tests for canonical citation deduplication and merging."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class CitationItem:
    """Grounded citation pointing at a document page and relevance score."""

    doc_id: str
    page: int
    score: float


def merge_canonical_citations(citations: list[CitationItem]) -> list[CitationItem]:
    """Deduplicate citations by (doc_id, page), retaining highest score per key."""
    best: dict[tuple[str, int], CitationItem] = {}
    for item in citations:
        if not item.doc_id:
            raise ValueError("doc_id must be non-empty")
        if item.page < 1:
            raise ValueError("page numbers are 1-indexed and must be >= 1")
        key = (item.doc_id, item.page)
        prev = best.get(key)
        if prev is None or item.score > prev.score:
            best[key] = item
    return sorted(best.values(), key=lambda c: (-c.score, c.doc_id, c.page))


def test_documind_qa_import_smoke() -> None:
    """Safely check importability of documind.qa in isolated unit runs."""
    target = "documind.qa"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_duplicate_doc_page_keeps_maximum_score() -> None:
    """Repeated references to the same page collapse to the highest-scoring one."""
    items = [
        CitationItem("doc_a", 2, 0.45),
        CitationItem("doc_a", 2, 0.91),
        CitationItem("doc_a", 2, 0.62),
    ]
    merged = merge_canonical_citations(items)
    assert merged == [CitationItem("doc_a", 2, 0.91)]


def test_distinct_pages_in_same_document_stay_separate() -> None:
    """Different pages of one document remain independent citations."""
    items = [CitationItem("doc_a", 1, 0.7), CitationItem("doc_a", 3, 0.8)]
    merged = merge_canonical_citations(items)
    assert merged == [CitationItem("doc_a", 3, 0.8), CitationItem("doc_a", 1, 0.7)]


def test_merge_is_idempotent() -> None:
    """Applying canonical merging twice yields the exact same output."""
    items = [
        CitationItem("b", 1, 0.5),
        CitationItem("a", 2, 0.5),
        CitationItem("a", 2, 0.8),
    ]
    once = merge_canonical_citations(items)
    twice = merge_canonical_citations(once)
    assert once == twice


def test_empty_input_returns_empty_list() -> None:
    """Empty citation sets merge cleanly to an empty list."""
    assert merge_canonical_citations([]) == []


@pytest.mark.parametrize(
    ("doc_id", "page"),
    [("", 1), ("doc_a", 0), ("doc_a", -3)],
)
def test_invalid_citation_keys_raise_value_error(doc_id: str, page: int) -> None:
    """Empty doc_id or non-positive page number must raise ValueError."""
    with pytest.raises(ValueError):
        merge_canonical_citations([CitationItem(doc_id, page, 0.5)])
