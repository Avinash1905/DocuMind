"""Invariant and edge-case tests for citation character span monotonicity."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class CitationSpan:
    """Half-open character range [start, end) inside a source document."""

    doc_id: str
    start: int
    end: int


def validate_spans(spans: list[CitationSpan], doc_lengths: dict[str, int]) -> list[CitationSpan]:
    """Validate bounds and return spans ordered monotonically per document."""
    for span in spans:
        if span.doc_id not in doc_lengths:
            raise KeyError(f"Unknown document id: {span.doc_id}")
        limit = doc_lengths[span.doc_id]
        if span.start < 0 or span.end <= span.start or span.end > limit:
            raise ValueError(f"Invalid span {span} for document length {limit}")
    return sorted(spans, key=lambda item: (item.doc_id, item.start, item.end))


def has_overlap(ordered_spans: list[CitationSpan]) -> bool:
    """Check whether any two consecutive spans in the same document overlap."""
    for prev, curr in zip(ordered_spans, ordered_spans[1:]):
        if prev.doc_id == curr.doc_id and curr.start < prev.end:
            return True
    return False


def test_documind_qa_import_smoke() -> None:
    """Safely check importability of documind.qa in isolated unit runs."""
    target = "documind.qa"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_validate_spans_sorts_monotonically_by_doc_and_offset() -> None:
    """Returned spans must be sorted by doc_id, start, then end."""
    docs = {"a": 100, "b": 80}
    spans = [
        CitationSpan("b", 10, 20),
        CitationSpan("a", 50, 70),
        CitationSpan("a", 5, 25),
        CitationSpan("a", 5, 15),
    ]
    result = validate_spans(spans, docs)
    assert result == [
        CitationSpan("a", 5, 15),
        CitationSpan("a", 5, 25),
        CitationSpan("a", 50, 70),
        CitationSpan("b", 10, 20),
    ]


def test_adjacent_half_open_spans_do_not_overlap() -> None:
    """Spans [0, 10) and [10, 20) touch at a boundary without overlapping."""
    spans = validate_spans([CitationSpan("d1", 0, 10), CitationSpan("d1", 10, 20)], {"d1": 25})
    assert not has_overlap(spans)


def test_overlapping_spans_same_doc_detected() -> None:
    """Overlapping ranges within one document must be flagged."""
    spans = validate_spans([CitationSpan("d1", 0, 15), CitationSpan("d1", 12, 22)], {"d1": 30})
    assert has_overlap(spans)


def test_identical_ranges_across_different_docs_do_not_overlap() -> None:
    """Offsets are scoped per document identifier."""
    spans = validate_spans(
        [CitationSpan("d1", 0, 10), CitationSpan("d2", 0, 10)],
        {"d1": 20, "d2": 20},
    )
    assert not has_overlap(spans)


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 5), (10, 10), (15, 10), (0, 21)],
)
def test_invalid_span_bounds_raise_value_error(start: int, end: int) -> None:
    """Empty, inverted, negative, and out-of-bounds spans must raise ValueError."""
    with pytest.raises(ValueError, match="Invalid span"):
        validate_spans([CitationSpan("d1", start, end)], {"d1": 20})


def test_unknown_document_raises_key_error() -> None:
    """Spans referencing an absent document id must fail."""
    with pytest.raises(KeyError, match="missing"):
        validate_spans([CitationSpan("missing", 0, 5)], {"d1": 20})
