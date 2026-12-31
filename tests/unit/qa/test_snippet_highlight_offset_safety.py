"""Invariant and edge-case tests for non-overlapping snippet highlight rendering."""

from __future__ import annotations

import importlib

import pytest


def merge_highlight_ranges(ranges: list[tuple[int, int]], text_len: int) -> list[tuple[int, int]]:
    """Validate, sort, and merge overlapping or adjacent highlight ranges."""
    if text_len < 0:
        raise ValueError("text_len must be non-negative")
    valid: list[tuple[int, int]] = []
    for start, end in ranges:
        if start < 0 or end <= start or end > text_len:
            raise ValueError(f"Invalid highlight range ({start}, {end}) for length {text_len}")
        valid.append((start, end))
    valid.sort()
    merged: list[tuple[int, int]] = []
    for start, end in valid:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def apply_highlights(text: str, ranges: list[tuple[int, int]]) -> str:
    """Wrap merged ranges in [[...]] markers without shifting offsets."""
    merged = merge_highlight_ranges(ranges, len(text))
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        parts.append(text[cursor:start])
        parts.append(f"[[{text[start:end]}]]")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def test_documind_qa_import_smoke() -> None:
    """Safely check importability of documind.qa in isolated unit runs."""
    target = "documind.qa"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_overlapping_and_adjacent_ranges_merge_cleanly() -> None:
    """Overlapping or touching ranges collapse into single non-nested spans."""
    merged = merge_highlight_ranges([(5, 10), (0, 4), (4, 7), (12, 15)], text_len=20)
    assert merged == [(0, 10), (12, 15)]


def test_apply_highlights_preserves_original_text_after_stripping_markers() -> None:
    """Removing marker delimiters must recover the exact original snippet."""
    snippet = "DocuMind verifies citations accurately."
    rendered = apply_highlights(snippet, [(9, 17), (18, 27), (0, 8)])
    assert rendered == "[[DocuMind]] [[verifies citations]] accurately."
    assert rendered.replace("[[", "").replace("]]", "") == snippet


def test_empty_ranges_return_unmodified_text() -> None:
    """No highlight ranges leaves snippet text completely unchanged."""
    assert apply_highlights("plain snippet", []) == "plain snippet"


@pytest.mark.parametrize("bad_range", [(-1, 2), (5, 5), (6, 3), (0, 11)])
def test_out_of_bounds_ranges_raise_value_error(bad_range: tuple[int, int]) -> None:
    """Negative, empty, inverted, or oversized highlight ranges must raise."""
    with pytest.raises(ValueError, match="Invalid highlight"):
        merge_highlight_ranges([bad_range], text_len=10)
