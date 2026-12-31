"""Unit tests for character offset to line/column conversion and span slicing."""

from __future__ import annotations

import bisect
import importlib
import re

import pytest

_TOKEN_RE = re.compile(r"\S+")


def line_start_offsets(text: str) -> list[int]:
    starts = [0]
    for idx, ch in enumerate(text):
        if ch == "\n":
            starts.append(idx + 1)
    return starts


def offset_to_line_col(text: str, offset: int) -> tuple[int, int]:
    if not (0 <= offset <= len(text)):
        raise ValueError("offset out of range")
    starts = line_start_offsets(text)
    line_idx = bisect.bisect_right(starts, offset) - 1
    return line_idx + 1, (offset - starts[line_idx]) + 1


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def test_documind_offsets_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.offsets")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.offsets not installed in this environment")
    assert mod.__name__ == "documind.parsing.offsets"


def test_token_spans_slice_round_trip_and_monotonic() -> None:
    text = "alpha  beta\ngamma\tdelta"
    spans = tokenize_with_spans(text)
    assert [tok for tok, _, _ in spans] == ["alpha", "beta", "gamma", "delta"]
    prev_end = 0
    for tok, start, end in spans:
        assert text[start:end] == tok
        assert start >= prev_end
        prev_end = end


def test_offset_to_line_col_handles_multiline_and_unicode() -> None:
    text = "héllo\nworld\nok"
    assert offset_to_line_col(text, 0) == (1, 1)
    assert offset_to_line_col(text, 6) == (2, 1)
    assert offset_to_line_col(text, 9) == (2, 4)
    assert offset_to_line_col(text, 12) == (3, 1)


def test_out_of_range_offset_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        offset_to_line_col("abc", -1)
    with pytest.raises(ValueError, match="out of range"):
        offset_to_line_col("abc", 4)


def test_empty_text_has_no_tokens_and_origin_coordinate() -> None:
    assert tokenize_with_spans("") == []
    assert offset_to_line_col("", 0) == (1, 1)
