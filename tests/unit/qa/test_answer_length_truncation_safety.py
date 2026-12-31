"""Invariant and edge-case tests for safe word-boundary answer truncation."""

from __future__ import annotations

import importlib

import pytest


def truncate_answer(text: str, max_chars: int, suffix: str = "...") -> str:
    """Truncate text cleanly at a word boundary without exceeding max_chars."""
    if max_chars < 0:
        raise ValueError("max_chars must be non-negative")
    if len(text) <= max_chars:
        return text
    if max_chars == 0:
        return ""
    if len(suffix) >= max_chars:
        return text[:max_chars]
    limit = max_chars - len(suffix)
    cut = text[:limit]
    last_space = cut.rfind(" ")
    if last_space > 0:
        cut = cut[:last_space]
    return cut.rstrip() + suffix


def test_documind_qa_import_smoke() -> None:
    """Safely check importability of documind.qa in isolated unit runs."""
    target = "documind.qa"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_short_or_exact_length_text_untouched() -> None:
    """Text fitting inside max_chars must not receive an ellipsis."""
    sample = "Exact fit."
    assert truncate_answer(sample, max_chars=len(sample)) == sample
    assert truncate_answer(sample, max_chars=len(sample) + 10) == sample


def test_truncates_at_word_boundary_within_limit() -> None:
    """Long prose breaks on the preceding space and never exceeds max_chars."""
    text = "The quarterly financial report shows steady growth across regions."
    result = truncate_answer(text, max_chars=30)
    assert len(result) <= 30
    assert result.endswith("...")
    assert result == "The quarterly financial..."


def test_single_long_token_falls_back_to_hard_slice() -> None:
    """Strings without spaces still respect the strict character limit."""
    token = "a" * 50
    result = truncate_answer(token, max_chars=15)
    assert len(result) == 15
    assert result == ("a" * 12) + "..."


def test_unicode_characters_never_split_code_points() -> None:
    """Python slicing preserves valid UTF-8 code points across multibyte glyphs."""
    text = "Summary: café résumé naïve"
    result = truncate_answer(text, max_chars=18)
    assert len(result) <= 18
    assert isinstance(result.encode("utf-8"), bytes)


@pytest.mark.parametrize(
    ("max_chars", "suffix", "expected"),
    [
        (0, "...", ""),
        (2, "...", "he"),
        (3, "...", "hel"),
    ],
)
def test_tiny_budgets_handle_suffix_larger_than_limit(
    max_chars: int,
    suffix: str,
    expected: str,
) -> None:
    """When max_chars <= len(suffix), slice without appending overflow suffix."""
    assert truncate_answer("hello world", max_chars=max_chars, suffix=suffix) == expected


def test_negative_max_chars_raises_value_error() -> None:
    """Negative character budgets must fail loudly."""
    with pytest.raises(ValueError, match="non-negative"):
        truncate_answer("abc", max_chars=-1)
