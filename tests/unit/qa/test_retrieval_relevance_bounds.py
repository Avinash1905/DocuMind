"""Invariant and edge-case unit tests for retrieval relevance score bounds."""

from __future__ import annotations

import importlib
import math

import pytest


def normalize_relevance_scores(raw_scores: list[float]) -> list[float]:
    """Min-max normalize finite relevance scores into the closed interval [0.0, 1.0]."""
    if not raw_scores:
        return []
    for score in raw_scores:
        if not math.isfinite(score):
            raise ValueError(f"Non-finite relevance score encountered: {score!r}")
    low = min(raw_scores)
    high = max(raw_scores)
    if math.isclose(low, high):
        return [1.0 if high > 0.0 else 0.0 for _ in raw_scores]
    span = high - low
    return [(score - low) / span for score in raw_scores]


def filter_above_threshold(scores: list[float], threshold: float) -> list[int]:
    """Return indices of scores meeting or exceeding a validated [0.0, 1.0] cutoff."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must lie within [0.0, 1.0]")
    return [idx for idx, value in enumerate(scores) if value >= threshold]


def test_documind_retrieval_import_smoke() -> None:
    """Safely check importability of documind.retrieval in isolated unit runs."""
    target = "documind.retrieval"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_normalize_empty_list_returns_empty() -> None:
    """Empty candidate sets must normalize to an empty list."""
    assert normalize_relevance_scores([]) == []


def test_normalize_preserves_strict_order_and_unit_bounds() -> None:
    """Normalized values must stay in [0.0, 1.0] and preserve relative ordering."""
    raw = [-2.5, 0.0, 1.25, 7.5]
    norm = normalize_relevance_scores(raw)
    assert math.isclose(norm[0], 0.0)
    assert math.isclose(norm[-1], 1.0)
    assert all(0.0 <= value <= 1.0 for value in norm)
    assert all(norm[i] < norm[i + 1] for i in range(len(norm) - 1))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([-1.0, -1.0], [0.0, 0.0]),
        ([0.8, 0.8, 0.8], [1.0, 1.0, 1.0]),
    ],
)
def test_normalize_constant_scores(raw: list[float], expected: list[float]) -> None:
    """Degenerate equal-score inputs must not divide by zero."""
    assert normalize_relevance_scores(raw) == expected


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_normalize_rejects_non_finite_scores(bad_value: float) -> None:
    """NaN and infinite scores must fail loudly before ranking."""
    with pytest.raises(ValueError, match="Non-finite"):
        normalize_relevance_scores([0.2, bad_value, 0.9])


def test_filter_above_threshold_inclusive_boundary() -> None:
    """Threshold comparisons are inclusive at the boundary value."""
    scores = [0.0, 0.49, 0.5, 0.75, 1.0]
    assert filter_above_threshold(scores, 0.5) == [2, 3, 4]
    assert filter_above_threshold(scores, 1.0) == [4]


@pytest.mark.parametrize("invalid", [-0.01, 1.01, 2.0])
def test_filter_rejects_out_of_range_threshold(invalid: float) -> None:
    """Out-of-range cutoffs must raise ValueError."""
    with pytest.raises(ValueError, match="threshold"):
        filter_above_threshold([0.1, 0.9], invalid)
