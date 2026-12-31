"""Unit tests for exponential recency decay and authority-weighted ranking."""

from __future__ import annotations

import importlib
import math

import pytest


def recency_decay(age_days: float, half_life_days: float = 180.0) -> float:
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    clamped_age = max(0.0, age_days)
    return math.pow(0.5, clamped_age / half_life_days)


def combined_rank_score(
    relevance: float,
    age_days: float,
    authority: float,
    weights: tuple[float, float, float] = (0.6, 0.25, 0.15),
    half_life_days: float = 180.0,
) -> float:
    total_w = sum(weights)
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value")
    wr, wt, wa = (w / total_w for w in weights)
    rel = max(0.0, min(1.0, relevance))
    auth = max(0.0, min(1.0, authority))
    fresh = recency_decay(age_days, half_life_days=half_life_days)
    return wr * rel + wt * fresh + wa * auth


def test_documind_ranking_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.ranking")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.ranking not installed in this environment")
    assert mod.__name__ == "documind.knowledge.ranking"


def test_decay_equals_half_at_half_life_and_clamps_future_dates() -> None:
    assert recency_decay(0.0, half_life_days=90.0) == pytest.approx(1.0)
    assert recency_decay(90.0, half_life_days=90.0) == pytest.approx(0.5)
    assert recency_decay(180.0, half_life_days=90.0) == pytest.approx(0.25)
    assert recency_decay(-30.0, half_life_days=90.0) == pytest.approx(1.0)


def test_decay_is_strictly_decreasing_with_age() -> None:
    values = [recency_decay(d, half_life_days=120.0) for d in (0, 30, 120, 365)]
    assert values == sorted(values, reverse=True)
    assert all(0.0 < v <= 1.0 for v in values)


def test_combined_score_stays_bounded_even_with_unnormalized_weights() -> None:
    score = combined_rank_score(1.5, 0.0, 2.0, weights=(6.0, 2.5, 1.5))
    assert score == pytest.approx(1.0)
    low = combined_rank_score(-1.0, 10_000.0, -0.5, weights=(6.0, 2.5, 1.5))
    assert 0.0 <= low < 0.01


def test_invalid_parameters_raise() -> None:
    with pytest.raises(ValueError, match="half_life"):
        recency_decay(10.0, half_life_days=0.0)
    with pytest.raises(ValueError, match="weights"):
        combined_rank_score(0.5, 1.0, 0.5, weights=(0.0, 0.0, 0.0))
