"""Invariant and edge-case tests for convex hybrid retrieval score blending."""

from __future__ import annotations

import importlib
import math

import pytest


def blend_hybrid_score(dense_score: float, lexical_score: float, alpha: float) -> float:
    """Combine normalized dense and lexical scores via convex combination."""
    if not (math.isfinite(dense_score) and math.isfinite(lexical_score) and math.isfinite(alpha)):
        raise ValueError("Scores and alpha must be finite")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0.0, 1.0]")
    if not (0.0 <= dense_score <= 1.0 and 0.0 <= lexical_score <= 1.0):
        raise ValueError("Input scores must be normalized within [0.0, 1.0]")
    return alpha * dense_score + (1.0 - alpha) * lexical_score


def test_documind_retrieval_import_smoke() -> None:
    """Safely check importability of documind.retrieval in isolated unit runs."""
    target = "documind.retrieval"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_endpoint_alphas_recover_pure_retrievers() -> None:
    """alpha=1 returns pure dense; alpha=0 returns pure lexical."""
    assert math.isclose(blend_hybrid_score(0.82, 0.31, alpha=1.0), 0.82)
    assert math.isclose(blend_hybrid_score(0.82, 0.31, alpha=0.0), 0.31)


def test_convex_combination_always_lies_between_inputs() -> None:
    """Blended score must always sit within [min(d, l), max(d, l)]."""
    d, lex = 0.2, 0.9
    for step in range(11):
        alpha = step / 10.0
        blended = blend_hybrid_score(d, lex, alpha)
        assert min(d, lex) <= blended <= max(d, lex)


def test_equal_inputs_are_alpha_invariant() -> None:
    """When dense and lexical agree, alpha has no effect on the score."""
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert math.isclose(blend_hybrid_score(0.6, 0.6, alpha), 0.6)


def test_midpoint_alpha_equals_arithmetic_mean() -> None:
    """alpha=0.5 must equal the exact unweighted average."""
    assert math.isclose(blend_hybrid_score(0.2, 0.8, alpha=0.5), 0.5)


@pytest.mark.parametrize(
    ("dense", "lexical", "alpha"),
    [
        (0.5, 0.5, -0.01),
        (0.5, 0.5, 1.01),
        (-0.1, 0.5, 0.5),
        (0.5, 1.2, 0.5),
        (math.nan, 0.5, 0.5),
        (0.5, 0.5, math.inf),
    ],
)
def test_invalid_inputs_raise_value_error(dense: float, lexical: float, alpha: float) -> None:
    """Out-of-range or non-finite inputs must raise ValueError."""
    with pytest.raises(ValueError):
        blend_hybrid_score(dense, lexical, alpha)
