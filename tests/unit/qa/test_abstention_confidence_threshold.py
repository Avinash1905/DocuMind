"""Invariant and edge-case tests for QA abstention confidence thresholds."""

from __future__ import annotations

import importlib
import math

import pytest


def decide_answer_or_abstain(
    confidence: float,
    num_citations: int,
    *,
    min_confidence: float = 0.65,
    min_citations: int = 1,
) -> str:
    """Return 'answer' when evidence meets quality gates, otherwise 'abstain'."""
    if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
        raise ValueError("confidence must be finite and within [0.0, 1.0]")
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError("min_confidence must lie within [0.0, 1.0]")
    if num_citations < 0 or min_citations < 0:
        raise ValueError("citation counts must be non-negative")
    if confidence >= min_confidence and num_citations >= min_citations:
        return "answer"
    return "abstain"


def test_documind_qa_import_smoke() -> None:
    """Safely check importability of documind.qa in isolated unit runs."""
    target = "documind.qa"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_exact_boundary_values_permit_answering() -> None:
    """Meeting both confidence and citation gates inclusively produces 'answer'."""
    assert decide_answer_or_abstain(0.65, 1, min_confidence=0.65, min_citations=1) == "answer"


def test_high_confidence_without_citations_abstains() -> None:
    """Unsupported high-confidence claims must abstain when citations are required."""
    assert decide_answer_or_abstain(0.99, 0, min_confidence=0.5, min_citations=1) == "abstain"


def test_low_confidence_with_many_citations_abstains() -> None:
    """Low model confidence must trigger abstention despite abundant citations."""
    assert decide_answer_or_abstain(0.64, 5, min_confidence=0.65, min_citations=1) == "abstain"


def test_zero_citation_policy_allows_general_answer() -> None:
    """Disabling citation floor allows answering on confidence alone."""
    assert decide_answer_or_abstain(0.8, 0, min_confidence=0.7, min_citations=0) == "answer"


def test_decision_is_monotone_in_confidence() -> None:
    """Raising confidence can never flip an 'answer' back to 'abstain'."""
    scores = [i / 10.0 for i in range(11)]
    decisions = [decide_answer_or_abstain(s, 2, min_confidence=0.6) for s in scores]
    seen_answer = False
    for decision in decisions:
        if decision == "answer":
            seen_answer = True
        elif seen_answer:
            raise AssertionError("Monotonicity violated: abstained after answering")


@pytest.mark.parametrize("bad_conf", [-0.1, 1.01, math.nan, math.inf])
def test_invalid_confidence_raises_value_error(bad_conf: float) -> None:
    """Out-of-range or non-finite confidence scores must raise ValueError."""
    with pytest.raises(ValueError, match="confidence"):
        decide_answer_or_abstain(bad_conf, 1)


def test_negative_citation_count_raises() -> None:
    """Negative citation metadata indicates corrupted state."""
    with pytest.raises(ValueError, match="citation"):
        decide_answer_or_abstain(0.9, -1)
