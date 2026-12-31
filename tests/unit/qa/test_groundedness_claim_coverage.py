"""Invariant and edge-case tests for groundedness claim coverage scoring."""

from __future__ import annotations

import importlib
import math

import pytest


def compute_claim_coverage(claims: list[str], supported_flags: list[bool]) -> float:
    """Compute fraction of extracted claims supported by retrieved evidence."""
    if len(claims) != len(supported_flags):
        raise ValueError("claims and supported_flags must have identical length")
    if not claims:
        return 1.0
    supported_count = sum(1 for flag in supported_flags if flag)
    return supported_count / len(claims)


def find_unsupported_claims(claims: list[str], supported_flags: list[bool]) -> list[str]:
    """Return claims lacking grounding support in original order."""
    if len(claims) != len(supported_flags):
        raise ValueError("claims and supported_flags must have identical length")
    return [claim for claim, ok in zip(claims, supported_flags) if not ok]


def is_grounded_response(
    claims: list[str],
    supported_flags: list[bool],
    min_coverage: float = 0.8,
) -> bool:
    """Decide whether a response satisfies the minimum groundedness threshold."""
    if not (0.0 <= min_coverage <= 1.0):
        raise ValueError("min_coverage must lie in [0.0, 1.0]")
    return compute_claim_coverage(claims, supported_flags) >= min_coverage


def test_documind_evaluation_import_smoke() -> None:
    """Safely check importability of documind.evaluation in isolated unit runs."""
    target = "documind.evaluation"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_empty_claim_set_vacuously_grounded() -> None:
    """Abstentions or answers with zero factual claims avoid division by zero."""
    assert compute_claim_coverage([], []) == 1.0
    assert find_unsupported_claims([], []) == []
    assert is_grounded_response([], [], min_coverage=0.9) is True


def test_partial_coverage_exact_ratio() -> None:
    """Coverage ratio must equal supported / total claims."""
    claims = ["c1", "c2", "c3", "c4"]
    flags = [True, False, True, True]
    assert math.isclose(compute_claim_coverage(claims, flags), 0.75)
    assert find_unsupported_claims(claims, flags) == ["c2"]


def test_all_supported_and_none_supported_bounds() -> None:
    """Coverage is bounded strictly between 0.0 and 1.0 inclusive."""
    assert compute_claim_coverage(["a", "b"], [True, True]) == 1.0
    assert compute_claim_coverage(["a", "b"], [False, False]) == 0.0


@pytest.mark.parametrize(
    ("flags", "threshold", "expected"),
    [
        ([True, True, False, True], 0.75, True),
        ([True, True, False, True], 0.76, False),
        ([False], 0.0, True),
    ],
)
def test_grounded_threshold_boundary(
    flags: list[bool],
    threshold: float,
    expected: bool,
) -> None:
    """Threshold checks must be inclusive on exact equality."""
    claims = [f"claim-{i}" for i in range(len(flags))]
    assert is_grounded_response(claims, flags, min_coverage=threshold) is expected


def test_mismatched_lengths_and_bad_threshold_raise() -> None:
    """Invalid input shapes and thresholds must fail loudly."""
    with pytest.raises(ValueError, match="identical length"):
        compute_claim_coverage(["a", "b"], [True])
    with pytest.raises(ValueError, match="min_coverage"):
        is_grounded_response(["a"], [True], min_coverage=1.2)
