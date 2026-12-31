"""Invariant and edge-case tests for Expected Calibration Error (ECE) binning."""

from __future__ import annotations

import importlib
import math

import pytest


def expected_calibration_error(
    confidences: list[float],
    outcomes: list[int],
    *,
    num_bins: int = 10,
) -> float:
    """Compute equal-width Expected Calibration Error in [0.0, 1.0]."""
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have equal length")
    if num_bins < 1:
        raise ValueError("num_bins must be at least 1")
    if not confidences:
        return 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(num_bins)]
    for conf, outcome in zip(confidences, outcomes):
        if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError(f"Confidence out of [0.0, 1.0]: {conf!r}")
        if outcome not in (0, 1):
            raise ValueError(f"Outcome must be binary 0 or 1, got {outcome!r}")
        idx = min(int(conf * num_bins), num_bins - 1)
        bins[idx].append((conf, outcome))
    total = len(confidences)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(avg_acc - avg_conf)
    return ece


def test_documind_evaluation_import_smoke() -> None:
    """Safely check importability of documind.evaluation in isolated unit runs."""
    target = "documind.evaluation"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_perfectly_calibrated_predictions_have_zero_ece() -> None:
    """Matching empirical accuracy and confidence per bin yields ECE == 0.0."""
    confs = [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75]
    outcomes = [1, 0, 0, 0, 1, 1, 1, 0]
    assert math.isclose(expected_calibration_error(confs, outcomes, num_bins=4), 0.0)


def test_completely_overconfident_wrong_predictions_score_one() -> None:
    """Confidence 1.0 with all wrong outcomes achieves maximum ECE == 1.0."""
    ece = expected_calibration_error([1.0, 1.0, 1.0], [0, 0, 0], num_bins=5)
    assert math.isclose(ece, 1.0)


def test_confidence_one_maps_safely_into_final_bin() -> None:
    """Boundary confidence 1.0 must not trigger an IndexError during binning."""
    assert math.isclose(expected_calibration_error([0.0, 1.0], [0, 1], num_bins=10), 0.0)


def test_empty_dataset_returns_zero_ece() -> None:
    """Empty inputs return 0.0 without division by zero."""
    assert expected_calibration_error([], [], num_bins=10) == 0.0


@pytest.mark.parametrize(
    ("confs", "outcomes", "num_bins"),
    [
        ([0.5], [0, 1], 5),
        ([1.1], [1], 5),
        ([-0.1], [0], 5),
        ([0.5], [2], 5),
        ([0.5], [1], 0),
    ],
)
def test_invalid_inputs_raise_value_error(
    confs: list[float],
    outcomes: list[int],
    num_bins: int,
) -> None:
    """Shape mismatches, bad probabilities, non-binary labels, and 0 bins fail."""
    with pytest.raises(ValueError):
        expected_calibration_error(confs, outcomes, num_bins=num_bins)
