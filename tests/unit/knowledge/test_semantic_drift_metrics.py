"""Unit tests for distribution drift metrics between knowledge index snapshots."""

from __future__ import annotations

import importlib
import math

import pytest


def to_probability_map(counts: dict[str, int], epsilon: float = 1e-9) -> dict[str, float]:
    keys = list(counts)
    if not keys:
        return {}
    total = sum(max(0, v) + epsilon for v in counts.values())
    return {k: (max(0, counts[k]) + epsilon) / total for k in keys}


def l1_drift(baseline: dict[str, int], current: dict[str, int]) -> float:
    all_keys = set(baseline) | set(current)
    if not all_keys:
        return 0.0
    p = to_probability_map({k: baseline.get(k, 0) for k in all_keys})
    q = to_probability_map({k: current.get(k, 0) for k in all_keys})
    return 0.5 * sum(abs(p[k] - q[k]) for k in all_keys)


def js_divergence(baseline: dict[str, int], current: dict[str, int]) -> float:
    all_keys = set(baseline) | set(current)
    if not all_keys:
        return 0.0
    p = to_probability_map({k: baseline.get(k, 0) for k in all_keys})
    q = to_probability_map({k: current.get(k, 0) for k in all_keys})
    m = {k: 0.5 * (p[k] + q[k]) for k in all_keys}
    kl_pm = sum(p[k] * math.log2(p[k] / m[k]) for k in all_keys)
    kl_qm = sum(q[k] * math.log2(q[k] / m[k]) for k in all_keys)
    return max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm)))


def test_documind_quality_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.quality")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.quality not installed in this environment")
    assert mod.__name__ == "documind.knowledge.quality"


def test_identical_snapshots_yield_zero_drift() -> None:
    snap = {"pdf": 40, "html": 30, "md": 30}
    assert l1_drift(snap, snap) == pytest.approx(0.0, abs=1e-9)
    assert js_divergence(snap, snap) == pytest.approx(0.0, abs=1e-9)


def test_disjoint_distributions_approach_unit_drift() -> None:
    a = {"pdf": 100}
    b = {"csv": 100}
    assert l1_drift(a, b) == pytest.approx(1.0, abs=1e-6)
    assert js_divergence(a, b) == pytest.approx(1.0, abs=1e-6)


def test_drift_metrics_are_symmetric_and_bounded() -> None:
    a = {"pdf": 50, "html": 50}
    b = {"pdf": 20, "html": 60, "md": 20}
    assert l1_drift(a, b) == pytest.approx(l1_drift(b, a))
    assert js_divergence(a, b) == pytest.approx(js_divergence(b, a))
    assert 0.0 <= l1_drift(a, b) <= 1.0
    assert 0.0 <= js_divergence(a, b) <= 1.0


def test_empty_snapshots_return_zero() -> None:
    assert l1_drift({}, {}) == 0.0
    assert js_divergence({}, {}) == 0.0
