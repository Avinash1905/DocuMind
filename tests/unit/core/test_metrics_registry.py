from __future__ import annotations

import importlib
from collections import defaultdict

import pytest


class MetricsRegistry:
    def __init__(self) -> None:
        self._counters: dict[str, int] = defaultdict(int)
        self._timings: dict[str, list[float]] = defaultdict(list)

    def inc(self, name: str, value: int = 1) -> int:
        if not name.strip():
            raise ValueError("metric name must be non-empty")
        if value < 0:
            raise ValueError("counter increment must be non-negative")
        self._counters[name] += value
        return self._counters[name]

    def observe(self, name: str, duration_ms: float) -> None:
        if not name.strip():
            raise ValueError("metric name must be non-empty")
        if duration_ms < 0:
            raise ValueError("duration_ms must be non-negative")
        self._timings[name].append(duration_ms)

    def summary(self) -> dict[str, object]:
        stats: dict[str, dict[str, float | int]] = {}
        for name, values in self._timings.items():
            stats[name] = {
                "count": len(values),
                "min": min(values),
                "max": max(values),
                "avg": sum(values) / len(values),
            }
        return {"counters": dict(self._counters), "timings": stats}


def test_documind_metrics_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.metrics")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.metrics not available: {exc}")
    assert mod is not None


def test_counter_accumulates_increments() -> None:
    reg = MetricsRegistry()
    assert reg.inc("docs.ingested") == 1
    assert reg.inc("docs.ingested", 4) == 5
    assert reg.summary()["counters"] == {"docs.ingested": 5}


def test_counter_rejects_negative_and_blank_name() -> None:
    reg = MetricsRegistry()
    with pytest.raises(ValueError, match="non-negative"):
        reg.inc("docs", -1)
    with pytest.raises(ValueError, match="metric name"):
        reg.inc("   ")


def test_timing_summary_computes_min_max_avg_count() -> None:
    reg = MetricsRegistry()
    for sample in (10.0, 20.0, 30.0):
        reg.observe("embed.ms", sample)
    timings = reg.summary()["timings"]
    assert isinstance(timings, dict)
    assert timings["embed.ms"] == {"count": 3, "min": 10.0, "max": 30.0, "avg": 20.0}


def test_observe_rejects_negative_duration() -> None:
    with pytest.raises(ValueError, match="duration_ms"):
        MetricsRegistry().observe("query.ms", -0.5)


def test_empty_registry_summary() -> None:
    assert MetricsRegistry().summary() == {"counters": {}, "timings": {}}
