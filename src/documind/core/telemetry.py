"""In-process telemetry metrics (counter, gauge, histogram) and tracing spans."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

LabelKey = tuple[tuple[str, str], ...]

_active_span: contextvars.ContextVar[Span | None] = contextvars.ContextVar(
    "documind_active_span", default=None
)


def _normalize_labels(labels: dict[str, str] | None) -> LabelKey:
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


@dataclass(frozen=True)
class MetricSnapshot:
    """Point-in-time snapshot of a metric series."""

    name: str
    kind: str
    labels: dict[str, str]
    value: float | dict[str, float]


class Counter:
    """Monotonically increasing labeled counter."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._lock = threading.Lock()
        self._values: dict[LabelKey, float] = {}

    def inc(self, amount: float = 1.0, *, labels: dict[str, str] | None = None) -> float:
        """Increment the counter by a non-negative amount."""
        if amount < 0:
            raise ValueError("Counter increment must be non-negative")
        key = _normalize_labels(labels)
        with self._lock:
            new_value = self._values.get(key, 0.0) + amount
            self._values[key] = new_value
            return new_value

    def get(self, *, labels: dict[str, str] | None = None) -> float:
        """Return the current value for the given label set."""
        with self._lock:
            return self._values.get(_normalize_labels(labels), 0.0)

    def snapshots(self) -> list[MetricSnapshot]:
        """Return snapshots for all recorded label combinations."""
        with self._lock:
            return [
                MetricSnapshot(self.name, "counter", dict(k), v)
                for k, v in self._values.items()
            ]


class Gauge:
    """Labeled gauge supporting arbitrary point-in-time values."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._lock = threading.Lock()
        self._values: dict[LabelKey, float] = {}

    def set(self, value: float, *, labels: dict[str, str] | None = None) -> None:
        """Set the gauge value."""
        with self._lock:
            self._values[_normalize_labels(labels)] = value

    def inc(self, amount: float = 1.0, *, labels: dict[str, str] | None = None) -> float:
        """Add delta to the gauge and return the new value."""
        key = _normalize_labels(labels)
        with self._lock:
            new_value = self._values.get(key, 0.0) + amount
            self._values[key] = new_value
            return new_value

    def dec(self, amount: float = 1.0, *, labels: dict[str, str] | None = None) -> float:
        """Subtract delta from the gauge and return the new value."""
        return self.inc(-amount, labels=labels)

    def get(self, *, labels: dict[str, str] | None = None) -> float:
        """Return the current gauge value."""
        with self._lock:
            return self._values.get(_normalize_labels(labels), 0.0)

    def snapshots(self) -> list[MetricSnapshot]:
        """Return snapshots for all recorded label combinations."""
        with self._lock:
            return [
                MetricSnapshot(self.name, "gauge", dict(k), v)
                for k, v in self._values.items()
            ]


class Histogram:
    """Labeled histogram tracking count, sum, min, max, and cumulative buckets."""

    DEFAULT_BUCKETS: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

    def __init__(
        self,
        name: str,
        description: str = "",
        buckets: tuple[float, ...] = DEFAULT_BUCKETS,
    ) -> None:
        self.name = name
        self.description = description
        self.buckets = tuple(sorted(buckets))
        self._lock = threading.Lock()
        self._data: dict[LabelKey, list[float]] = {}

    def observe(self, value: float, *, labels: dict[str, str] | None = None) -> None:
        """Record a numeric observation."""
        key = _normalize_labels(labels)
        with self._lock:
            self._data.setdefault(key, []).append(value)

    def summary(self, *, labels: dict[str, str] | None = None) -> dict[str, float]:
        """Return aggregate summary statistics for a label set."""
        with self._lock:
            samples = list(self._data.get(_normalize_labels(labels), ()))
        if not samples:
            return {"count": 0.0, "sum": 0.0, "min": 0.0, "max": 0.0, "avg": 0.0}
        ordered = sorted(samples)
        count = len(ordered)
        total = sum(ordered)
        p95_idx = min(count - 1, int(0.95 * (count - 1)))
        return {
            "count": float(count),
            "sum": total,
            "min": ordered[0],
            "max": ordered[-1],
            "avg": total / count,
            "p95": ordered[p95_idx],
        }

    def snapshots(self) -> list[MetricSnapshot]:
        """Return summary snapshots for all label combinations."""
        with self._lock:
            keys = list(self._data.keys())
        return [
            MetricSnapshot(self.name, "histogram", dict(k), self.summary(labels=dict(k)))
            for k in keys
        ]


@dataclass
class Span:
    """Lightweight distributed-tracing span."""

    name: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    parent_span_id: str | None = None
    start_ns: int = field(default_factory=time.time_ns)
    end_ns: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    error_message: str | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        """Attach a key/value attribute to the span."""
        self.attributes[key] = value

    def add_event(self, name: str, **attributes: Any) -> None:
        """Append a timestamped event annotation to the span."""
        self.events.append({"name": name, "timestamp_ns": time.time_ns(), "attributes": attributes})

    def record_error(self, exc: BaseException) -> None:
        """Mark the span as errored and record exception details."""
        self.status = "error"
        self.error_message = f"{type(exc).__name__}: {exc}"
        self.add_event("exception", type=type(exc).__name__, message=str(exc))

    def finish(self) -> None:
        """Finalize the span end timestamp."""
        if self.end_ns is None:
            self.end_ns = time.time_ns()

    @property
    def duration_ms(self) -> float:
        """Return span duration in milliseconds."""
        end = self.end_ns if self.end_ns is not None else time.time_ns()
        return max(0.0, (end - self.start_ns) / 1_000_000.0)


class TelemetryRegistry:
    """Central registry for DocuMind metrics and finished trace spans."""

    def __init__(self, *, max_spans: int = 1000) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, Counter] = {}
        self._gauges: dict[str, Gauge] = {}
        self._histograms: dict[str, Histogram] = {}
        self._spans: list[Span] = []
        self._max_spans = max_spans

    def counter(self, name: str, description: str = "") -> Counter:
        """Get or create a named Counter."""
        with self._lock:
            return self._counters.setdefault(name, Counter(name, description))

    def gauge(self, name: str, description: str = "") -> Gauge:
        """Get or create a named Gauge."""
        with self._lock:
            return self._gauges.setdefault(name, Gauge(name, description))

    def histogram(
        self,
        name: str,
        description: str = "",
        buckets: tuple[float, ...] = Histogram.DEFAULT_BUCKETS,
    ) -> Histogram:
        """Get or create a named Histogram."""
        with self._lock:
            return self._histograms.setdefault(name, Histogram(name, description, buckets))

    @contextlib.contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        """Open a child span attached to the current contextvars trace."""
        parent = _active_span.get()
        current = Span(
            name=name,
            trace_id=parent.trace_id if parent else uuid.uuid4().hex,
            parent_span_id=parent.span_id if parent else None,
            attributes=dict(attributes),
        )
        token = _active_span.set(current)
        try:
            yield current
        except BaseException as exc:
            current.record_error(exc)
            raise
        finally:
            current.finish()
            _active_span.reset(token)
            with self._lock:
                self._spans.append(current)
                if len(self._spans) > self._max_spans:
                    del self._spans[: len(self._spans) - self._max_spans]

    def recent_spans(self) -> list[Span]:
        """Return a copy of recorded spans."""
        with self._lock:
            return list(self._spans)

    def snapshot(self) -> dict[str, list[dict[str, Any]]]:
        """Serialize all registered metrics into a JSON-compatible snapshot."""
        metrics: list[MetricSnapshot] = []
        with self._lock:
            counters = list(self._counters.values())
            gauges = list(self._gauges.values())
            histograms = list(self._histograms.values())
        for metric in (*counters, *gauges, *histograms):
            metrics.extend(metric.snapshots())
        return {
            "metrics": [
                {"name": m.name, "kind": m.kind, "labels": m.labels, "value": m.value}
                for m in metrics
            ]
        }

    def reset(self) -> None:
        """Clear all registered metrics and recorded spans."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._spans.clear()


_default_telemetry = TelemetryRegistry()


def get_telemetry() -> TelemetryRegistry:
    """Return the process-wide TelemetryRegistry singleton."""
    return _default_telemetry


def timed(metric_name: str, *, labels: dict[str, str] | None = None) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator recording execution duration into a Histogram in seconds."""
    hist = get_telemetry().histogram(metric_name, f"Duration of {metric_name} in seconds")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                hist.observe(time.perf_counter() - start, labels=labels)

        return wrapper

    return decorator


def traced(span_name: str | None = None) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator wrapping a callable inside a telemetry Span."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        name = span_name or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with get_telemetry().span(name):
                return func(*args, **kwargs)

        return wrapper

    return decorator
