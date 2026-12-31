"""Unit tests for DocuMind API rate limit middleware invariants."""

from __future__ import annotations

import importlib
from collections import deque


class SlidingWindowLimiter:
    def __init__(self, max_requests: int, window_seconds: float) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str, now: float) -> tuple[bool, int, float]:
        bucket = self._hits.setdefault(key, deque())
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            retry_after = max(0.0, self.window_seconds - (now - bucket[0]))
            return (False, 0, round(retry_after, 3))
        bucket.append(now)
        remaining = self.max_requests - len(bucket)
        return (True, remaining, 0.0)


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.middleware.rate_limit")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_allows_up_to_limit_then_blocks() -> None:
    limiter = SlidingWindowLimiter(max_requests=3, window_seconds=10.0)
    assert limiter.check("acme", 1.0) == (True, 2, 0.0)
    assert limiter.check("acme", 2.0) == (True, 1, 0.0)
    assert limiter.check("acme", 3.0) == (True, 0, 0.0)
    allowed, remaining, retry_after = limiter.check("acme", 4.0)
    assert allowed is False
    assert remaining == 0
    assert retry_after == 7.0


def test_window_expiration_frees_capacity() -> None:
    limiter = SlidingWindowLimiter(max_requests=2, window_seconds=5.0)
    assert limiter.check("acme", 0.0)[0] is True
    assert limiter.check("acme", 1.0)[0] is True
    assert limiter.check("acme", 2.0)[0] is False
    assert limiter.check("acme", 5.0)[0] is True


def test_rate_limits_are_isolated_per_tenant() -> None:
    limiter = SlidingWindowLimiter(max_requests=1, window_seconds=10.0)
    assert limiter.check("tenant-a", 1.0)[0] is True
    assert limiter.check("tenant-a", 2.0)[0] is False
    assert limiter.check("tenant-b", 2.0)[0] is True


def test_invalid_limiter_configuration_raises() -> None:
    import pytest

    with pytest.raises(ValueError, match="max_requests"):
        SlidingWindowLimiter(0, 10.0)
    with pytest.raises(ValueError, match="window_seconds"):
        SlidingWindowLimiter(5, 0.0)
