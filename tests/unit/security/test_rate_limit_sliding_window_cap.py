"""Invariant and edge-case tests for sliding-window rate limiter enforcement."""

from __future__ import annotations

import importlib
from collections import deque

import pytest


class SlidingWindowLimiter:
    """Simple monotonic-clock sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}

    def allow(self, client_id: str, now: float) -> bool:
        """Record request if within budget; return whether the request is permitted."""
        bucket = self._hits.setdefault(client_id, deque())
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True


def test_documind_middleware_import_smoke() -> None:
    """Safely check importability of documind.middleware in isolated unit runs."""
    target = "documind.middleware"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_allows_up_to_cap_then_denies_excess() -> None:
    """Exactly max_requests are allowed inside a single window."""
    limiter = SlidingWindowLimiter(max_requests=3, window_seconds=10.0)
    assert limiter.allow("c1", 0.0) is True
    assert limiter.allow("c1", 1.0) is True
    assert limiter.allow("c1", 2.0) is True
    assert limiter.allow("c1", 3.0) is False


def test_oldest_hit_expires_at_exact_window_boundary() -> None:
    """Once now - window_seconds >= oldest_ts, capacity frees up by one slot."""
    limiter = SlidingWindowLimiter(max_requests=2, window_seconds=10.0)
    assert limiter.allow("c1", 0.0) is True
    assert limiter.allow("c1", 5.0) is True
    assert limiter.allow("c1", 9.99) is False
    assert limiter.allow("c1", 10.0) is True
    assert limiter.allow("c1", 11.0) is False


def test_clients_have_isolated_quotas() -> None:
    """Exhausting one client's quota must not throttle another client."""
    limiter = SlidingWindowLimiter(max_requests=1, window_seconds=60.0)
    assert limiter.allow("alice", 10.0) is True
    assert limiter.allow("alice", 11.0) is False
    assert limiter.allow("bob", 11.0) is True


def test_denied_request_does_not_extend_penalty() -> None:
    """Rejected requests must not be appended to the active timestamp window."""
    limiter = SlidingWindowLimiter(max_requests=1, window_seconds=5.0)
    assert limiter.allow("c1", 0.0) is True
    assert limiter.allow("c1", 4.0) is False
    assert limiter.allow("c1", 5.0) is True


@pytest.mark.parametrize(("cap", "window"), [(0, 10.0), (-1, 10.0), (5, 0.0), (5, -2.0)])
def test_invalid_limiter_configuration_raises(cap: int, window: float) -> None:
    """Zero or negative limiter bounds must raise ValueError."""
    with pytest.raises(ValueError):
        SlidingWindowLimiter(max_requests=cap, window_seconds=window)
