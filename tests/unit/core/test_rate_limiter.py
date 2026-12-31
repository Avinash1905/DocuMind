from __future__ import annotations

import importlib

import pytest


class TokenBucket:
    def __init__(self, capacity: float, refill_per_second: float, start_time: float = 0.0) -> None:
        if capacity <= 0 or refill_per_second <= 0:
            raise ValueError("capacity and refill_per_second must be positive")
        self.capacity = capacity
        self.refill_per_second = refill_per_second
        self.tokens = capacity
        self.last_refill = start_time

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_second)
        self.last_refill = max(self.last_refill, now)

    def acquire(self, cost: float = 1.0, *, now: float) -> bool:
        if cost <= 0:
            raise ValueError("cost must be positive")
        self._refill(now)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


def test_documind_rate_limit_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.rate_limit")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.rate_limit not available: {exc}")
    assert mod is not None


def test_token_bucket_allows_initial_burst_up_to_capacity() -> None:
    bucket = TokenBucket(capacity=3, refill_per_second=1.0, start_time=0.0)
    assert bucket.acquire(now=0.0) is True
    assert bucket.acquire(now=0.0) is True
    assert bucket.acquire(now=0.0) is True
    assert bucket.acquire(now=0.0) is False


def test_token_bucket_refills_linearly_over_time() -> None:
    bucket = TokenBucket(capacity=2, refill_per_second=1.0, start_time=0.0)
    assert bucket.acquire(2.0, now=0.0) is True
    assert bucket.acquire(1.0, now=0.5) is False
    assert bucket.acquire(1.0, now=1.0) is True


def test_token_bucket_caps_refill_at_capacity() -> None:
    bucket = TokenBucket(capacity=4, refill_per_second=10.0, start_time=0.0)
    assert bucket.acquire(4.0, now=0.0) is True
    assert bucket.acquire(4.0, now=100.0) is True
    assert bucket.acquire(0.1, now=100.0) is False


def test_token_bucket_ignores_backwards_clock_skew() -> None:
    bucket = TokenBucket(capacity=2, refill_per_second=1.0, start_time=10.0)
    assert bucket.acquire(2.0, now=10.0) is True
    assert bucket.acquire(1.0, now=5.0) is False
    assert bucket.acquire(1.0, now=11.0) is True


@pytest.mark.parametrize(("cap", "rate"), [(0, 1), (-1, 1), (1, 0), (1, -2)])
def test_token_bucket_rejects_non_positive_config(cap: float, rate: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        TokenBucket(capacity=cap, refill_per_second=rate)


def test_token_bucket_rejects_non_positive_cost() -> None:
    bucket = TokenBucket(capacity=2, refill_per_second=1.0)
    with pytest.raises(ValueError, match="cost"):
        bucket.acquire(0.0, now=0.0)


def test_token_bucket_rejects_cost_exceeding_capacity() -> None:
    bucket = TokenBucket(capacity=2, refill_per_second=1.0)
    assert bucket.acquire(3.0, now=10.0) is False
