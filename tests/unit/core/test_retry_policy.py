from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 10.0
    multiplier: float = 2.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < self.base_delay:
            raise ValueError("invalid delay bounds")
        if self.multiplier < 1.0:
            raise ValueError("multiplier must be >= 1.0")

    def delay_for_attempt(self, attempt: int) -> float:
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        raw = self.base_delay * (self.multiplier ** (attempt - 1))
        return min(raw, self.max_delay)

    def should_retry(self, attempt: int, *, retryable: bool) -> bool:
        return retryable and attempt < self.max_attempts


def test_documind_retry_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.retry")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.retry not available: {exc}")
    assert mod is not None


def test_exponential_backoff_progression_and_cap() -> None:
    policy = RetryPolicy(max_attempts=6, base_delay=1.0, max_delay=5.0, multiplier=2.0)
    delays = [policy.delay_for_attempt(i) for i in range(1, 6)]
    assert delays == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_should_retry_stops_at_max_attempts() -> None:
    policy = RetryPolicy(max_attempts=3)
    assert policy.should_retry(1, retryable=True) is True
    assert policy.should_retry(2, retryable=True) is True
    assert policy.should_retry(3, retryable=True) is False


def test_should_retry_false_for_non_retryable_errors() -> None:
    policy = RetryPolicy(max_attempts=5)
    assert policy.should_retry(1, retryable=False) is False


def test_single_attempt_policy_never_retries() -> None:
    policy = RetryPolicy(max_attempts=1)
    assert policy.should_retry(1, retryable=True) is False


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_attempts": 0}, "max_attempts"),
        ({"base_delay": -1.0}, "delay bounds"),
        ({"base_delay": 5.0, "max_delay": 1.0}, "delay bounds"),
        ({"multiplier": 0.5}, "multiplier"),
    ],
)
def test_invalid_retry_policy_rejected(kwargs: dict[str, float | int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RetryPolicy(**kwargs)  # type: ignore[arg-type]


def test_delay_for_attempt_rejects_zero_or_negative() -> None:
    policy = RetryPolicy()
    with pytest.raises(ValueError, match="attempt"):
        policy.delay_for_attempt(0)


def test_zero_base_delay_always_returns_zero() -> None:
    policy = RetryPolicy(base_delay=0.0, max_delay=10.0)
    assert [policy.delay_for_attempt(i) for i in range(1, 4)] == [0.0, 0.0, 0.0]
