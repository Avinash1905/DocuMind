"""Retry with exponential backoff, circuit breaker, rate limiter, and bulkhead."""

from __future__ import annotations

import functools
import random
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Iterator, ParamSpec, TypeVar

from documind.core.exceptions import (
    CircuitOpenError,
    RateLimitExceededError,
    RetryExhaustedError,
    is_retryable_error,
)

P = ParamSpec("P")
R = TypeVar("R")


@dataclass(frozen=True)
class RetryPolicy:
    """Configuration governing retry attempts and exponential backoff delays."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 10.0
    exponential_base: float = 2.0
    jitter: float = 0.2
    retry_if: Callable[[BaseException], bool] = is_retryable_error

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be >= 0")
        if not 0.0 <= self.jitter <= 1.0:
            raise ValueError("jitter must be within [0.0, 1.0]")


def compute_backoff(attempt: int, policy: RetryPolicy, *, rng: random.Random | None = None) -> float:
    """Compute bounded exponential backoff delay with symmetric jitter."""
    exponent = max(0, attempt - 1)
    raw = min(policy.max_delay_seconds, policy.base_delay_seconds * (policy.exponential_base ** exponent))
    if policy.jitter == 0.0 or raw == 0.0:
        return raw
    generator = rng or random
    factor = 1.0 + generator.uniform(-policy.jitter, policy.jitter)
    return max(0.0, min(policy.max_delay_seconds, raw * factor))


def retry_call(
    func: Callable[[], R],
    policy: RetryPolicy | None = None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
) -> R:
    """Execute a zero-argument callable with retries according to policy."""
    cfg = policy or RetryPolicy()
    last_error: BaseException | None = None
    for attempt in range(1, cfg.max_attempts + 1):
        try:
            return func()
        except BaseException as exc:
            last_error = exc
            if attempt >= cfg.max_attempts or not cfg.retry_if(exc):
                if attempt >= cfg.max_attempts and cfg.retry_if(exc):
                    raise RetryExhaustedError(
                        f"Operation failed after {cfg.max_attempts} attempts",
                        details={"attempts": cfg.max_attempts},
                        cause=exc,
                    ) from exc
                raise
            delay = compute_backoff(attempt, cfg)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            if delay > 0:
                sleep_fn(delay)
    raise RetryExhaustedError("Retry loop exited unexpectedly", cause=last_error)


def retry(
    policy: RetryPolicy | None = None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator applying retry_call to a function."""
    cfg = policy or RetryPolicy()

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            return retry_call(lambda: func(*args, **kwargs), cfg, sleep_fn=sleep_fn)

        return wrapper

    return decorator


class CircuitState(str, Enum):
    """Finite states of a CircuitBreaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class CircuitBreakerConfig:
    """Thresholds controlling circuit-breaker state transitions."""

    failure_threshold: int = 5
    recovery_timeout_seconds: float = 30.0
    half_open_max_calls: int = 1
    success_threshold: int = 1


class CircuitBreaker:
    """Thread-safe circuit breaker protecting calls to unreliable dependencies."""

    def __init__(
        self,
        name: str,
        config: CircuitBreakerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = 0

    @property
    def state(self) -> CircuitState:
        """Return the current circuit state after checking recovery timeout."""
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state

    def _maybe_transition_to_half_open(self) -> None:
        if self._state == CircuitState.OPEN and self._opened_at is not None:
            if self._clock() - self._opened_at >= self.config.recovery_timeout_seconds:
                self._state = CircuitState.HALF_OPEN
                self._success_count = 0
                self._half_open_in_flight = 0

    def _before_call(self) -> bool:
        with self._lock:
            self._maybe_transition_to_half_open()
            if self._state == CircuitState.OPEN:
                raise CircuitOpenError(
                    f"Circuit breaker '{self.name}' is open",
                    details={"breaker": self.name, "failure_count": self._failure_count},
                )
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_in_flight >= self.config.half_open_max_calls:
                    raise CircuitOpenError(
                        f"Circuit breaker '{self.name}' is half-open and saturated",
                        details={"breaker": self.name},
                    )
                self._half_open_in_flight += 1
                return True
            return False

    def _on_success(self, is_probe: bool) -> None:
        with self._lock:
            if is_probe:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._success_count += 1
                if self._success_count >= self.config.success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    self._success_count = 0
                    self._opened_at = None
            else:
                self._failure_count = 0

    def _on_failure(self, is_probe: bool) -> None:
        with self._lock:
            if is_probe:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._success_count = 0
            else:
                self._failure_count += 1
                if self._failure_count >= self.config.failure_threshold:
                    self._state = CircuitState.OPEN
                    self._opened_at = self._clock()

    def call(self, func: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        """Invoke func guarded by the circuit breaker."""
        is_probe = self._before_call()
        try:
            result = func(*args, **kwargs)
        except BaseException:
            self._on_failure(is_probe)
            raise
        else:
            self._on_success(is_probe)
            return result

    def reset(self) -> None:
        """Manually close and reset failure counters."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._success_count = 0
            self._opened_at = None
            self._half_open_in_flight = 0


class RateLimiter:
    """Thread-safe token-bucket rate limiter."""

    def __init__(
        self,
        rate_per_second: float,
        burst: int,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_second <= 0 or burst < 1:
            raise ValueError("rate_per_second must be > 0 and burst >= 1")
        self.rate = rate_per_second
        self.burst = float(burst)
        self._clock = clock
        self._lock = threading.Lock()
        self._tokens = float(burst)
        self._last_refill = clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
        self._last_refill = now

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """Attempt to consume tokens without blocking."""
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def acquire(self, tokens: float = 1.0, *, timeout_seconds: float = 0.0) -> None:
        """Consume tokens or raise RateLimitExceededError when exhausted."""
        deadline = self._clock() + timeout_seconds
        while True:
            if self.try_acquire(tokens):
                return
            if self._clock() >= deadline:
                raise RateLimitExceededError(
                    "Rate limit exceeded",
                    details={"rate_per_second": self.rate, "burst": int(self.burst)},
                )
            time.sleep(min(0.05, max(0.001, tokens / self.rate)))


class Bulkhead:
    """Concurrency limiter backed by a bounded semaphore."""

    def __init__(self, max_concurrent: int, *, acquire_timeout: float = 0.0) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self.max_concurrent = max_concurrent
        self.acquire_timeout = acquire_timeout
        self._semaphore = threading.BoundedSemaphore(max_concurrent)

    @contextmanager
    def guard(self) -> Iterator[None]:
        """Acquire a concurrency slot or raise RateLimitExceededError."""
        acquired = self._semaphore.acquire(timeout=self.acquire_timeout)
        if not acquired:
            raise RateLimitExceededError(
                "Bulkhead concurrency limit reached",
                details={"max_concurrent": self.max_concurrent},
            )
        try:
            yield
        finally:
            self._semaphore.release()
