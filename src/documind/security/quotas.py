"""Workspace resource quotas, token-bucket, and sliding-window rate limiters."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable


class QuotaExceededError(RuntimeError):
    """Raised when a workspace operation would breach an assigned quota."""


@dataclass(frozen=True)
class WorkspaceQuota:
    """Resource limits enforced for a single workspace tenant."""

    workspace_id: str
    max_documents: int = 10_000
    max_storage_bytes: int = 5 * 1024 * 1024 * 1024
    max_queries_per_day: int = 5_000


@dataclass
class QuotaUsage:
    """Mutable usage counters for a workspace."""

    documents: int = 0
    storage_bytes: int = 0
    queries_today: int = 0
    day_bucket: int = 0


@dataclass(frozen=True)
class QuotaSnapshot:
    """Immutable view of workspace usage relative to its limits."""

    workspace_id: str
    documents_used: int
    documents_limit: int
    storage_bytes_used: int
    storage_bytes_limit: int
    queries_used: int
    queries_limit: int

    @property
    def storage_utilization(self) -> float:
        """Storage consumed as a ratio in ``[0.0, inf)``."""
        return self.storage_bytes_used / max(1, self.storage_bytes_limit)


class QuotaManager:
    """Track and enforce document, storage, and daily query quotas per workspace."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._quotas: dict[str, WorkspaceQuota] = {}
        self._usage: dict[str, QuotaUsage] = {}
        self._clock = clock
        self._lock = threading.Lock()

    def set_quota(self, quota: WorkspaceQuota) -> None:
        """Configure or update limits for a workspace."""
        with self._lock:
            self._quotas[quota.workspace_id] = quota

    def _current_day(self) -> int:
        return int(self._clock() // 86400)

    def _get_or_init(self, workspace_id: str) -> tuple[WorkspaceQuota, QuotaUsage]:
        quota = self._quotas.get(workspace_id) or WorkspaceQuota(workspace_id=workspace_id)
        usage = self._usage.get(workspace_id)
        day = self._current_day()
        if usage is None:
            usage = QuotaUsage(day_bucket=day)
            self._usage[workspace_id] = usage
        elif usage.day_bucket != day:
            usage.queries_today = 0
            usage.day_bucket = day
        return quota, usage

    def consume_document(self, workspace_id: str, size_bytes: int, *, count: int = 1) -> None:
        """Reserve document count and storage bytes, raising if limits would be exceeded."""
        if size_bytes < 0 or count < 0:
            raise ValueError("size_bytes and count must be non-negative")
        with self._lock:
            quota, usage = self._get_or_init(workspace_id)
            if usage.documents + count > quota.max_documents:
                raise QuotaExceededError(
                    f"Document quota exceeded for '{workspace_id}' "
                    f"({usage.documents + count} > {quota.max_documents})"
                )
            if usage.storage_bytes + size_bytes > quota.max_storage_bytes:
                raise QuotaExceededError(
                    f"Storage quota exceeded for '{workspace_id}' "
                    f"({usage.storage_bytes + size_bytes} > {quota.max_storage_bytes})"
                )
            usage.documents += count
            usage.storage_bytes += size_bytes

    def release_document(self, workspace_id: str, size_bytes: int, *, count: int = 1) -> None:
        """Return freed document slots and storage bytes back to workspace capacity."""
        with self._lock:
            _, usage = self._get_or_init(workspace_id)
            usage.documents = max(0, usage.documents - max(0, count))
            usage.storage_bytes = max(0, usage.storage_bytes - max(0, size_bytes))

    def consume_query(self, workspace_id: str, *, count: int = 1) -> None:
        """Charge one or more queries against the workspace's daily budget."""
        with self._lock:
            quota, usage = self._get_or_init(workspace_id)
            if usage.queries_today + count > quota.max_queries_per_day:
                raise QuotaExceededError(
                    f"Daily query quota exceeded for '{workspace_id}' "
                    f"({usage.queries_today + count} > {quota.max_queries_per_day})"
                )
            usage.queries_today += count

    def snapshot(self, workspace_id: str) -> QuotaSnapshot:
        """Return a read-only usage snapshot for ``workspace_id``."""
        with self._lock:
            quota, usage = self._get_or_init(workspace_id)
            return QuotaSnapshot(
                workspace_id=workspace_id,
                documents_used=usage.documents,
                documents_limit=quota.max_documents,
                storage_bytes_used=usage.storage_bytes,
                storage_bytes_limit=quota.max_storage_bytes,
                queries_used=usage.queries_today,
                queries_limit=quota.max_queries_per_day,
            )


@dataclass(frozen=True)
class RateLimitDecision:
    """Decision returned by rate limiter checks."""

    allowed: bool
    remaining: float
    retry_after_seconds: float


class TokenBucketRateLimiter:
    """Per-key token-bucket rate limiter supporting controlled burst capacity."""

    def __init__(
        self,
        *,
        rate_per_second: float,
        capacity: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_second <= 0 or capacity <= 0:
            raise ValueError("rate_per_second and capacity must be positive")
        self.rate = rate_per_second
        self.capacity = capacity
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, *, cost: float = 1.0) -> RateLimitDecision:
        """Attempt to consume ``cost`` tokens for ``key``."""
        if cost <= 0:
            raise ValueError("cost must be positive")
        now = self._clock()
        with self._lock:
            tokens, last_ts = self._buckets.get(key, (self.capacity, now))
            elapsed = max(0.0, now - last_ts)
            tokens = min(self.capacity, tokens + elapsed * self.rate)
            if tokens >= cost:
                tokens -= cost
                self._buckets[key] = (tokens, now)
                return RateLimitDecision(True, round(tokens, 3), 0.0)
            deficit = cost - tokens
            retry_after = deficit / self.rate
            self._buckets[key] = (tokens, now)
            return RateLimitDecision(False, round(tokens, 3), round(retry_after, 3))


class SlidingWindowRateLimiter:
    """Exact sliding-window request limiter per key."""

    def __init__(
        self,
        *,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> RateLimitDecision:
        """Check and record an incoming request for ``key``."""
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) < self.max_requests:
                bucket.append(now)
                return RateLimitDecision(True, float(self.max_requests - len(bucket)), 0.0)
            retry_after = max(0.0, bucket[0] + self.window_seconds - now)
            return RateLimitDecision(False, 0.0, round(retry_after, 3))
