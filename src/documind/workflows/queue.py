"""Priority job queue with visibility leases, retries, and dead-letter store."""

from __future__ import annotations

import heapq
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    """Unit of asynchronous work managed by ``JobQueue``."""

    job_id: str
    job_type: str
    payload: dict[str, Any]
    priority: int = 50
    max_attempts: int = 3
    attempts: int = 0
    available_at: float = 0.0
    created_at: float = 0.0
    leased_until: float | None = None
    last_error: str | None = None


@dataclass(frozen=True)
class DeadLetterEntry:
    """Failed job archived after exhausting retry attempts."""

    job_id: str
    job_type: str
    payload: dict[str, Any]
    attempts: int
    last_error: str
    dead_lettered_at: float
    metadata: dict[str, Any] = field(default_factory=dict)


class DeadLetterStore:
    """Store permanently failed jobs for inspection, purging, or replay."""

    def __init__(self) -> None:
        self._entries: dict[str, DeadLetterEntry] = {}

    def put(self, job: Job, *, timestamp: float, error: str) -> DeadLetterEntry:
        """Archive a failed job into the dead-letter store."""
        entry = DeadLetterEntry(
            job_id=job.job_id,
            job_type=job.job_type,
            payload=dict(job.payload),
            attempts=job.attempts,
            last_error=error,
            dead_lettered_at=timestamp,
        )
        self._entries[job.job_id] = entry
        return entry

    def get(self, job_id: str) -> DeadLetterEntry | None:
        """Retrieve a dead-letter entry by ID."""
        return self._entries.get(job_id)

    def pop(self, job_id: str) -> DeadLetterEntry | None:
        """Remove and return a dead-letter entry by ID."""
        return self._entries.pop(job_id, None)

    def list_all(self) -> list[DeadLetterEntry]:
        """Return all archived dead-letter entries ordered by failure timestamp."""
        return sorted(self._entries.values(), key=lambda e: (e.dead_lettered_at, e.job_id))

    def purge(self) -> int:
        """Remove all dead-letter entries and return how many were cleared."""
        count = len(self._entries)
        self._entries.clear()
        return count

    def __len__(self) -> int:
        return len(self._entries)


class JobQueue:
    """Thread-safe priority queue supporting leases, retries, and dead-lettering."""

    def __init__(
        self,
        *,
        visibility_timeout: float = 30.0,
        base_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 60.0,
        clock: Callable[[], float] = time.time,
        dlq: DeadLetterStore | None = None,
    ) -> None:
        self.visibility_timeout = max(0.1, visibility_timeout)
        self.base_backoff_seconds = max(0.0, base_backoff_seconds)
        self.max_backoff_seconds = max(self.base_backoff_seconds, max_backoff_seconds)
        self._clock = clock
        self.dlq = dlq or DeadLetterStore()
        self._heap: list[tuple[float, int, int, str]] = []
        self._pending: dict[str, Job] = {}
        self._in_flight: dict[str, Job] = {}
        self._completed: set[str] = set()
        self._seq = 0
        self._lock = threading.Lock()

    def _schedule(self, job: Job) -> None:
        self._seq += 1
        self._pending[job.job_id] = job
        heapq.heappush(self._heap, (job.available_at, job.priority, self._seq, job.job_id))

    def enqueue(
        self,
        job_type: str,
        payload: dict[str, Any],
        *,
        priority: int = 50,
        max_attempts: int = 3,
        delay_seconds: float = 0.0,
        job_id: str | None = None,
    ) -> Job:
        """Submit a new job to the queue (lower priority value runs sooner)."""
        now = self._clock()
        job = Job(
            job_id=job_id or uuid.uuid4().hex,
            job_type=job_type,
            payload=dict(payload),
            priority=priority,
            max_attempts=max(1, max_attempts),
            available_at=now + max(0.0, delay_seconds),
            created_at=now,
        )
        with self._lock:
            self._schedule(job)
        return job

    def _reclaim_expired_leases(self, now: float) -> None:
        expired = [
            job for job in self._in_flight.values() if job.leased_until is not None and now >= job.leased_until
        ]
        for job in expired:
            del self._in_flight[job.job_id]
            job.leased_until = None
            if job.attempts >= job.max_attempts:
                self.dlq.put(job, timestamp=now, error=job.last_error or "Lease expired")
            else:
                job.available_at = now
                self._schedule(job)

    def dequeue(self) -> Job | None:
        """Lease the highest-priority ready job, or return None if none are due."""
        now = self._clock()
        with self._lock:
            self._reclaim_expired_leases(now)
            deferred: list[tuple[float, int, int, str]] = []
            selected: Job | None = None

            while self._heap:
                item = heapq.heappop(self._heap)
                avail, _, _, jid = item
                job = self._pending.get(jid)
                if job is None:
                    continue
                if avail > now:
                    deferred.append(item)
                    break
                del self._pending[jid]
                selected = job
                break

            for item in deferred:
                heapq.heappush(self._heap, item)

            if selected is None:
                return None
            selected.attempts += 1
            selected.leased_until = now + self.visibility_timeout
            self._in_flight[selected.job_id] = selected
            return selected

    def ack(self, job_id: str) -> bool:
        """Acknowledge successful completion of an in-flight job."""
        with self._lock:
            job = self._in_flight.pop(job_id, None)
            if job is None:
                return False
            job.leased_until = None
            self._completed.add(job_id)
            return True

    def nack(self, job_id: str, error: str) -> str:
        """Record a failure and either reschedule with backoff or move to DLQ."""
        now = self._clock()
        with self._lock:
            job = self._in_flight.pop(job_id, None)
            if job is None:
                return "missing"
            job.leased_until = None
            job.last_error = error
            if job.attempts >= job.max_attempts:
                self.dlq.put(job, timestamp=now, error=error)
                return "dead_lettered"
            delay = min(
                self.max_backoff_seconds,
                self.base_backoff_seconds * (2 ** max(0, job.attempts - 1)),
            )
            job.available_at = now + delay
            self._schedule(job)
            return "retried"

    def requeue_from_dlq(self, job_id: str, *, max_attempts: int | None = None) -> Job | None:
        """Replay an archived dead-letter job back onto the active queue."""
        with self._lock:
            entry = self.dlq.pop(job_id)
            if entry is None:
                return None
            now = self._clock()
            job = Job(
                job_id=entry.job_id,
                job_type=entry.job_type,
                payload=dict(entry.payload),
                max_attempts=max(1, max_attempts if max_attempts is not None else 3),
                attempts=0,
                available_at=now,
                created_at=now,
            )
            self._schedule(job)
            return job

    def stats(self) -> dict[str, int]:
        """Return counts of pending, in-flight, completed, and dead-letter jobs."""
        with self._lock:
            return {
                "pending": len(self._pending),
                "in_flight": len(self._in_flight),
                "completed": len(self._completed),
                "dead_letter": len(self.dlq),
            }
