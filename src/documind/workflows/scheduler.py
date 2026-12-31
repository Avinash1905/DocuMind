"""5-field cron scheduler and SLA breach monitoring for workflow jobs."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Callable, Literal


def _parse_cron_field(expr: str, minimum: int, maximum: int) -> frozenset[int]:
    values: set[int] = set()
    for part in expr.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty cron segment in '{expr}'")
        step = 1
        if "/" in token:
            token, step_raw = token.split("/", 1)
            step = int(step_raw)
            if step <= 0:
                raise ValueError(f"Cron step must be positive in '{expr}'")
        if token == "*":
            start, end = minimum, maximum
        elif "-" in token:
            start_raw, end_raw = token.split("-", 1)
            start, end = int(start_raw), int(end_raw)
        else:
            start = end = int(token)
        if start < minimum or end > maximum or start > end:
            raise ValueError(f"Cron value out of range [{minimum}, {maximum}]: '{part}'")
        values.update(range(start, end + 1, step))
    return frozenset(values)


@dataclass(frozen=True)
class CronExpression:
    """Parsed 5-field UTC cron schedule (minute hour dom month dow)."""

    raw: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]

    @classmethod
    def parse(cls, expression: str) -> CronExpression:
        """Parse a standard 5-field cron string."""
        fields = expression.strip().split()
        if len(fields) != 5:
            raise ValueError(f"Cron expression must have 5 fields, got {len(fields)}: '{expression}'")
        return cls(
            raw=expression.strip(),
            minutes=_parse_cron_field(fields[0], 0, 59),
            hours=_parse_cron_field(fields[1], 0, 23),
            days_of_month=_parse_cron_field(fields[2], 1, 31),
            months=_parse_cron_field(fields[3], 1, 12),
            days_of_week=_parse_cron_field(fields[4], 0, 6),
        )

    def matches(self, when: dt.datetime) -> bool:
        """Return True if UTC datetime ``when`` satisfies this cron schedule."""
        utc = when.astimezone(dt.timezone.utc) if when.tzinfo else when.replace(tzinfo=dt.timezone.utc)
        # Convert Python Monday=0..Sunday=6 to cron Sunday=0..Saturday=6.
        cron_dow = (utc.weekday() + 1) % 7
        return (
            utc.minute in self.minutes
            and utc.hour in self.hours
            and utc.day in self.days_of_month
            and utc.month in self.months
            and cron_dow in self.days_of_week
        )

    def next_after(self, after: dt.datetime, *, max_search_minutes: int = 366 * 24 * 60) -> dt.datetime:
        """Compute the earliest UTC minute strictly after ``after`` that matches."""
        base = after.astimezone(dt.timezone.utc) if after.tzinfo else after.replace(tzinfo=dt.timezone.utc)
        candidate = base.replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
        for _ in range(max_search_minutes):
            if candidate.month not in self.months:
                if candidate.month == 12:
                    candidate = candidate.replace(year=candidate.year + 1, month=1, day=1, hour=0, minute=0)
                else:
                    candidate = candidate.replace(month=candidate.month + 1, day=1, hour=0, minute=0)
                continue
            if self.matches(candidate):
                return candidate
            candidate += dt.timedelta(minutes=1)
        raise RuntimeError(f"Could not find next occurrence for cron '{self.raw}'")


@dataclass
class ScheduledJob:
    """Registered recurring job controlled by ``CronScheduler``."""

    job_id: str
    schedule: CronExpression
    callback: Callable[[dt.datetime], None]
    last_run_at: dt.datetime | None = None
    enabled: bool = True


class CronScheduler:
    """Evaluate due cron jobs against explicit or real UTC timestamps."""

    def __init__(self) -> None:
        self._jobs: dict[str, ScheduledJob] = {}

    def register(
        self,
        job_id: str,
        cron_expr: str,
        callback: Callable[[dt.datetime], None],
        *,
        enabled: bool = True,
    ) -> ScheduledJob:
        """Add or replace a recurring job definition."""
        job = ScheduledJob(
            job_id=job_id,
            schedule=CronExpression.parse(cron_expr),
            callback=callback,
            enabled=enabled,
        )
        self._jobs[job_id] = job
        return job

    def set_enabled(self, job_id: str, enabled: bool) -> bool:
        """Enable or pause a scheduled job."""
        job = self._jobs.get(job_id)
        if job is None:
            return False
        job.enabled = enabled
        return True

    def tick(self, now: dt.datetime) -> list[str]:
        """Run all enabled jobs matching the minute of ``now`` (at most once per minute)."""
        utc = now.astimezone(dt.timezone.utc) if now.tzinfo else now.replace(tzinfo=dt.timezone.utc)
        minute_mark = utc.replace(second=0, microsecond=0)
        triggered: list[str] = []
        for job_id in sorted(self._jobs):
            job = self._jobs[job_id]
            if not job.enabled or not job.schedule.matches(minute_mark):
                continue
            if job.last_run_at == minute_mark:
                continue
            job.last_run_at = minute_mark
            job.callback(minute_mark)
            triggered.append(job_id)
        return triggered


SLAStatus = Literal["ok", "warning", "breached"]


@dataclass
class SLARecord:
    """Tracked execution subject to a maximum allowed completion latency."""

    run_id: str
    workflow_name: str
    started_at: float
    target_seconds: float
    warning_ratio: float = 0.8
    completed_at: float | None = None


@dataclass(frozen=True)
class SLAAlert:
    """Alert emitted when a workflow run approaches or breaches its SLA target."""

    run_id: str
    workflow_name: str
    status: SLAStatus
    elapsed_seconds: float
    target_seconds: float


class SLAWatcher:
    """Monitor active and completed workflow runs against latency SLA targets."""

    def __init__(self) -> None:
        self._records: dict[str, SLARecord] = {}

    def start(
        self,
        run_id: str,
        workflow_name: str,
        *,
        started_at: float,
        target_seconds: float,
        warning_ratio: float = 0.8,
    ) -> SLARecord:
        """Begin tracking SLA compliance for a workflow run."""
        if target_seconds <= 0:
            raise ValueError("target_seconds must be positive")
        rec = SLARecord(
            run_id=run_id,
            workflow_name=workflow_name,
            started_at=started_at,
            target_seconds=target_seconds,
            warning_ratio=warning_ratio,
        )
        self._records[run_id] = rec
        return rec

    def complete(self, run_id: str, *, completed_at: float) -> SLAAlert | None:
        """Mark a run finished and return its final SLA alert if warned or breached."""
        rec = self._records.get(run_id)
        if rec is None:
            return None
        rec.completed_at = completed_at
        alert = self._evaluate(rec, completed_at)
        return alert if alert.status != "ok" else None

    def _evaluate(self, rec: SLARecord, now: float) -> SLAAlert:
        end = rec.completed_at if rec.completed_at is not None else now
        elapsed = max(0.0, end - rec.started_at)
        if elapsed > rec.target_seconds:
            status: SLAStatus = "breached"
        elif elapsed >= rec.target_seconds * rec.warning_ratio:
            status = "warning"
        else:
            status = "ok"
        return SLAAlert(
            run_id=rec.run_id,
            workflow_name=rec.workflow_name,
            status=status,
            elapsed_seconds=round(elapsed, 3),
            target_seconds=rec.target_seconds,
        )

    def check(self, now: float) -> list[SLAAlert]:
        """Inspect all incomplete runs and return any warning or breach alerts."""
        alerts: list[SLAAlert] = []
        for rec in self._records.values():
            if rec.completed_at is not None:
                continue
            alert = self._evaluate(rec, now)
            if alert.status != "ok":
                alerts.append(alert)
        return sorted(alerts, key=lambda a: (0 if a.status == "breached" else 1, -a.elapsed_seconds))
