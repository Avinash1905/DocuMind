"""Streaming access-event anomaly detection for workspace security monitoring."""

from __future__ import annotations

import datetime as dt
from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Sequence

Severity = Literal["low", "medium", "high", "critical"]


@dataclass(frozen=True)
class AccessEvent:
    """Normalized record of a user or service accessing a workspace resource."""

    timestamp: float
    workspace_id: str
    actor_id: str
    action: str
    resource_id: str
    outcome: Literal["allow", "deny"]
    source_ip: str = ""
    bytes_transferred: int = 0


@dataclass(frozen=True)
class AnomalyAlert:
    """Security signal emitted when an event violates behavioral thresholds."""

    rule: str
    severity: Severity
    actor_id: str
    workspace_id: str
    timestamp: float
    description: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectorConfig:
    """Configurable thresholds for access-event anomaly rules."""

    window_seconds: float = 300.0
    max_events_per_window: int = 60
    max_denies_per_window: int = 8
    max_bytes_per_window: int = 100 * 1024 * 1024
    business_hour_start_utc: int = 6
    business_hour_end_utc: int = 22
    flag_off_hours_exports: bool = True
    flag_new_ip: bool = True


@dataclass
class _ActorState:
    events: deque[AccessEvent] = field(default_factory=deque)
    known_ips: set[str] = field(default_factory=set)


class AccessAnomalyDetector:
    """Evaluate incoming ``AccessEvent`` objects against stateful security heuristics."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self._actors: dict[tuple[str, str], _ActorState] = {}

    def _evict_old(self, state: _ActorState, now: float) -> None:
        cutoff = now - self.config.window_seconds
        while state.events and state.events[0].timestamp < cutoff:
            state.events.popleft()

    def seed_known_ip(self, workspace_id: str, actor_id: str, ip_address: str) -> None:
        """Pre-register a trusted source IP to avoid cold-start alerts."""
        state = self._actors.setdefault((workspace_id, actor_id), _ActorState())
        state.known_ips.add(ip_address)

    def inspect(self, event: AccessEvent) -> list[AnomalyAlert]:
        """Record ``event`` and return any triggered anomaly alerts."""
        key = (event.workspace_id, event.actor_id)
        state = self._actors.setdefault(key, _ActorState())
        self._evict_old(state, event.timestamp)
        alerts: list[AnomalyAlert] = []

        if self.config.flag_new_ip and event.source_ip:
            if state.known_ips and event.source_ip not in state.known_ips:
                alerts.append(
                    AnomalyAlert(
                        rule="new_source_ip",
                        severity="medium",
                        actor_id=event.actor_id,
                        workspace_id=event.workspace_id,
                        timestamp=event.timestamp,
                        description=f"Actor accessed workspace from unseen IP {event.source_ip}.",
                        metadata={
                            "source_ip": event.source_ip,
                            "known_count": len(state.known_ips),
                        },
                    )
                )
            state.known_ips.add(event.source_ip)

        state.events.append(event)
        window_count = len(state.events)
        deny_count = sum(1 for item in state.events if item.outcome == "deny")
        total_bytes = sum(max(0, item.bytes_transferred) for item in state.events)

        if window_count > self.config.max_events_per_window:
            alerts.append(
                AnomalyAlert(
                    rule="burst_activity",
                    severity="high",
                    actor_id=event.actor_id,
                    workspace_id=event.workspace_id,
                    timestamp=event.timestamp,
                    description=(
                        f"{window_count} events observed within {int(self.config.window_seconds)}s."
                    ),
                    metadata={"count": window_count, "limit": self.config.max_events_per_window},
                )
            )

        if deny_count >= self.config.max_denies_per_window:
            alerts.append(
                AnomalyAlert(
                    rule="repeated_denials",
                    severity="critical",
                    actor_id=event.actor_id,
                    workspace_id=event.workspace_id,
                    timestamp=event.timestamp,
                    description=(
                        f"{deny_count} denied requests within {int(self.config.window_seconds)}s."
                    ),
                    metadata={"deny_count": deny_count, "limit": self.config.max_denies_per_window},
                )
            )

        if total_bytes > self.config.max_bytes_per_window:
            alerts.append(
                AnomalyAlert(
                    rule="mass_exfiltration",
                    severity="critical",
                    actor_id=event.actor_id,
                    workspace_id=event.workspace_id,
                    timestamp=event.timestamp,
                    description=(
                        f"{total_bytes} bytes transferred within {int(self.config.window_seconds)}s."
                    ),
                    metadata={"bytes": total_bytes, "limit": self.config.max_bytes_per_window},
                )
            )

        if self.config.flag_off_hours_exports and (
            "export" in event.action or "download" in event.action
        ):
            hour = dt.datetime.fromtimestamp(event.timestamp, tz=dt.timezone.utc).hour
            if not (self.config.business_hour_start_utc <= hour < self.config.business_hour_end_utc):
                alerts.append(
                    AnomalyAlert(
                        rule="off_hours_export",
                        severity="medium",
                        actor_id=event.actor_id,
                        workspace_id=event.workspace_id,
                        timestamp=event.timestamp,
                        description=f"Sensitive '{event.action}' occurred at {hour:02d}:00 UTC.",
                        metadata={"hour_utc": hour, "action": event.action},
                    )
                )

        return alerts

    def inspect_batch(self, events: Sequence[AccessEvent]) -> list[AnomalyAlert]:
        """Inspect a chronological stream of events and collect all emitted alerts."""
        all_alerts: list[AnomalyAlert] = []
        for event in sorted(events, key=lambda e: e.timestamp):
            all_alerts.extend(self.inspect(event))
        return all_alerts

    def actor_risk_score(self, workspace_id: str, actor_id: str, alerts: Sequence[AnomalyAlert]) -> float:
        """Compute a bounded ``[0.0, 1.0]`` risk score from an actor's alerts."""
        weights: dict[Severity, float] = {
            "low": 0.1,
            "medium": 0.25,
            "high": 0.5,
            "critical": 0.75,
        }
        total = sum(
            weights[a.severity]
            for a in alerts
            if a.workspace_id == workspace_id and a.actor_id == actor_id
        )
        return round(min(1.0, total), 4)
