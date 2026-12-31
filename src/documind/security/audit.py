"""Tamper-evident hash-chained audit log with verification and JSONL export."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEvent:
    """Single immutable audit entry linked to its predecessor via SHA-256."""

    sequence: int
    timestamp: float
    workspace_id: str
    actor_id: str
    action: str
    resource_id: str
    outcome: str
    prev_hash: str
    entry_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the event to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AuditVerificationResult:
    """Outcome of verifying an entire audit log hash chain."""

    valid: bool
    checked_count: int
    broken_at_sequence: int | None = None
    reason: str = ""


def _compute_entry_hash(
    *,
    sequence: int,
    timestamp: float,
    workspace_id: str,
    actor_id: str,
    action: str,
    resource_id: str,
    outcome: str,
    prev_hash: str,
    metadata: Mapping[str, Any],
) -> str:
    payload = {
        "sequence": sequence,
        "timestamp": round(timestamp, 6),
        "workspace_id": workspace_id,
        "actor_id": actor_id,
        "action": action,
        "resource_id": resource_id,
        "outcome": outcome,
        "prev_hash": prev_hash,
        "metadata": dict(metadata),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class AuditLog:
    """Append-only SHA-256 hash-chained audit trail for workspace operations."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._events: list[AuditEvent] = []
        self._clock = clock

    @property
    def head_hash(self) -> str:
        """Hash of the latest entry, or the genesis hash if empty."""
        return self._events[-1].entry_hash if self._events else GENESIS_HASH

    def __len__(self) -> int:
        return len(self._events)

    def append(
        self,
        *,
        workspace_id: str,
        actor_id: str,
        action: str,
        resource_id: str,
        outcome: str = "allow",
        metadata: Mapping[str, Any] | None = None,
    ) -> AuditEvent:
        """Record a new audit event chained onto the current head hash."""
        seq = len(self._events) + 1
        ts = round(self._clock(), 6)
        meta = dict(metadata or {})
        prev_hash = self.head_hash
        entry_hash = _compute_entry_hash(
            sequence=seq,
            timestamp=ts,
            workspace_id=workspace_id,
            actor_id=actor_id,
            action=action,
            resource_id=resource_id,
            outcome=outcome,
            prev_hash=prev_hash,
            metadata=meta,
        )
        event = AuditEvent(
            sequence=seq,
            timestamp=ts,
            workspace_id=workspace_id,
            actor_id=actor_id,
            action=action,
            resource_id=resource_id,
            outcome=outcome,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            metadata=meta,
        )
        self._events.append(event)
        return event

    def events(self) -> tuple[AuditEvent, ...]:
        """Return an immutable snapshot of all logged events."""
        return tuple(self._events)

    def query(
        self,
        *,
        workspace_id: str | None = None,
        actor_id: str | None = None,
        action: str | None = None,
        outcome: str | None = None,
        since: float | None = None,
        until: float | None = None,
    ) -> list[AuditEvent]:
        """Filter logged events by workspace, actor, action, outcome, or time window."""
        results: list[AuditEvent] = []
        for event in self._events:
            if workspace_id is not None and event.workspace_id != workspace_id:
                continue
            if actor_id is not None and event.actor_id != actor_id:
                continue
            if action is not None and event.action != action:
                continue
            if outcome is not None and event.outcome != outcome:
                continue
            if since is not None and event.timestamp < since:
                continue
            if until is not None and event.timestamp > until:
                continue
            results.append(event)
        return results

    def verify_integrity(self) -> AuditVerificationResult:
        """Recompute every entry hash and confirm uninterrupted linkage."""
        expected_prev = GENESIS_HASH
        for idx, event in enumerate(self._events, start=1):
            if event.sequence != idx:
                return AuditVerificationResult(
                    False, idx, event.sequence, f"Sequence gap: expected {idx}, found {event.sequence}"
                )
            if event.prev_hash != expected_prev:
                return AuditVerificationResult(
                    False, idx, event.sequence, "Previous hash link mismatch"
                )
            recomputed = _compute_entry_hash(
                sequence=event.sequence,
                timestamp=event.timestamp,
                workspace_id=event.workspace_id,
                actor_id=event.actor_id,
                action=event.action,
                resource_id=event.resource_id,
                outcome=event.outcome,
                prev_hash=event.prev_hash,
                metadata=event.metadata,
            )
            if event.entry_hash != recomputed:
                return AuditVerificationResult(
                    False, idx, event.sequence, "Entry hash tamper detected"
                )
            expected_prev = event.entry_hash
        return AuditVerificationResult(True, len(self._events), None, "Chain verified")

    def export_jsonl(self) -> str:
        """Serialize all events as newline-delimited JSON."""
        return "\n".join(json.dumps(e.to_dict(), sort_keys=True) for e in self._events)

    @classmethod
    def from_jsonl(cls, raw: str) -> AuditLog:
        """Deserialize an audit log from JSONL without rewriting entry hashes."""
        log = cls()
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            data = json.loads(stripped)
            log._events.append(
                AuditEvent(
                    sequence=int(data["sequence"]),
                    timestamp=float(data["timestamp"]),
                    workspace_id=str(data["workspace_id"]),
                    actor_id=str(data["actor_id"]),
                    action=str(data["action"]),
                    resource_id=str(data["resource_id"]),
                    outcome=str(data["outcome"]),
                    prev_hash=str(data["prev_hash"]),
                    entry_hash=str(data["entry_hash"]),
                    metadata=dict(data.get("metadata", {})),
                )
            )
        return log
