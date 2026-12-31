"""Retention policies, legal holds, and GDPR export/erasure workflows."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Literal, Sequence

Disposition = Literal["retain", "archive", "delete", "hold_protected"]


@dataclass(frozen=True)
class RetentionPolicy:
    """Lifecycle duration thresholds applied to a document classification."""

    policy_id: str
    classification: str
    archive_after_days: int | None
    delete_after_days: int
    description: str = ""

    def __post_init__(self) -> None:
        if self.delete_after_days <= 0:
            raise ValueError("delete_after_days must be positive")
        if self.archive_after_days is not None and self.archive_after_days >= self.delete_after_days:
            raise ValueError("archive_after_days must be less than delete_after_days")


@dataclass(frozen=True)
class ManagedRecord:
    """Document or user-data artifact tracked for retention and GDPR requests."""

    record_id: str
    workspace_id: str
    owner_id: str
    classification: str
    created_at: float
    payload: dict[str, object] = field(default_factory=dict)
    archived: bool = False


@dataclass(frozen=True)
class LegalHold:
    """Active or released legal hold overriding automated retention disposal."""

    hold_id: str
    workspace_id: str
    reason: str
    created_by: str
    created_at: float
    record_ids: frozenset[str] = field(default_factory=frozenset)
    owner_ids: frozenset[str] = field(default_factory=frozenset)
    active: bool = True

    def covers(self, record: ManagedRecord) -> bool:
        """Return True when this hold applies to ``record``."""
        if not self.active or self.workspace_id != record.workspace_id:
            return False
        if not self.record_ids and not self.owner_ids:
            return True
        return record.record_id in self.record_ids or record.owner_id in self.owner_ids


@dataclass(frozen=True)
class RetentionDecision:
    """Planned disposal action for one managed record."""

    record_id: str
    policy_id: str
    age_days: float
    action: Disposition
    blocking_hold_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class GDPRExportBundle:
    """Portable archive of records belonging to a single data subject."""

    subject_id: str
    workspace_id: str
    exported_at: float
    record_count: int
    records: tuple[dict[str, object], ...]
    active_hold_ids: tuple[str, ...]

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the GDPR export bundle to JSON."""
        return json.dumps(asdict(self), indent=indent, sort_keys=True)


@dataclass(frozen=True)
class ErasurePlan:
    """Summary of records eligible for GDPR erasure versus hold-protected."""

    subject_id: str
    workspace_id: str
    erasable_ids: tuple[str, ...]
    blocked_ids: tuple[str, ...]
    blocking_holds: dict[str, tuple[str, ...]]


class ComplianceManager:
    """Evaluate retention schedules, enforce legal holds, and handle GDPR requests."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._policies: dict[str, RetentionPolicy] = {}
        self._holds: dict[str, LegalHold] = {}
        self._clock = clock

    def register_policy(self, policy: RetentionPolicy) -> None:
        """Register or update a retention policy keyed by classification."""
        self._policies[policy.classification] = policy

    def place_hold(
        self,
        *,
        hold_id: str,
        workspace_id: str,
        reason: str,
        created_by: str,
        record_ids: Sequence[str] = (),
        owner_ids: Sequence[str] = (),
    ) -> LegalHold:
        """Create an active legal hold covering specified records, owners, or workspace."""
        hold = LegalHold(
            hold_id=hold_id,
            workspace_id=workspace_id,
            reason=reason,
            created_by=created_by,
            created_at=self._clock(),
            record_ids=frozenset(record_ids),
            owner_ids=frozenset(owner_ids),
            active=True,
        )
        self._holds[hold_id] = hold
        return hold

    def release_hold(self, hold_id: str) -> bool:
        """Release an active legal hold; returns False if not found."""
        existing = self._holds.get(hold_id)
        if existing is None:
            return False
        self._holds[hold_id] = LegalHold(
            hold_id=existing.hold_id,
            workspace_id=existing.workspace_id,
            reason=existing.reason,
            created_by=existing.created_by,
            created_at=existing.created_at,
            record_ids=existing.record_ids,
            owner_ids=existing.owner_ids,
            active=False,
        )
        return True

    def blocking_holds(self, record: ManagedRecord) -> tuple[str, ...]:
        """Return sorted IDs of active legal holds protecting ``record``."""
        return tuple(sorted(h.hold_id for h in self._holds.values() if h.covers(record)))

    def evaluate_retention(self, records: Sequence[ManagedRecord]) -> list[RetentionDecision]:
        """Compute retention disposition for each record using registered policies."""
        now = self._clock()
        decisions: list[RetentionDecision] = []
        for record in records:
            policy = self._policies.get(record.classification) or self._policies.get("default")
            if policy is None:
                continue
            age_days = max(0.0, (now - record.created_at) / 86400.0)
            holds = self.blocking_holds(record)

            if age_days >= policy.delete_after_days:
                action: Disposition = "hold_protected" if holds else "delete"
            elif (
                policy.archive_after_days is not None
                and age_days >= policy.archive_after_days
                and not record.archived
            ):
                action = "archive"
            else:
                action = "retain"

            decisions.append(
                RetentionDecision(
                    record_id=record.record_id,
                    policy_id=policy.policy_id,
                    age_days=round(age_days, 2),
                    action=action,
                    blocking_hold_ids=holds,
                )
            )
        return decisions

    def export_subject_data(
        self,
        subject_id: str,
        workspace_id: str,
        records: Sequence[ManagedRecord],
    ) -> GDPRExportBundle:
        """Build a GDPR Article 15/20 portable export bundle for ``subject_id``."""
        matched = [
            rec for rec in records if rec.workspace_id == workspace_id and rec.owner_id == subject_id
        ]
        hold_ids: set[str] = set()
        serialized: list[dict[str, object]] = []
        for rec in matched:
            hold_ids.update(self.blocking_holds(rec))
            serialized.append(
                {
                    "record_id": rec.record_id,
                    "classification": rec.classification,
                    "created_at": rec.created_at,
                    "archived": rec.archived,
                    "payload": dict(rec.payload),
                }
            )
        return GDPRExportBundle(
            subject_id=subject_id,
            workspace_id=workspace_id,
            exported_at=self._clock(),
            record_count=len(serialized),
            records=tuple(serialized),
            active_hold_ids=tuple(sorted(hold_ids)),
        )

    def plan_erasure(
        self,
        subject_id: str,
        workspace_id: str,
        records: Sequence[ManagedRecord],
    ) -> ErasurePlan:
        """Determine which records for ``subject_id`` may be erased immediately."""
        erasable: list[str] = []
        blocked: list[str] = []
        blocking: dict[str, tuple[str, ...]] = {}
        for rec in records:
            if rec.workspace_id != workspace_id or rec.owner_id != subject_id:
                continue
            holds = self.blocking_holds(rec)
            if holds:
                blocked.append(rec.record_id)
                blocking[rec.record_id] = holds
            else:
                erasable.append(rec.record_id)
        return ErasurePlan(
            subject_id=subject_id,
            workspace_id=workspace_id,
            erasable_ids=tuple(sorted(erasable)),
            blocked_ids=tuple(sorted(blocked)),
            blocking_holds=blocking,
        )
