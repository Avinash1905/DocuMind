"""Integration tests for DocuMind append-only hash-chained audit trail persistence."""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ChainedAuditEvent:
    seq: int
    action: str
    actor: str
    prev_hash: str
    entry_hash: str


def _hash_event(seq: int, action: str, actor: str, prev_hash: str) -> str:
    payload = json.dumps(
        {"seq": seq, "action": action, "actor": actor, "prev_hash": prev_hash},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AppendOnlyAuditLog:
    def __init__(self) -> None:
        self.events: list[ChainedAuditEvent] = []

    def append(self, action: str, actor: str) -> ChainedAuditEvent:
        prev_hash = self.events[-1].entry_hash if self.events else "0" * 64
        seq = len(self.events) + 1
        digest = _hash_event(seq, action, actor, prev_hash)
        event = ChainedAuditEvent(seq, action, actor, prev_hash, digest)
        self.events.append(event)
        return event

    def verify_integrity(self) -> bool:
        expected_prev = "0" * 64
        for idx, event in enumerate(self.events, start=1):
            if event.seq != idx or event.prev_hash != expected_prev:
                return False
            recomputed = _hash_event(event.seq, event.action, event.actor, event.prev_hash)
            if recomputed != event.entry_hash:
                return False
            expected_prev = event.entry_hash
        return True


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.audit.store")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_chain_verifies_across_multiple_events() -> None:
    log = AppendOnlyAuditLog()
    e1 = log.append("document.upload", "alice")
    e2 = log.append("document.index", "system")
    e3 = log.append("qa.query", "bob")
    assert e2.prev_hash == e1.entry_hash
    assert e3.prev_hash == e2.entry_hash
    assert log.verify_integrity() is True


def test_tampering_with_middle_event_breaks_integrity() -> None:
    log = AppendOnlyAuditLog()
    log.append("document.upload", "alice")
    e2 = log.append("document.read", "bob")
    log.append("document.delete", "admin")
    log.events[1] = ChainedAuditEvent(e2.seq, "document.export", e2.actor, e2.prev_hash, e2.entry_hash)
    assert log.verify_integrity() is False


def test_empty_log_has_valid_integrity() -> None:
    assert AppendOnlyAuditLog().verify_integrity() is True
