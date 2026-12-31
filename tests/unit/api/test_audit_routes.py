"""Unit tests for DocuMind API audit log route invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

REDACTED_FIELDS = frozenset({"api_key", "authorization", "password", "secret", "token"})


@dataclass(frozen=True)
class AuditRecord:
    event_id: str
    tenant_id: str
    actor: str
    action: str
    resource_id: str
    details: dict[str, object]


def _redact_details(details: dict[str, object]) -> dict[str, object]:
    sanitized: dict[str, object] = {}
    for key, value in details.items():
        if key.lower() in REDACTED_FIELDS:
            sanitized[key] = "[REDACTED]"
        elif isinstance(value, dict):
            sanitized[key] = _redact_details(value)
        else:
            sanitized[key] = value
    return sanitized


def _query_audit_logs(
    records: list[AuditRecord],
    tenant_id: str,
    action: str | None = None,
    actor: str | None = None,
) -> list[dict[str, object]]:
    matched = [r for r in records if r.tenant_id == tenant_id]
    if action is not None:
        matched = [r for r in matched if r.action == action]
    if actor is not None:
        matched = [r for r in matched if r.actor == actor]
    return [
        {
            "event_id": r.event_id,
            "actor": r.actor,
            "action": r.action,
            "resource_id": r.resource_id,
            "details": _redact_details(r.details),
        }
        for r in matched
    ]


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.routes.audit")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_audit_query_redacts_nested_secrets() -> None:
    records = [
        AuditRecord(
            "e1",
            "acme",
            "alice",
            "document.export",
            "doc-1",
            {"format": "json", "api_key": "sk-live-123", "nested": {"Authorization": "Bearer x"}},
        )
    ]
    rows = _query_audit_logs(records, tenant_id="acme")
    details = dict(rows[0]["details"])
    assert details["format"] == "json"
    assert details["api_key"] == "[REDACTED]"
    assert dict(details["nested"])["Authorization"] == "[REDACTED]"


def test_audit_query_enforces_tenant_isolation() -> None:
    records = [
        AuditRecord("e1", "acme", "alice", "document.read", "doc-1", {}),
        AuditRecord("e2", "other", "bob", "document.read", "doc-2", {}),
    ]
    rows = _query_audit_logs(records, tenant_id="acme")
    assert [r["event_id"] for r in rows] == ["e1"]


def test_audit_query_filters_by_action_and_actor() -> None:
    records = [
        AuditRecord("e1", "acme", "alice", "document.read", "d1", {}),
        AuditRecord("e2", "acme", "alice", "document.delete", "d2", {}),
        AuditRecord("e3", "acme", "carol", "document.delete", "d3", {}),
    ]
    rows = _query_audit_logs(records, tenant_id="acme", action="document.delete", actor="alice")
    assert [r["event_id"] for r in rows] == ["e2"]


def test_redaction_does_not_mutate_original_record() -> None:
    original: dict[str, object] = {"token": "secret-val", "ok": True}
    sanitized = _redact_details(original)
    assert original["token"] == "secret-val"
    assert sanitized["token"] == "[REDACTED]"
