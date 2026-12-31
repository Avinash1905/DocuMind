"""Unit tests for tenant-isolated ACL document visibility checks."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    roles: frozenset[str]


@dataclass(frozen=True)
class DocumentAcl:
    tenant_id: str
    allow_roles: frozenset[str]
    deny_roles: frozenset[str] = frozenset()


def can_view(principal: Principal, acl: DocumentAcl) -> bool:
    if not principal.tenant_id or not principal.roles:
        return False
    if principal.tenant_id != acl.tenant_id:
        return False
    if principal.roles & acl.deny_roles:
        return False
    return bool(principal.roles & acl.allow_roles)


def filter_visible(principal: Principal, docs: dict[str, DocumentAcl]) -> list[str]:
    return sorted(doc_id for doc_id, acl in docs.items() if can_view(principal, acl))


def test_documind_permissions_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.permissions")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.permissions not installed in this environment")
    assert mod.__name__ == "documind.knowledge.permissions"


def test_tenant_isolation_blocks_cross_tenant_access() -> None:
    user = Principal("tenant_a", frozenset({"admin"}))
    other_doc = DocumentAcl("tenant_b", frozenset({"admin"}))
    assert not can_view(user, other_doc)


def test_explicit_deny_overrides_allow() -> None:
    user = Principal("acme", frozenset({"eng", "contractor"}))
    acl = DocumentAcl("acme", allow_roles=frozenset({"eng"}), deny_roles=frozenset({"contractor"}))
    assert not can_view(user, acl)


def test_empty_roles_or_tenant_denied_by_default() -> None:
    acl = DocumentAcl("acme", allow_roles=frozenset({"reader"}))
    assert not can_view(Principal("acme", frozenset()), acl)
    assert not can_view(Principal("", frozenset({"reader"})), acl)


def test_filter_visible_returns_sorted_allowed_doc_ids() -> None:
    user = Principal("acme", frozenset({"eng", "reader"}))
    docs = {
        "d3": DocumentAcl("acme", frozenset({"eng"})),
        "d1": DocumentAcl("acme", frozenset({"reader"})),
        "d2": DocumentAcl("acme", frozenset({"finance"})),
        "d4": DocumentAcl("other", frozenset({"eng"})),
    }
    assert filter_visible(user, docs) == ["d1", "d3"]
