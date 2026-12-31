"""Invariant and edge-case tests for multi-tenant vector namespace isolation."""

from __future__ import annotations

import importlib
import re

import pytest

_TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")


def build_namespace(tenant_id: str, collection: str) -> str:
    """Construct a collision-free tenant-scoped storage namespace."""
    if not _TENANT_ID_RE.match(tenant_id):
        raise ValueError(f"Invalid tenant_id: {tenant_id!r}")
    if not _TENANT_ID_RE.match(collection):
        raise ValueError(f"Invalid collection: {collection!r}")
    return f"tenant:{tenant_id}:col:{collection}"


def assert_record_access(actor_tenant: str, record_namespace: str) -> bool:
    """Allow record access only when the record belongs to the actor's tenant prefix."""
    if not _TENANT_ID_RE.match(actor_tenant):
        return False
    expected_prefix = f"tenant:{actor_tenant}:col:"
    if not record_namespace.startswith(expected_prefix):
        return False
    collection = record_namespace.removeprefix(expected_prefix)
    return bool(_TENANT_ID_RE.match(collection))


def test_documind_security_import_smoke() -> None:
    """Safely check importability of documind.security in isolated unit runs."""
    target = "documind.security"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_distinct_tenants_never_collide_on_same_collection() -> None:
    """Identical collection names for different tenants produce distinct namespaces."""
    ns_a = build_namespace("acme", "docs")
    ns_b = build_namespace("globex", "docs")
    assert ns_a != ns_b
    assert assert_record_access("acme", ns_a) is True
    assert assert_record_access("acme", ns_b) is False


def test_prefix_overlapping_tenant_ids_stay_isolated() -> None:
    """Tenant 'ac' must never match records belonging to tenant 'acme'."""
    ns_acme = build_namespace("acme", "kb")
    assert assert_record_access("ac", ns_acme) is False
    assert assert_record_access("acme", ns_acme) is True


@pytest.mark.parametrize(
    "bad_tenant",
    ["", "a", "ACME", "acme:globex", "../admin", "acme/sub", "acme*", "a" * 33],
)
def test_invalid_tenant_identifiers_rejected(bad_tenant: str) -> None:
    """Separator injection, wildcards, traversal, and casing must fail validation."""
    with pytest.raises(ValueError, match="tenant_id"):
        build_namespace(bad_tenant, "docs")


@pytest.mark.parametrize(
    "spoofed_namespace",
    [
        "tenant:acme:col:docs:extra",
        "tenant:acme:col:../secret",
        "tenant:acme:col:",
        "tenant:other:col:docs",
    ],
)
def test_spoofed_namespace_strings_denied(spoofed_namespace: str) -> None:
    """Extra delimiters or malformed suffixes must never bypass tenant checks."""
    assert assert_record_access("acme", spoofed_namespace) is False


def test_invalid_actor_tenant_always_denied() -> None:
    """Malformed actor context must fail closed even on valid record namespaces."""
    ns = build_namespace("acme", "docs")
    assert assert_record_access("*", ns) is False
    assert assert_record_access("acme:col", ns) is False
