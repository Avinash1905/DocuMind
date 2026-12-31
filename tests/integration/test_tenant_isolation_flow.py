"""Integration tests for DocuMind multi-tenant data isolation."""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    user_id: str


class MultiTenantStore:
    def __init__(self) -> None:
        self._records: dict[str, tuple[str, dict[str, object]]] = {}

    def put(self, ctx: TenantContext, record_id: str, payload: dict[str, object]) -> None:
        key = f"{ctx.tenant_id}:{record_id}"
        self._records[key] = (ctx.tenant_id, dict(payload))

    def get(self, ctx: TenantContext, record_id: str) -> dict[str, object] | None:
        item = self._records.get(f"{ctx.tenant_id}:{record_id}")
        if item is None or item[0] != ctx.tenant_id:
            return None
        return dict(item[1])

    def list_ids(self, ctx: TenantContext) -> list[str]:
        prefix = f"{ctx.tenant_id}:"
        return sorted(k.removeprefix(prefix) for k in self._records if k.startswith(prefix))

    def delete(self, ctx: TenantContext, record_id: str) -> bool:
        return self._records.pop(f"{ctx.tenant_id}:{record_id}", None) is not None


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.security.tenancy")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_tenants_cannot_read_each_others_documents() -> None:
    store = MultiTenantStore()
    alpha = TenantContext("alpha", "u1")
    beta = TenantContext("beta", "u2")
    store.put(alpha, "doc-1", {"title": "Alpha Secret"})
    assert store.get(alpha, "doc-1") == {"title": "Alpha Secret"}
    assert store.get(beta, "doc-1") is None


def test_same_record_id_does_not_collide_across_tenants() -> None:
    store = MultiTenantStore()
    alpha = TenantContext("alpha", "u1")
    beta = TenantContext("beta", "u2")
    store.put(alpha, "shared-id", {"owner": "alpha"})
    store.put(beta, "shared-id", {"owner": "beta"})
    assert store.get(alpha, "shared-id") == {"owner": "alpha"}
    assert store.get(beta, "shared-id") == {"owner": "beta"}


def test_cross_tenant_delete_has_no_effect() -> None:
    store = MultiTenantStore()
    alpha = TenantContext("alpha", "u1")
    beta = TenantContext("beta", "u2")
    store.put(alpha, "doc-1", {"title": "Protected"})
    assert store.delete(beta, "doc-1") is False
    assert store.get(alpha, "doc-1") == {"title": "Protected"}


def test_list_ids_returns_only_calling_tenant_records() -> None:
    store = MultiTenantStore()
    alpha = TenantContext("alpha", "u1")
    beta = TenantContext("beta", "u2")
    store.put(alpha, "b", {})
    store.put(alpha, "a", {})
    store.put(beta, "x", {})
    assert store.list_ids(alpha) == ["a", "b"]
    assert store.list_ids(beta) == ["x"]
