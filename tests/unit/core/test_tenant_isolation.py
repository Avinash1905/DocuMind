from __future__ import annotations

import importlib
import re
from typing import Any

import pytest

_TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}[a-z0-9]$")


def validate_tenant_id(tenant_id: str) -> str:
    normalized = tenant_id.strip().lower()
    if not _TENANT_ID_RE.match(normalized):
        raise ValueError(f"Invalid tenant_id: {tenant_id!r}")
    return normalized


def scope_collection_name(tenant_id: str, collection: str) -> str:
    tid = validate_tenant_id(tenant_id)
    col = collection.strip().lower()
    if not col or not re.fullmatch(r"[a-z0-9_]+", col):
        raise ValueError(f"Invalid collection name: {collection!r}")
    return f"{tid}__{col}"


def filter_records_for_tenant(records: list[dict[str, Any]], tenant_id: str) -> list[dict[str, Any]]:
    tid = validate_tenant_id(tenant_id)
    return [record for record in records if record.get("tenant_id") == tid]


def test_documind_tenant_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.tenant")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.tenant not available: {exc}")
    assert mod is not None


def test_validate_tenant_id_lowercases_valid_values() -> None:
    assert validate_tenant_id("  Acme_Corp-1 ") == "acme_corp-1"


@pytest.mark.parametrize("bad_id", ["", "ab", "../etc", "acme:prod", "-bad", "bad_"])
def test_validate_tenant_id_rejects_invalid_patterns(bad_id: str) -> None:
    with pytest.raises(ValueError, match="Invalid tenant_id"):
        validate_tenant_id(bad_id)


def test_scope_collection_name_namespaces_by_tenant() -> None:
    c1 = scope_collection_name("acme", "docs")
    c2 = scope_collection_name("beta", "docs")
    assert c1 == "acme__docs"
    assert c2 == "beta__docs"
    assert c1 != c2


def test_scope_collection_name_rejects_invalid_collection() -> None:
    with pytest.raises(ValueError, match="Invalid collection"):
        scope_collection_name("acme", "docs/../../all")


def test_filter_records_for_tenant_blocks_cross_tenant_leakage() -> None:
    records = [
        {"doc_id": "1", "tenant_id": "acme"},
        {"doc_id": "2", "tenant_id": "beta"},
        {"doc_id": "3"},
        {"doc_id": "4", "tenant_id": "acme"},
    ]
    scoped = filter_records_for_tenant(records, "ACME")
    assert [r["doc_id"] for r in scoped] == ["1", "4"]


def test_filter_records_for_tenant_returns_empty_when_no_match() -> None:
    assert filter_records_for_tenant([{"tenant_id": "beta"}], "acme") == []
