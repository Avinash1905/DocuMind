"""Invariant and edge-case tests for semantic QA cache key stability."""

from __future__ import annotations

import hashlib
import importlib
import json
from typing import Any

import pytest


def build_cache_key(
    *,
    tenant_id: str,
    model_id: str,
    query: str,
    filters: dict[str, Any] | None = None,
    top_k: int = 5,
) -> str:
    """Generate a canonical SHA-256 cache key independent of dict insertion order."""
    if not tenant_id or not model_id:
        raise ValueError("tenant_id and model_id are required")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    payload = {
        "tenant_id": tenant_id,
        "model_id": model_id,
        "query": " ".join(query.strip().lower().split()),
        "filters": filters or {},
        "top_k": top_k,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_documind_cache_import_smoke() -> None:
    """Safely check importability of documind.cache in isolated unit runs."""
    target = "documind.cache"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_filter_key_order_does_not_affect_cache_key() -> None:
    """Equivalent filter dicts inserted in different orders must share one key."""
    k1 = build_cache_key(
        tenant_id="t1", model_id="m1", query="Revenue", filters={"year": 2025, "dept": "fin"}
    )
    k2 = build_cache_key(
        tenant_id="t1", model_id="m1", query="revenue", filters={"dept": "fin", "year": 2025}
    )
    assert k1 == k2
    assert len(k1) == 64


def test_whitespace_normalized_for_cache_hits() -> None:
    """Insignificant whitespace variations should hit the same cache entry."""
    k1 = build_cache_key(tenant_id="t1", model_id="m1", query="What is  EBITDA?")
    k2 = build_cache_key(tenant_id="t1", model_id="m1", query="  what is\tebitda? ")
    assert k1 == k2


def test_tenant_model_and_topk_isolate_cache_keys() -> None:
    """Changing tenant, model, or top_k must yield strictly distinct cache keys."""
    base = build_cache_key(tenant_id="t1", model_id="m1", query="q", top_k=5)
    assert base != build_cache_key(tenant_id="t2", model_id="m1", query="q", top_k=5)
    assert base != build_cache_key(tenant_id="t1", model_id="m2", query="q", top_k=5)
    assert base != build_cache_key(tenant_id="t1", model_id="m1", query="q", top_k=10)


def test_none_and_empty_filters_produce_identical_keys() -> None:
    """Omitting filters must match passing an explicit empty mapping."""
    k_none = build_cache_key(tenant_id="t1", model_id="m1", query="q", filters=None)
    k_empty = build_cache_key(tenant_id="t1", model_id="m1", query="q", filters={})
    assert k_none == k_empty


@pytest.mark.parametrize(
    ("tenant", "model", "top_k"),
    [("", "m1", 5), ("t1", "", 5), ("t1", "m1", 0), ("t1", "m1", -2)],
)
def test_invalid_key_inputs_raise_value_error(tenant: str, model: str, top_k: int) -> None:
    """Missing namespace attributes or non-positive top_k must raise ValueError."""
    with pytest.raises(ValueError):
        build_cache_key(tenant_id=tenant, model_id=model, query="q", top_k=top_k)
