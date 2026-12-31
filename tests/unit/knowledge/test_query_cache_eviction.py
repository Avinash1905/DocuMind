"""Unit tests for LRU + TTL query cache eviction invariants."""

from __future__ import annotations

import importlib
from collections import OrderedDict

import pytest


class QueryCache:
    def __init__(self, capacity: int, ttl_seconds: float) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()

    @staticmethod
    def normalize_key(query: str) -> str:
        return " ".join(query.strip().lower().split())

    def put(self, query: str, value: object, now: float) -> None:
        key = self.normalize_key(query)
        self._store[key] = (value, now + self.ttl_seconds)
        self._store.move_to_end(key)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)

    def get(self, query: str, now: float) -> object | None:
        key = self.normalize_key(query)
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if now >= expires_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return value


def test_documind_cache_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.cache")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.cache not installed in this environment")
    assert mod.__name__ == "documind.knowledge.cache"


def test_key_normalization_merges_case_and_spacing() -> None:
    cache = QueryCache(capacity=2, ttl_seconds=60.0)
    cache.put("  Hello   WORLD ", ["doc1"], now=0.0)
    assert cache.get("hello world", now=1.0) == ["doc1"]


def test_lru_evicts_least_recently_accessed_entry() -> None:
    cache = QueryCache(capacity=2, ttl_seconds=60.0)
    cache.put("a", 1, now=0.0)
    cache.put("b", 2, now=1.0)
    assert cache.get("a", now=2.0) == 1
    cache.put("c", 3, now=3.0)
    assert cache.get("b", now=4.0) is None
    assert cache.get("a", now=4.0) == 1
    assert cache.get("c", now=4.0) == 3


def test_ttl_expiry_boundary_removes_stale_entry() -> None:
    cache = QueryCache(capacity=2, ttl_seconds=10.0)
    cache.put("q", "val", now=5.0)
    assert cache.get("q", now=14.9) == "val"
    assert cache.get("q", now=15.0) is None


def test_invalid_capacity_or_ttl_raises() -> None:
    with pytest.raises(ValueError, match="capacity"):
        QueryCache(capacity=0, ttl_seconds=10.0)
    with pytest.raises(ValueError, match="ttl"):
        QueryCache(capacity=4, ttl_seconds=-1.0)
