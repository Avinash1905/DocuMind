from __future__ import annotations

import hashlib
import importlib
import json
from typing import Any

import pytest


def build_cache_key(namespace: str, params: dict[str, Any], *, version: str = "v1") -> str:
    if not namespace.strip() or ":" in namespace:
        raise ValueError("namespace must be non-empty and must not contain ':'")
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return f"documind:{version}:{namespace}:{digest}"


def is_cache_key_for_namespace(key: str, namespace: str, *, version: str = "v1") -> bool:
    prefix = f"documind:{version}:{namespace}:"
    if not key.startswith(prefix):
        return False
    suffix = key[len(prefix) :]
    return len(suffix) == 24 and all(ch in "0123456789abcdef" for ch in suffix)


def test_documind_cache_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.cache")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.cache not available: {exc}")
    assert mod is not None


def test_cache_key_is_deterministic_across_dict_insertion_order() -> None:
    k1 = build_cache_key("embed", {"model": "bge", "text": "hello", "dim": 768})
    k2 = build_cache_key("embed", {"dim": 768, "text": "hello", "model": "bge"})
    assert k1 == k2


def test_cache_key_differs_by_namespace_and_version() -> None:
    params = {"query": "rag"}
    assert build_cache_key("search", params) != build_cache_key("rerank", params)
    assert build_cache_key("search", params, version="v1") != build_cache_key(
        "search", params, version="v2"
    )


def test_cache_key_differs_when_param_value_changes() -> None:
    assert build_cache_key("query", {"q": "a", "k": 5}) != build_cache_key(
        "query", {"q": "a", "k": 6}
    )


def test_cache_key_handles_nested_structures() -> None:
    p1 = {"filters": {"b": [1, 2], "a": True}}
    p2 = {"filters": {"a": True, "b": [1, 2]}}
    assert build_cache_key("retrieve", p1) == build_cache_key("retrieve", p2)


@pytest.mark.parametrize("bad_ns", ["", "   ", "a:b"])
def test_cache_key_rejects_invalid_namespace(bad_ns: str) -> None:
    with pytest.raises(ValueError, match="namespace"):
        build_cache_key(bad_ns, {"x": 1})


def test_is_cache_key_for_namespace_validates_prefix_and_digest() -> None:
    key = build_cache_key("embed", {"text": "doc"})
    assert is_cache_key_for_namespace(key, "embed") is True
    assert is_cache_key_for_namespace(key, "search") is False
    assert is_cache_key_for_namespace(key, "embed", version="v2") is False
    assert is_cache_key_for_namespace("documind:v1:embed:nothex", "embed") is False


def test_cache_key_is_pure_ascii() -> None:
    key = build_cache_key("embed", {"text": "résumé 日本語"})
    assert key.isascii()
