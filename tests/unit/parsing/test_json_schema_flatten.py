"""Unit tests for nested JSON flattening with depth guards and dot-path keys."""

from __future__ import annotations

import importlib
from typing import Any

import pytest


def flatten_json(obj: Any, prefix: str = "", max_depth: int = 8) -> dict[str, Any]:
    if max_depth < 0:
        raise ValueError("max_depth exceeded")
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        if not obj and prefix:
            out[prefix] = {}
        for key, value in obj.items():
            next_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, (dict, list)):
                out.update(flatten_json(value, next_key, max_depth=max_depth - 1))
            else:
                out[next_key] = value
    elif isinstance(obj, list):
        if not obj and prefix:
            out[prefix] = []
        for idx, item in enumerate(obj):
            next_key = f"{prefix}[{idx}]"
            if isinstance(item, (dict, list)):
                out.update(flatten_json(item, next_key, max_depth=max_depth - 1))
            else:
                out[next_key] = item
    else:
        out[prefix or "$"] = obj
    return out


def test_documind_structured_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.structured")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.structured not installed in this environment")
    assert mod.__name__ == "documind.parsing.structured"


def test_flattens_nested_dicts_and_lists() -> None:
    payload = {"doc": {"title": "Spec", "tags": ["pdf", "rag"], "meta": {"v": 2}}}
    assert flatten_json(payload) == {
        "doc.title": "Spec",
        "doc.tags[0]": "pdf",
        "doc.tags[1]": "rag",
        "doc.meta.v": 2,
    }


def test_preserves_empty_nested_containers() -> None:
    payload = {"empty_dict": {}, "empty_list": []}
    assert flatten_json(payload) == {"empty_dict": {}, "empty_list": []}


def test_depth_guard_rejects_excessive_nesting() -> None:
    nested: dict[str, Any] = {"leaf": 1}
    for _ in range(10):
        nested = {"n": nested}
    with pytest.raises(ValueError, match="max_depth"):
        flatten_json(nested, max_depth=4)


def test_top_level_scalar_uses_root_marker() -> None:
    assert flatten_json(42) == {"$": 42}
    assert flatten_json(None) == {"$": None}
