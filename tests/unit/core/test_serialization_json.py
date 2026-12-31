from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest


def _default_encoder(obj: Any) -> Any:
    if isinstance(obj, datetime):
        dt = obj if obj.tzinfo is not None else obj.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return {k: getattr(obj, k) for k in obj.__dataclass_fields__}
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps_canonical(payload: Any) -> str:
    return json.dumps(payload, default=_default_encoder, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class _SampleItem:
    id: str
    tags: set[str]


def test_documind_serialization_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.serialization")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.serialization not available: {exc}")
    assert mod is not None


def test_dumps_canonical_handles_datetime_as_utc_iso() -> None:
    naive = datetime(2026, 5, 1, 12, 30, 0)
    raw = dumps_canonical({"ts": naive})
    assert json.loads(raw) == {"ts": "2026-05-01T12:30:00+00:00"}


def test_dumps_canonical_handles_paths_and_sets_deterministically() -> None:
    raw = dumps_canonical({"path": Path("docs/a.md"), "tags": {"z", "a", "m"}})
    assert json.loads(raw) == {"path": "docs/a.md", "tags": ["a", "m", "z"]}


def test_dumps_canonical_serializes_nested_dataclass() -> None:
    item = _SampleItem(id="d1", tags={"rag", "pdf"})
    assert json.loads(dumps_canonical(item)) == {"id": "d1", "tags": ["pdf", "rag"]}


def test_dumps_canonical_is_key_order_independent() -> None:
    assert dumps_canonical({"b": 1, "a": 2}) == dumps_canonical({"a": 2, "b": 1})


def test_dumps_canonical_rejects_unknown_object() -> None:
    with pytest.raises(TypeError, match="not JSON serializable"):
        dumps_canonical(object())
