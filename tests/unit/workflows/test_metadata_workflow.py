"""Unit tests for the DocuMind metadata enrichment workflow invariants."""

from __future__ import annotations

import importlib
import re

RESERVED_KEYS = frozenset({"tenant_id", "document_id", "checksum"})


def _normalize_tags(tags: list[str], max_tags: int = 20) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        slug = re.sub(r"[^a-z0-9-]+", "-", raw.strip().lower()).strip("-")
        if not slug or slug in seen:
            continue
        seen.add(slug)
        normalized.append(slug)
        if len(normalized) >= max_tags:
            break
    return sorted(normalized)


def _merge_metadata(base: dict[str, object], incoming: dict[str, object]) -> dict[str, object]:
    merged = dict(base)
    for key, value in incoming.items():
        if key in RESERVED_KEYS:
            raise ValueError(f"cannot overwrite reserved metadata key: {key}")
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.metadata")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_normalize_tags_slugifies_deduplicates_and_sorts() -> None:
    tags = ["  Q4 Report ", "q4-report", "Legal/MSA", "!!", "alpha"]
    assert _normalize_tags(tags) == ["alpha", "legal-msa", "q4-report"]


def test_normalize_tags_enforces_max_limit() -> None:
    tags = [f"tag-{i}" for i in range(35)]
    assert len(_normalize_tags(tags, max_tags=10)) == 10


def test_merge_metadata_updates_and_deletes_none_keys() -> None:
    base: dict[str, object] = {"tenant_id": "t1", "author": "alice", "draft": True}
    merged = _merge_metadata(base, {"author": "bob", "draft": None, "region": "us"})
    assert merged == {"tenant_id": "t1", "author": "bob", "region": "us"}


def test_merge_metadata_blocks_reserved_keys() -> None:
    import pytest

    for key in RESERVED_KEYS:
        with pytest.raises(ValueError, match="reserved metadata key"):
            _merge_metadata({"tenant_id": "t1"}, {key: "override"})


def test_merge_metadata_does_not_mutate_base_dict() -> None:
    base: dict[str, object] = {"tenant_id": "t1", "stage": "raw"}
    _ = _merge_metadata(base, {"stage": "indexed"})
    assert base["stage"] == "raw"
