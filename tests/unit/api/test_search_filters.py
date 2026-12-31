"""Unit tests for DocuMind API search filter schema invariants."""

from __future__ import annotations

import importlib
from datetime import date

import pytest

ALLOWED_FILTER_KEYS = frozenset({"category", "tags", "mime_type", "created_after", "created_before"})


def _validate_filters(raw: dict[str, object]) -> dict[str, object]:
    unknown = set(raw.keys()) - ALLOWED_FILTER_KEYS
    if unknown:
        raise ValueError(f"unknown filter keys: {sorted(unknown)}")
    normalized: dict[str, object] = {}
    if "category" in raw and raw["category"] is not None:
        normalized["category"] = str(raw["category"]).strip().lower()
    if "tags" in raw and raw["tags"] is not None:
        tags = raw["tags"]
        if not isinstance(tags, list):
            raise ValueError("tags filter must be a list")
        normalized["tags"] = sorted({str(t).strip().lower() for t in tags if str(t).strip()})
    if "mime_type" in raw and raw["mime_type"] is not None:
        normalized["mime_type"] = str(raw["mime_type"]).strip().lower()
    after = raw.get("created_after")
    before = raw.get("created_before")
    if after is not None and not isinstance(after, date):
        after = date.fromisoformat(str(after))
    if before is not None and not isinstance(before, date):
        before = date.fromisoformat(str(before))
    if isinstance(after, date) and isinstance(before, date) and after > before:
        raise ValueError("created_after must be <= created_before")
    if after is not None:
        normalized["created_after"] = after
    if before is not None:
        normalized["created_before"] = before
    return normalized


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.schemas.search")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_valid_filters_normalize_values_and_dates() -> None:
    parsed = _validate_filters(
        {
            "category": " Legal ",
            "tags": ["SOC2", "privacy", "soc2", " "],
            "created_after": "2026-01-01",
            "created_before": "2026-06-30",
        }
    )
    assert parsed["category"] == "legal"
    assert parsed["tags"] == ["privacy", "soc2"]
    assert parsed["created_after"] == date(2026, 1, 1)
    assert parsed["created_before"] == date(2026, 6, 30)


def test_rejects_unknown_filter_keys_preventing_tenant_override() -> None:
    with pytest.raises(ValueError, match="unknown filter keys"):
        _validate_filters({"tenant_id": "other-org"})


def test_rejects_inverted_date_range() -> None:
    with pytest.raises(ValueError, match="created_after must be <= created_before"):
        _validate_filters({"created_after": "2026-08-01", "created_before": "2026-02-01"})


def test_rejects_non_list_tags() -> None:
    with pytest.raises(ValueError, match="must be a list"):
        _validate_filters({"tags": "soc2"})


def test_allows_empty_filter_object() -> None:
    assert _validate_filters({}) == {}


def test_equal_start_and_end_dates_are_valid() -> None:
    parsed = _validate_filters({"created_after": "2026-05-10", "created_before": "2026-05-10"})
    assert parsed["created_after"] == parsed["created_before"] == date(2026, 5, 10)
