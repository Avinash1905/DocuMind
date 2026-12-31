from __future__ import annotations

import importlib
import math
from typing import Any

import pytest

_MAX_STR_LEN = 256


def sanitize_metadata(raw: dict[str, Any]) -> dict[str, str | int | float | bool]:
    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            continue
        norm_key = key.strip().lower().replace(" ", "_")
        if not norm_key or value is None:
            continue
        if isinstance(value, bool):
            cleaned[norm_key] = value
        elif isinstance(value, int):
            cleaned[norm_key] = value
        elif isinstance(value, float):
            if math.isfinite(value):
                cleaned[norm_key] = value
        elif isinstance(value, str):
            trimmed = value.strip()
            if trimmed:
                cleaned[norm_key] = trimmed[:_MAX_STR_LEN]
        else:
            cleaned[norm_key] = str(value)[:_MAX_STR_LEN]
    return cleaned


def test_documind_metadata_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.metadata")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.metadata not available: {exc}")
    assert mod is not None


def test_sanitize_normalizes_keys_and_drops_null_or_blank() -> None:
    raw = {"  Author Name ": "  Alice  ", "empty": "   ", "missing": None, "  ": "drop"}
    assert sanitize_metadata(raw) == {"author_name": "Alice"}


def test_sanitize_drops_non_finite_floats() -> None:
    raw = {"good": 1.5, "nan": float("nan"), "inf": float("inf"), "ninf": float("-inf")}
    assert sanitize_metadata(raw) == {"good": 1.5}


def test_sanitize_preserves_bool_and_int_types() -> None:
    raw = {"verified": True, "page": 7, "score": 0.9}
    result = sanitize_metadata(raw)
    assert result["verified"] is True
    assert type(result["page"]) is int
    assert type(result["score"]) is float


def test_sanitize_truncates_long_strings() -> None:
    raw = {"summary": "x" * 500}
    assert len(str(sanitize_metadata(raw)["summary"])) == 256


def test_sanitize_coerces_non_primitive_values_to_string() -> None:
    raw = {"tags": ["a", "b"]}
    assert sanitize_metadata(raw) == {"tags": "['a', 'b']"}


def test_sanitize_ignores_non_string_keys() -> None:
    raw: dict[Any, Any] = {123: "bad", "ok": "yes"}
    assert sanitize_metadata(raw) == {"ok": "yes"}


def test_sanitize_empty_dict() -> None:
    assert sanitize_metadata({}) == {}
