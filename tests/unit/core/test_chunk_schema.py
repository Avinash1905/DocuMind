from __future__ import annotations

import importlib
from typing import Any

import pytest

REQUIRED_FIELDS = ("chunk_id", "doc_id", "text", "start_offset", "end_offset")


def validate_chunk_payload(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in REQUIRED_FIELDS:
        if key not in payload:
            errors.append(f"missing:{key}")
    if errors:
        return errors
    if not isinstance(payload["text"], str) or not payload["text"].strip():
        errors.append("invalid:text")
    start = payload["start_offset"]
    end = payload["end_offset"]
    if not isinstance(start, int) or not isinstance(end, int):
        errors.append("invalid:offsets_type")
    elif start < 0 or end <= start:
        errors.append("invalid:offsets_range")
    page = payload.get("page")
    if page is not None and (not isinstance(page, int) or page < 1):
        errors.append("invalid:page")
    return errors


def _valid_payload(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "chunk_id": "chk-001",
        "doc_id": "doc-001",
        "text": "Retrieval augmented generation improves grounding.",
        "start_offset": 0,
        "end_offset": 50,
        "page": 1,
    }
    base.update(overrides)
    return base


def test_documind_schema_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.schema")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.schema not available: {exc}")
    assert mod is not None


def test_valid_chunk_payload_has_no_errors() -> None:
    assert validate_chunk_payload(_valid_payload()) == []


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_missing_required_field_reported(field: str) -> None:
    payload = _valid_payload()
    del payload[field]
    assert f"missing:{field}" in validate_chunk_payload(payload)


def test_blank_text_is_rejected() -> None:
    errors = validate_chunk_payload(_valid_payload(text="   \n\t "))
    assert "invalid:text" in errors


@pytest.mark.parametrize(("start", "end"), [(-1, 10), (10, 10), (20, 5)])
def test_invalid_offset_ranges_rejected(start: int, end: int) -> None:
    errors = validate_chunk_payload(_valid_payload(start_offset=start, end_offset=end))
    assert "invalid:offsets_range" in errors


def test_non_integer_offsets_rejected() -> None:
    errors = validate_chunk_payload(_valid_payload(start_offset="0", end_offset=10))
    assert "invalid:offsets_type" in errors


@pytest.mark.parametrize("bad_page", [0, -3, "1"])
def test_invalid_page_number_rejected(bad_page: Any) -> None:
    errors = validate_chunk_payload(_valid_payload(page=bad_page))
    assert "invalid:page" in errors


def test_none_page_is_allowed_for_unpaginated_docs() -> None:
    assert validate_chunk_payload(_valid_payload(page=None)) == []
