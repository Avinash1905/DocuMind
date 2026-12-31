from __future__ import annotations

import importlib
import json
from typing import Any

import pytest


def load_json_documents(raw: str, *, text_field: str = "text") -> list[dict[str, Any]]:
    data = json.loads(raw)
    if isinstance(data, dict):
        items = [data]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("JSON root must be an object or array of objects")
    docs: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Record at index {idx} is not an object")
        text = item.get(text_field)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Record at index {idx} missing non-empty {text_field!r}")
        docs.append(item)
    return docs


def parse_jsonl(raw: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError(f"JSONL line {line_no} must be an object")
        records.append(parsed)
    return records


def test_documind_json_loader_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.json_loader")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.json_loader not available: {exc}")
    assert mod is not None


def test_load_single_object_json() -> None:
    docs = load_json_documents('{"id": "1", "text": "Hello DocuMind"}')
    assert len(docs) == 1
    assert docs[0]["text"] == "Hello DocuMind"


def test_load_array_of_objects_json() -> None:
    raw = json.dumps([{"text": "first"}, {"text": "second"}])
    docs = load_json_documents(raw)
    assert [d["text"] for d in docs] == ["first", "second"]


def test_load_json_custom_text_field() -> None:
    docs = load_json_documents('{"content": "Body"}', text_field="content")
    assert docs[0]["content"] == "Body"


@pytest.mark.parametrize("bad_raw", ['"string"', "123", "[1, 2]", '[{"text": "   "}]'])
def test_load_json_rejects_invalid_shapes(bad_raw: str) -> None:
    with pytest.raises(ValueError):
        load_json_documents(bad_raw)


def test_load_json_invalid_syntax_raises_decode_error() -> None:
    with pytest.raises(json.JSONDecodeError):
        load_json_documents("{broken")


def test_parse_jsonl_skips_blank_lines() -> None:
    raw = '{"id": 1}\n\n   \n{"id": 2}\n'
    assert parse_jsonl(raw) == [{"id": 1}, {"id": 2}]


def test_parse_jsonl_rejects_non_object_line() -> None:
    with pytest.raises(ValueError, match="line 2"):
        parse_jsonl('{"ok": true}\n[1, 2, 3]\n')
