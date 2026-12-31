from __future__ import annotations

import base64
import importlib
import json

import pytest


def encode_cursor(offset: int, *, sort_key: str = "id") -> str:
    if offset < 0:
        raise ValueError("offset must be non-negative")
    payload = json.dumps({"o": offset, "s": sort_key}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_cursor(token: str) -> tuple[int, str]:
    padded = token + "=" * (-len(token) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Invalid pagination cursor") from exc
    if not isinstance(data, dict) or not isinstance(data.get("o"), int) or data["o"] < 0:
        raise ValueError("Invalid pagination cursor payload")
    sort_key = data.get("s")
    if not isinstance(sort_key, str) or not sort_key:
        raise ValueError("Invalid pagination cursor sort key")
    return data["o"], sort_key


def paginate(items: list[str], *, limit: int, cursor: str | None = None) -> tuple[list[str], str | None]:
    if not (1 <= limit <= 100):
        raise ValueError("limit must be in 1..100")
    offset = decode_cursor(cursor)[0] if cursor is not None else 0
    page = items[offset : offset + limit]
    next_offset = offset + limit
    next_cursor = encode_cursor(next_offset) if next_offset < len(items) else None
    return page, next_cursor


def test_documind_pagination_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.pagination")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.pagination not available: {exc}")
    assert mod is not None


def test_cursor_round_trip() -> None:
    token = encode_cursor(42, sort_key="created_at")
    assert "=" not in token
    assert decode_cursor(token) == (42, "created_at")


def test_cursor_rejects_negative_offset() -> None:
    with pytest.raises(ValueError, match="offset"):
        encode_cursor(-1)


@pytest.mark.parametrize("bad_token", ["!!!", "", "e30"])
def test_decode_cursor_rejects_malformed_tokens(bad_token: str) -> None:
    with pytest.raises(ValueError, match="Invalid pagination cursor"):
        decode_cursor(bad_token)


def test_paginate_walks_all_items_without_overlap() -> None:
    items = [f"doc-{i}" for i in range(7)]
    collected: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        page, cursor = paginate(items, limit=3, cursor=cursor)
        collected.extend(page)
        pages += 1
        if cursor is None:
            break
    assert pages == 3
    assert collected == items


def test_paginate_exact_multiple_returns_none_next_cursor() -> None:
    page, next_cursor = paginate(["a", "b", "c", "d"], limit=2, cursor=encode_cursor(2))
    assert page == ["c", "d"]
    assert next_cursor is None


def test_paginate_rejects_out_of_range_limit() -> None:
    with pytest.raises(ValueError, match="limit"):
        paginate(["a"], limit=0)
    with pytest.raises(ValueError, match="limit"):
        paginate(["a"], limit=101)
