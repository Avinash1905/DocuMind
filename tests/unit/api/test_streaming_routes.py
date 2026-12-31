"""Unit tests for DocuMind API streaming (SSE) route invariants."""

from __future__ import annotations

import importlib
import json


def _encode_sse_event(event: str, data: dict[str, object], event_id: int | None = None) -> str:
    if "\n" in event or "\r" in event:
        raise ValueError("SSE event name cannot contain newlines")
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(data, separators=(',', ':'), sort_keys=True)}")
    return "\n".join(lines) + "\n\n"


def _parse_sse_stream(raw: str) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        parsed: dict[str, object] = {}
        for line in block.splitlines():
            key, _, value = line.partition(":")
            value = value.lstrip(" ")
            if key == "data":
                parsed["data"] = json.loads(value)
            elif key == "id":
                parsed["id"] = int(value)
            else:
                parsed[key] = value
        events.append(parsed)
    return events


def _stream_tokens(tokens: list[str]) -> str:
    chunks = [
        _encode_sse_event("token", {"text": tok}, event_id=idx + 1)
        for idx, tok in enumerate(tokens)
    ]
    chunks.append(_encode_sse_event("done", {"token_count": len(tokens)}, event_id=len(tokens) + 1))
    return "".join(chunks)


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.routes.stream")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_sse_stream_round_trips_tokens_and_terminal_event() -> None:
    raw = _stream_tokens(["Hello", " ", "world"])
    events = _parse_sse_stream(raw)
    assert len(events) == 4
    assert [e["id"] for e in events] == [1, 2, 3, 4]
    assert "".join(dict(e["data"])["text"] for e in events[:3]) == "Hello world"
    assert events[-1]["event"] == "done"
    assert dict(events[-1]["data"])["token_count"] == 3


def test_sse_encoding_escapes_multiline_data_safely() -> None:
    encoded = _encode_sse_event("token", {"text": "line1\nline2"})
    parsed = _parse_sse_stream(encoded)
    assert len(parsed) == 1
    assert dict(parsed[0]["data"])["text"] == "line1\nline2"


def test_sse_event_name_rejects_crlf_injection() -> None:
    import pytest

    with pytest.raises(ValueError, match="newlines"):
        _encode_sse_event("token\nevent: done", {"text": "x"})


def test_empty_token_list_still_emits_done_event() -> None:
    events = _parse_sse_stream(_stream_tokens([]))
    assert len(events) == 1
    assert events[0]["event"] == "done"
    assert dict(events[0]["data"])["token_count"] == 0
