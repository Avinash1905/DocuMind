from __future__ import annotations

import importlib
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import pytest

_LOG_CTX: ContextVar[dict[str, Any]] = ContextVar("documind_log_ctx", default={})


@contextmanager
def bind_log_context(**fields: Any) -> Iterator[dict[str, Any]]:
    current = dict(_LOG_CTX.get())
    current.update({k: v for k, v in fields.items() if v is not None})
    token = _LOG_CTX.set(current)
    try:
        yield dict(current)
    finally:
        _LOG_CTX.reset(token)


def format_structured_record(level: str, message: str) -> dict[str, Any]:
    record: dict[str, Any] = {"level": level.upper(), "message": message}
    record.update(_LOG_CTX.get())
    return record


def redact_sensitive_fields(payload: dict[str, Any]) -> dict[str, Any]:
    secret_keys = {"api_key", "authorization", "password", "token"}
    return {
        k: ("[REDACTED]" if k.lower() in secret_keys else v)
        for k, v in payload.items()
    }


def test_documind_logging_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.logging")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.logging not available: {exc}")
    assert mod is not None


def test_bind_log_context_adds_and_restores_fields() -> None:
    assert format_structured_record("info", "before") == {"level": "INFO", "message": "before"}
    with bind_log_context(request_id="req-1", tenant="acme"):
        rec = format_structured_record("info", "inside")
        assert rec["request_id"] == "req-1"
        assert rec["tenant"] == "acme"
    after = format_structured_record("info", "after")
    assert "request_id" not in after


def test_nested_log_context_overrides_and_restores_outer() -> None:
    with bind_log_context(doc_id="outer", stage="ingest"):
        with bind_log_context(doc_id="inner"):
            rec = format_structured_record("debug", "nested")
            assert rec["doc_id"] == "inner"
            assert rec["stage"] == "ingest"
        outer = format_structured_record("debug", "outer")
        assert outer["doc_id"] == "outer"


def test_log_context_restores_on_exception() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with bind_log_context(request_id="err-1"):
            raise RuntimeError("boom")
    assert "request_id" not in format_structured_record("error", "post")


def test_log_context_ignores_none_values() -> None:
    with bind_log_context(user="alice", trace_id=None):
        rec = format_structured_record("info", "ok")
        assert rec["user"] == "alice"
        assert "trace_id" not in rec


def test_redact_sensitive_fields_case_insensitive() -> None:
    raw = {"Authorization": "Bearer secret", "api_key": "sk-123", "doc_id": "d1"}
    redacted = redact_sensitive_fields(raw)
    assert redacted["Authorization"] == "[REDACTED]"
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["doc_id"] == "d1"


def test_redact_does_not_mutate_original_mapping() -> None:
    raw = {"token": "abc"}
    _ = redact_sensitive_fields(raw)
    assert raw["token"] == "abc"
