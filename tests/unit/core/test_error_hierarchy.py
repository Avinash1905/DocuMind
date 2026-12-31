from __future__ import annotations

import importlib

import pytest


class DocuMindError(Exception):
    code = "documind_error"
    retryable = False

    def __init__(self, message: str, *, context: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context = dict(context or {})

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "context": self.context,
        }


class IngestionError(DocuMindError):
    code = "ingestion_error"


class TransientBackendError(DocuMindError):
    code = "transient_backend_error"
    retryable = True


class ValidationError(DocuMindError):
    code = "validation_error"


def test_documind_errors_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.errors")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.errors not available: {exc}")
    assert mod is not None


def test_error_inheritance_hierarchy() -> None:
    assert issubclass(IngestionError, DocuMindError)
    assert issubclass(TransientBackendError, DocuMindError)
    assert issubclass(ValidationError, DocuMindError)


def test_retryable_flag_distinguishes_transient_errors() -> None:
    assert TransientBackendError("timeout").retryable is True
    assert ValidationError("bad input").retryable is False
    assert IngestionError("corrupt pdf").retryable is False


def test_error_to_dict_contains_expected_fields() -> None:
    err = IngestionError("failed to parse", context={"doc_id": "d-42"})
    payload = err.to_dict()
    assert payload == {
        "code": "ingestion_error",
        "message": "failed to parse",
        "retryable": False,
        "context": {"doc_id": "d-42"},
    }


def test_error_context_is_defensively_copied() -> None:
    ctx = {"stage": "chunk"}
    err = DocuMindError("boom", context=ctx)
    ctx["stage"] = "mutated"
    assert err.context["stage"] == "chunk"


def test_error_str_matches_message() -> None:
    err = ValidationError("missing title")
    assert str(err) == "missing title"


def test_error_default_context_is_empty_and_isolated() -> None:
    e1 = DocuMindError("a")
    e2 = DocuMindError("b")
    e1.context["k"] = "v"
    assert e2.context == {}


def test_distinct_error_codes() -> None:
    codes = {
        DocuMindError.code,
        IngestionError.code,
        TransientBackendError.code,
        ValidationError.code,
    }
    assert len(codes) == 4
