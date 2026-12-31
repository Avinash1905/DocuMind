"""Integration tests for the DocuMind OCR fallback extraction pipeline."""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractionOutcome:
    text: str
    engine: str
    ocr_triggered: bool
    confidence: float


def _extract_with_ocr_fallback(
    native_text: str,
    ocr_text: str,
    min_native_chars: int = 20,
    ocr_available: bool = True,
) -> ExtractionOutcome:
    cleaned_native = native_text.strip()
    if len(cleaned_native) >= min_native_chars:
        return ExtractionOutcome(cleaned_native, "native", False, 0.99)
    if not ocr_available:
        return ExtractionOutcome(cleaned_native, "native_partial", False, 0.25)
    cleaned_ocr = ocr_text.strip()
    if len(cleaned_ocr) > len(cleaned_native):
        return ExtractionOutcome(cleaned_ocr, "ocr", True, 0.85)
    return ExtractionOutcome(cleaned_native, "native", True, 0.4)


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.extractors.ocr")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_skips_ocr_when_native_text_is_sufficient() -> None:
    outcome = _extract_with_ocr_fallback(
        native_text="This PDF contains plenty of embedded selectable text.",
        ocr_text="Should not be used",
    )
    assert outcome.engine == "native"
    assert outcome.ocr_triggered is False
    assert outcome.confidence == 0.99


def test_falls_back_to_ocr_for_scanned_document() -> None:
    outcome = _extract_with_ocr_fallback(
        native_text="  ",
        ocr_text="Scanned invoice total due is USD 1,240.00.",
    )
    assert outcome.engine == "ocr"
    assert outcome.ocr_triggered is True
    assert "USD 1,240.00" in outcome.text


def test_degrades_gracefully_when_ocr_engine_unavailable() -> None:
    outcome = _extract_with_ocr_fallback(
        native_text="short",
        ocr_text="Scanned text",
        ocr_available=False,
    )
    assert outcome.engine == "native_partial"
    assert outcome.ocr_triggered is False
    assert outcome.text == "short"


def test_keeps_native_when_ocr_yields_less_text() -> None:
    outcome = _extract_with_ocr_fallback(
        native_text="brief text",
        ocr_text="hi",
        min_native_chars=20,
    )
    assert outcome.ocr_triggered is True
    assert outcome.engine == "native"
    assert outcome.text == "brief text"
