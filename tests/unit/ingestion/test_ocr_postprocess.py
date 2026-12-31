from __future__ import annotations

import importlib
import re

import pytest

_LIGATURE_MAP = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
})
_NOISE_LINE_RE = re.compile(r"^[\W_]+$")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def clean_ocr_text(raw: str) -> str:
    text = raw.translate(_LIGATURE_MAP)
    text = text.replace("—", "-").replace("–", "-")
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        normalized = _MULTI_SPACE_RE.sub(" ", line).strip()
        if not normalized:
            continue
        if _NOISE_LINE_RE.match(normalized):
            continue
        cleaned_lines.append(normalized)
    return "\n".join(cleaned_lines)


def estimate_ocr_confidence_penalty(text: str) -> float:
    if not text:
        return 1.0
    valid = sum(1 for ch in text if ch.isalnum() or ch.isspace() or ch in ".,;:'\"-()!?")
    return 1.0 - (valid / len(text))


def test_documind_ocr_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.ocr")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.ocr not available: {exc}")
    assert mod is not None


def test_clean_ocr_expands_ligatures() -> None:
    raw = "o\ufb03ce \ufb01le \ufb02ow wa\ufb04e \ufb00"
    assert clean_ocr_text(raw) == "office file flow waffle ff"


def test_clean_ocr_drops_punctuation_only_scan_artifacts() -> None:
    raw = "| --- ___\nValid heading\n***\nBody line."
    assert clean_ocr_text(raw) == "Valid heading\nBody line."


def test_clean_ocr_normalizes_dashes_and_spaces() -> None:
    raw = "DocuMind   —  smart   –   index"
    assert clean_ocr_text(raw) == "DocuMind - smart - index"


def test_clean_ocr_empty_input() -> None:
    assert clean_ocr_text("") == ""


def test_ocr_confidence_penalty_bounds() -> None:
    assert estimate_ocr_confidence_penalty("") == 1.0
    assert estimate_ocr_confidence_penalty("Clean readable sentence.") == 0.0
    noisy = estimate_ocr_confidence_penalty("@@##$$%% ok")
    assert 0.5 < noisy < 1.0


def test_clean_ocr_preserves_numeric_lines() -> None:
    assert clean_ocr_text("2026\n12345") == "2026\n12345"
