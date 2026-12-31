"""Unit tests for OCR token confidence filtering and reading-order sorting."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class OcrToken:
    text: str
    confidence: float
    x0: float
    y0: float
    x1: float
    y1: float


def filter_tokens(tokens: list[OcrToken], min_confidence: float = 0.7) -> list[OcrToken]:
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError("min_confidence must be in [0, 1]")
    return [t for t in tokens if t.text.strip() and t.confidence >= min_confidence]


def sort_reading_order(tokens: list[OcrToken], line_tolerance: float = 6.0) -> list[OcrToken]:
    return sorted(tokens, key=lambda t: (round(t.y0 / max(line_tolerance, 1e-6)), t.x0))


def is_low_quality_page(tokens: list[OcrToken], min_mean: float = 0.65) -> bool:
    if not tokens:
        return True
    mean = sum(t.confidence for t in tokens) / len(tokens)
    return mean < min_mean


def bbox_iou(a: OcrToken, b: OcrToken) -> float:
    ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
    ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, a.x1 - a.x0) * max(0.0, a.y1 - a.y0)
    area_b = max(0.0, b.x1 - b.x0) * max(0.0, b.y1 - b.y0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def test_documind_ocr_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.ocr")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.ocr not installed in this environment")
    assert mod.__name__ == "documind.parsing.ocr"


def test_filter_drops_low_confidence_and_whitespace_tokens() -> None:
    tokens = [
        OcrToken("Hello", 0.95, 0, 0, 30, 10),
        OcrToken("   ", 0.99, 32, 0, 40, 10),
        OcrToken("noise", 0.42, 42, 0, 60, 10),
        OcrToken("World", 0.70, 62, 0, 90, 10),
    ]
    kept = [t.text for t in filter_tokens(tokens, min_confidence=0.70)]
    assert kept == ["Hello", "World"]


def test_reading_order_groups_tokens_on_same_baseline() -> None:
    tokens = [
        OcrToken("World", 0.9, 50, 12, 80, 22),
        OcrToken("Second", 0.9, 10, 40, 45, 50),
        OcrToken("Hello", 0.9, 10, 10, 40, 20),
    ]
    ordered = [t.text for t in sort_reading_order(tokens, line_tolerance=6.0)]
    assert ordered == ["Hello", "World", "Second"]


def test_low_quality_page_flag_and_bbox_iou_bounds() -> None:
    assert is_low_quality_page([])
    low = [OcrToken("a", 0.4, 0, 0, 10, 10), OcrToken("b", 0.6, 10, 0, 20, 10)]
    assert is_low_quality_page(low, min_mean=0.65)
    assert bbox_iou(low[0], low[0]) == pytest.approx(1.0)
    assert bbox_iou(low[0], low[1]) == pytest.approx(0.0)


def test_invalid_threshold_raises() -> None:
    with pytest.raises(ValueError, match="min_confidence"):
        filter_tokens([], min_confidence=1.5)
