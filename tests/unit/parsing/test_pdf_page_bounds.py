"""Unit tests for PDF page bounds, rotation clamping, and media-box invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class MediaBox:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


def normalize_rotation(angle: int) -> int:
    snapped = (round(angle / 90) * 90) % 360
    return snapped


def normalize_media_box(box: MediaBox) -> MediaBox:
    x0, x1 = sorted((box.x0, box.x1))
    y0, y1 = sorted((box.y0, box.y1))
    return MediaBox(x0=x0, y0=y0, x1=x1, y1=y1)


def is_valid_page_range(start: int, end: int, total_pages: int) -> bool:
    if total_pages <= 0:
        return False
    return 1 <= start <= end <= total_pages


def clamp_page_window(start: int, end: int, total_pages: int) -> tuple[int, int]:
    if total_pages <= 0:
        raise ValueError("total_pages must be positive")
    clamped_start = max(1, min(start, total_pages))
    clamped_end = max(clamped_start, min(end, total_pages))
    return clamped_start, clamped_end


def is_blank_page(text: str, image_count: int, min_chars: int = 1) -> bool:
    return image_count <= 0 and len(text.strip()) < min_chars


def test_documind_pdf_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.pdf")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.pdf not installed in this environment")
    assert mod.__name__ == "documind.parsing.pdf"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(0, 0), (90, 90), (-90, 270), (360, 0), (450, 90), (185, 180), (-180, 180)],
)
def test_normalize_rotation_quadrants(raw: int, expected: int) -> None:
    assert normalize_rotation(raw) == expected


def test_normalize_media_box_inverted_coords() -> None:
    box = normalize_media_box(MediaBox(612.0, 792.0, 0.0, 0.0))
    assert box == MediaBox(0.0, 0.0, 612.0, 792.0)
    assert box.width == 612.0
    assert box.height == 792.0


def test_page_range_validation_edges() -> None:
    assert is_valid_page_range(1, 5, 5)
    assert not is_valid_page_range(0, 3, 5)
    assert not is_valid_page_range(4, 2, 5)
    assert not is_valid_page_range(1, 6, 5)
    assert not is_valid_page_range(1, 1, 0)


def test_clamp_page_window_bounds() -> None:
    assert clamp_page_window(-3, 99, 10) == (1, 10)
    assert clamp_page_window(8, 3, 10) == (8, 8)
    with pytest.raises(ValueError, match="positive"):
        clamp_page_window(1, 2, 0)


def test_blank_page_detection() -> None:
    assert is_blank_page("   \n\t ", 0)
    assert not is_blank_page("   ", 1)
    assert not is_blank_page("Title", 0)
    assert is_blank_page("ab", 0, min_chars=5)
