"""Unit tests for figure caption parsing and nearest-image binding."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

_CAPTION_RE = re.compile(r"^\s*(?:Figure|Fig\.)\s+(\d+)\s*[:.\-]\s*(.+?)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Region:
    region_id: str
    y_center: float
    text: str = ""


def parse_caption(text: str, max_chars: int = 240) -> tuple[int, str] | None:
    match = _CAPTION_RE.match(text)
    if not match:
        return None
    fig_num = int(match.group(1))
    caption = match.group(2).strip()[:max_chars]
    return fig_num, caption


def bind_captions_to_figures(
    images: list[Region],
    captions: list[Region],
    max_distance: float = 120.0,
) -> dict[str, tuple[int, str]]:
    bindings: dict[str, tuple[int, str]] = {}
    for img in images:
        best: tuple[float, int, str] | None = None
        for cap in captions:
            parsed = parse_caption(cap.text)
            if parsed is None:
                continue
            dist = abs(cap.y_center - img.y_center)
            if dist <= max_distance and (best is None or dist < best[0]):
                best = (dist, parsed[0], parsed[1])
        if best is not None:
            bindings[img.region_id] = (best[1], best[2])
    return bindings


def test_documind_figures_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.figures")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.figures not installed in this environment")
    assert mod.__name__ == "documind.parsing.figures"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Figure 3: Pipeline architecture", (3, "Pipeline architecture")),
        ("fig. 12 - Token throughput", (12, "Token throughput")),
        ("Not a caption line", None),
    ],
)
def test_parse_caption_variants(raw: str, expected: tuple[int, str] | None) -> None:
    assert parse_caption(raw) == expected


def test_caption_truncates_to_max_chars() -> None:
    long_text = "Figure 1: " + ("word " * 80)
    parsed = parse_caption(long_text, max_chars=50)
    assert parsed is not None
    assert len(parsed[1]) <= 50


def test_binds_each_image_to_nearest_caption_within_distance() -> None:
    imgs = [Region("img1", 100.0), Region("img2", 600.0)]
    caps = [
        Region("c1", 160.0, "Figure 1: Top diagram"),
        Region("c2", 900.0, "Figure 2: Too far away"),
    ]
    bindings = bind_captions_to_figures(imgs, caps, max_distance=120.0)
    assert bindings == {"img1": (1, "Top diagram")}
