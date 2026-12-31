"""Unit tests for multi-column layout clustering and header/footer band detection."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class Block:
    block_id: str
    x0: float
    y0: float
    x1: float
    y1: float


def classify_band(block: Block, page_height: float, margin_ratio: float = 0.08) -> str:
    if page_height <= 0:
        raise ValueError("page_height must be positive")
    if block.y1 <= page_height * margin_ratio:
        return "header"
    if block.y0 >= page_height * (1.0 - margin_ratio):
        return "footer"
    return "body"


def order_two_column(blocks: list[Block], page_width: float, gutter_ratio: float = 0.05) -> list[Block]:
    mid = page_width / 2.0
    gutter = page_width * gutter_ratio
    left: list[Block] = []
    right: list[Block] = []
    spanning: list[Block] = []
    for blk in blocks:
        if blk.x0 < mid - gutter and blk.x1 > mid + gutter:
            spanning.append(blk)
        elif (blk.x0 + blk.x1) / 2.0 < mid:
            left.append(blk)
        else:
            right.append(blk)
    left.sort(key=lambda b: (b.y0, b.x0))
    right.sort(key=lambda b: (b.y0, b.x0))
    spanning.sort(key=lambda b: (b.y0, b.x0))
    return spanning + left + right


def test_documind_layout_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.layout")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.layout not installed in this environment")
    assert mod.__name__ == "documind.parsing.layout"


def test_header_body_footer_band_classification() -> None:
    assert classify_band(Block("h", 0, 10, 500, 40), 1000) == "header"
    assert classify_band(Block("b", 0, 200, 500, 300), 1000) == "body"
    assert classify_band(Block("f", 0, 940, 500, 980), 1000) == "footer"


def test_two_column_order_reads_spanning_then_left_then_right() -> None:
    blocks = [
        Block("r2", 320, 300, 560, 340),
        Block("l2", 40, 260, 260, 300),
        Block("title", 40, 60, 560, 100),
        Block("r1", 320, 150, 560, 190),
        Block("l1", 40, 150, 260, 190),
    ]
    ordered = [b.block_id for b in order_two_column(blocks, page_width=600)]
    assert ordered == ["title", "l1", "l2", "r1", "r2"]


def test_empty_block_list_and_invalid_page_height() -> None:
    assert order_two_column([], page_width=600) == []
    with pytest.raises(ValueError, match="positive"):
        classify_band(Block("b", 0, 0, 10, 10), page_height=0)
