"""Geometric layout segmentation and multi-column reading-order engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
import statistics


class BlockType(str, Enum):
    """Semantic classification assigned to a page layout block."""

    HEADER = "header"
    FOOTER = "footer"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    CAPTION = "caption"
    TABLE = "table"


@dataclass(slots=True)
class LayoutBlock:
    """Positioned text block on a document page."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float = 11.0
    block_type: BlockType = BlockType.PARAGRAPH
    column: int = 0
    order: int = 0

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0


@dataclass(slots=True)
class PageLayout:
    """Segmented, reading-order-sorted layout for one page."""

    page_number: int
    width: float
    height: float
    blocks: list[LayoutBlock] = field(default_factory=list)
    column_count: int = 1

    def to_markdown(self) -> str:
        """Render ordered body blocks into simple Markdown."""
        parts: list[str] = []
        for block in self.blocks:
            if block.block_type in {BlockType.HEADER, BlockType.FOOTER}:
                continue
            if block.block_type == BlockType.HEADING:
                parts.append(f"## {block.text}")
            elif block.block_type == BlockType.LIST_ITEM:
                cleaned = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", block.text)
                parts.append(f"- {cleaned}")
            elif block.block_type == BlockType.CAPTION:
                parts.append(f"*{block.text}*")
            else:
                parts.append(block.text)
        return "\n\n".join(parts)


class LayoutEngine:
    """Classify blocks and sort them into human reading order via XY-cut."""

    _LIST_RE = re.compile(r"^(?:[-*•]|\d+[.)]|[a-z][.)])\s+")
    _CAPTION_RE = re.compile(r"^(?:figure|fig\.|table|chart)\s+\d+[:.\s-]", re.IGNORECASE)
    _TABLE_ROW_RE = re.compile(r"(?:\s{2,}|\||\t)")

    def __init__(
        self,
        header_ratio: float = 0.08,
        footer_ratio: float = 0.92,
        min_gutter: float = 18.0,
        heading_scale: float = 1.2,
    ) -> None:
        self.header_ratio = header_ratio
        self.footer_ratio = footer_ratio
        self.min_gutter = min_gutter
        self.heading_scale = heading_scale

    def segment(
        self,
        blocks: list[LayoutBlock],
        *,
        page_number: int = 1,
        page_width: float = 612.0,
        page_height: float = 792.0,
    ) -> PageLayout:
        """Classify block types, detect columns, and assign reading order."""
        if not blocks:
            return PageLayout(page_number=page_number, width=page_width, height=page_height)

        body_font = self._estimate_body_font(blocks)
        for block in blocks:
            block.block_type = self._classify_block(block, page_height, body_font)

        headers = sorted(
            (b for b in blocks if b.block_type == BlockType.HEADER),
            key=lambda b: (b.y0, b.x0),
        )
        footers = sorted(
            (b for b in blocks if b.block_type == BlockType.FOOTER),
            key=lambda b: (b.y0, b.x0),
        )
        body = [b for b in blocks if b.block_type not in {BlockType.HEADER, BlockType.FOOTER}]

        ordered_body, col_count = self._xy_order(body)
        ordered = [*headers, *ordered_body, *footers]
        for idx, block in enumerate(ordered):
            block.order = idx

        return PageLayout(
            page_number=page_number,
            width=page_width,
            height=page_height,
            blocks=ordered,
            column_count=col_count,
        )

    def merge_lines(self, lines: list[LayoutBlock], max_gap_ratio: float = 1.4) -> list[LayoutBlock]:
        """Merge vertically adjacent lines with similar alignment and font size."""
        if not lines:
            return []
        ordered = sorted(lines, key=lambda b: (round(b.x0 / 16), b.y0))
        merged: list[LayoutBlock] = [
            LayoutBlock(
                text=ordered[0].text,
                x0=ordered[0].x0,
                y0=ordered[0].y0,
                x1=ordered[0].x1,
                y1=ordered[0].y1,
                font_size=ordered[0].font_size,
            )
        ]
        for line in ordered[1:]:
            prev = merged[-1]
            vertical_gap = line.y0 - prev.y1
            same_col = abs(line.x0 - prev.x0) <= 24.0
            similar_font = abs(line.font_size - prev.font_size) <= 1.0
            if (
                same_col
                and similar_font
                and -2.0 <= vertical_gap <= prev.font_size * max_gap_ratio
                and not self._LIST_RE.match(line.text)
            ):
                prev.text = f"{prev.text} {line.text}".strip()
                prev.x0 = min(prev.x0, line.x0)
                prev.x1 = max(prev.x1, line.x1)
                prev.y1 = max(prev.y1, line.y1)
            else:
                merged.append(
                    LayoutBlock(
                        text=line.text,
                        x0=line.x0,
                        y0=line.y0,
                        x1=line.x1,
                        y1=line.y1,
                        font_size=line.font_size,
                    )
                )
        return merged

    def _estimate_body_font(self, blocks: list[LayoutBlock]) -> float:
        sizes = [b.font_size for b in blocks if len(b.text) >= 12]
        if not sizes:
            sizes = [b.font_size for b in blocks]
        return float(statistics.median(sizes)) if sizes else 11.0

    def _classify_block(self, block: LayoutBlock, page_height: float, body_font: float) -> BlockType:
        text = block.text.strip()
        if page_height > 0 and block.y1 <= page_height * self.header_ratio:
            return BlockType.HEADER
        if page_height > 0 and block.y0 >= page_height * self.footer_ratio:
            return BlockType.FOOTER
        if self._CAPTION_RE.match(text):
            return BlockType.CAPTION
        if self._LIST_RE.match(text):
            return BlockType.LIST_ITEM
        if self._looks_like_table(text):
            return BlockType.TABLE
        if block.font_size >= body_font * self.heading_scale and len(text) <= 160:
            return BlockType.HEADING
        return BlockType.PARAGRAPH

    def _looks_like_table(self, text: str) -> bool:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) < 2:
            return False
        delimited = sum(1 for ln in lines if len(self._TABLE_ROW_RE.split(ln.strip())) >= 3)
        return delimited >= max(2, len(lines) // 2)

    def _xy_order(self, blocks: list[LayoutBlock]) -> tuple[list[LayoutBlock], int]:
        if len(blocks) <= 1:
            return list(blocks), 1

        # Try vertical split (column gutter) across the region first.
        x_spans = sorted((b.x0, b.x1) for b in blocks)
        merged_x: list[tuple[float, float]] = [x_spans[0]]
        for x0, x1 in x_spans[1:]:
            prev_x0, prev_x1 = merged_x[-1]
            if x0 <= prev_x1 + self.min_gutter:
                merged_x[-1] = (prev_x0, max(prev_x1, x1))
            else:
                merged_x.append((x0, x1))

        if len(merged_x) > 1:
            result: list[LayoutBlock] = []
            for col_idx, (col_x0, col_x1) in enumerate(merged_x):
                col_blocks = [
                    b for b in blocks if col_x0 <= b.center_x <= col_x1
                ]
                for b in col_blocks:
                    b.column = col_idx
                sub_ordered, _ = self._xy_order(col_blocks)
                result.extend(sub_ordered)
            return result, len(merged_x)

        # Otherwise split horizontally into bands separated by vertical gaps.
        y_spans = sorted((b.y0, b.y1) for b in blocks)
        merged_y: list[tuple[float, float]] = [y_spans[0]]
        for y0, y1 in y_spans[1:]:
            prev_y0, prev_y1 = merged_y[-1]
            if y0 <= prev_y1 + 6.0:
                merged_y[-1] = (prev_y0, max(prev_y1, y1))
            else:
                merged_y.append((y0, y1))

        if len(merged_y) > 1:
            result = []
            max_cols = 1
            for band_y0, band_y1 in merged_y:
                band_blocks = [
                    b for b in blocks if band_y0 <= (b.y0 + b.y1) / 2.0 <= band_y1
                ]
                sub_ordered, sub_cols = self._xy_order(band_blocks)
                max_cols = max(max_cols, sub_cols)
                result.extend(sub_ordered)
            return result, max_cols

        return sorted(blocks, key=lambda b: (b.y0, b.x0)), 1
