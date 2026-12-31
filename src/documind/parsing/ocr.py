"""OCR adapter protocol, fallback engine, and hOCR XHTML parser."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Protocol
import xml.etree.ElementTree as ET


@dataclass(slots=True, frozen=True)
class BoundingBox:
    """Axis-aligned pixel bounding box."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    def union(self, other: BoundingBox) -> BoundingBox:
        """Return the smallest bounding box containing both boxes."""
        return BoundingBox(
            x0=min(self.x0, other.x0),
            y0=min(self.y0, other.y0),
            x1=max(self.x1, other.x1),
            y1=max(self.y1, other.y1),
        )


@dataclass(slots=True)
class OCRWord:
    """Single recognized token with bounding box and confidence in [0, 1]."""

    text: str
    bbox: BoundingBox
    confidence: float = 1.0


@dataclass(slots=True)
class OCRLine:
    """Ordered sequence of OCR words belonging to one visual line."""

    words: list[OCRWord] = field(default_factory=list)
    bbox: BoundingBox | None = None

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words if w.text)

    @property
    def confidence(self) -> float:
        if not self.words:
            return 0.0
        return sum(w.confidence for w in self.words) / len(self.words)


@dataclass(slots=True)
class OCRPage:
    """Structured OCR output for a single page."""

    page_number: int
    width: int
    height: int
    lines: list[OCRLine] = field(default_factory=list)
    language: str = "en"

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines if line.text)

    @property
    def mean_confidence(self) -> float:
        words = [w for line in self.lines for w in line.words]
        if not words:
            return 0.0
        return sum(w.confidence for w in words) / len(words)


class OCRAdapter(Protocol):
    """Protocol implemented by OCR backends."""

    def recognize(self, image_bytes: bytes, *, page_number: int = 1, language: str = "en") -> OCRPage:
        """Run OCR over raw image bytes and return an `OCRPage`."""
        ...


_BBOX_RE = re.compile(r"\bbbox\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)")
_CONF_RE = re.compile(r"\bx_wconf\s+(\d+(?:\.\d+)?)")
_LANG_RE = re.compile(r"\blang\s+([A-Za-z0-9_-]+)")


def _parse_title_props(title: str) -> tuple[BoundingBox | None, float | None, str | None]:
    bbox: BoundingBox | None = None
    conf: float | None = None
    lang: str | None = None
    bbox_match = _BBOX_RE.search(title)
    if bbox_match:
        bbox = BoundingBox(*(int(g) for g in bbox_match.groups()))
    conf_match = _CONF_RE.search(title)
    if conf_match:
        raw = float(conf_match.group(1))
        conf = max(0.0, min(1.0, raw / 100.0 if raw > 1.0 else raw))
    lang_match = _LANG_RE.search(title)
    if lang_match:
        lang = lang_match.group(1)
    return bbox, conf, lang


def _elem_text(elem: ET.Element) -> str:
    return " ".join("".join(elem.itertext()).split())


class HOCRParser:
    """Parse hOCR XHTML documents into structured `OCRPage` objects."""

    def parse(self, hocr_xml: str, *, default_language: str = "en") -> list[OCRPage]:
        """Parse an hOCR XML string and return all extracted pages."""
        root = ET.fromstring(hocr_xml)
        pages: list[OCRPage] = []
        page_elems = [el for el in root.iter() if "ocr_page" in el.attrib.get("class", "").split()]
        if not page_elems:
            page_elems = [root]

        for idx, page_el in enumerate(page_elems, start=1):
            p_bbox, _, p_lang = _parse_title_props(page_el.attrib.get("title", ""))
            lines = self._extract_lines(page_el)
            width = p_bbox.width if p_bbox else max((l.bbox.x1 for l in lines if l.bbox), default=0)
            height = p_bbox.height if p_bbox else max((l.bbox.y1 for l in lines if l.bbox), default=0)
            pages.append(
                OCRPage(
                    page_number=idx,
                    width=width,
                    height=height,
                    lines=lines,
                    language=p_lang or default_language,
                )
            )
        return pages

    def _extract_lines(self, page_el: ET.Element) -> list[OCRLine]:
        line_elems = [
            el
            for el in page_el.iter()
            if any(cls in {"ocr_line", "ocr_header", "ocr_caption", "ocr_textfloat"} for cls in el.attrib.get("class", "").split())
        ]
        if not line_elems:
            words = self._extract_words(page_el)
            return self.group_words_into_lines(words)

        lines: list[OCRLine] = []
        for line_el in line_elems:
            l_bbox, _, _ = _parse_title_props(line_el.attrib.get("title", ""))
            words = self._extract_words(line_el)
            if not words:
                text = _elem_text(line_el)
                if text and l_bbox:
                    words = [OCRWord(text=text, bbox=l_bbox, confidence=1.0)]
            if not words:
                continue
            words.sort(key=lambda w: w.bbox.x0)
            computed_bbox = l_bbox or self._union_boxes([w.bbox for w in words])
            lines.append(OCRLine(words=words, bbox=computed_bbox))
        return lines

    def _extract_words(self, container: ET.Element) -> list[OCRWord]:
        words: list[OCRWord] = []
        for el in container.iter():
            if "ocrx_word" not in el.attrib.get("class", "").split():
                continue
            text = _elem_text(el)
            if not text:
                continue
            bbox, conf, _ = _parse_title_props(el.attrib.get("title", ""))
            words.append(
                OCRWord(
                    text=text,
                    bbox=bbox or BoundingBox(0, 0, 0, 0),
                    confidence=conf if conf is not None else 1.0,
                )
            )
        return words

    @staticmethod
    def _union_boxes(boxes: list[BoundingBox]) -> BoundingBox | None:
        if not boxes:
            return None
        acc = boxes[0]
        for box in boxes[1:]:
            acc = acc.union(box)
        return acc

    def group_words_into_lines(self, words: list[OCRWord], y_tolerance: int = 8) -> list[OCRLine]:
        """Cluster free OCR words into horizontal lines sorted top-to-bottom."""
        if not words:
            return []
        ordered = sorted(words, key=lambda w: (w.bbox.y0, w.bbox.x0))
        groups: list[list[OCRWord]] = [[ordered[0]]]
        for word in ordered[1:]:
            current_y = groups[-1][0].bbox.y0
            if abs(word.bbox.y0 - current_y) <= y_tolerance:
                groups[-1].append(word)
            else:
                groups.append([word])
        lines: list[OCRLine] = []
        for group in groups:
            group.sort(key=lambda w: w.bbox.x0)
            lines.append(OCRLine(words=group, bbox=self._union_boxes([w.bbox for w in group])))
        return lines


class TextFallbackOCRAdapter:
    """Deterministic UTF-8 OCR adapter for embedded text or test fixtures."""

    def __init__(self, line_height: int = 18, char_width: int = 8) -> None:
        self.line_height = line_height
        self.char_width = char_width

    def recognize(self, image_bytes: bytes, *, page_number: int = 1, language: str = "en") -> OCRPage:
        decoded = image_bytes.decode("utf-8", errors="ignore")
        lines: list[OCRLine] = []
        max_x = 0
        y = 0
        for raw_line in decoded.splitlines():
            tokens = raw_line.split()
            if not tokens:
                y += self.line_height
                continue
            words: list[OCRWord] = []
            x = 0
            for tok in tokens:
                width = len(tok) * self.char_width
                words.append(OCRWord(text=tok, bbox=BoundingBox(x, y, x + width, y + self.line_height), confidence=0.99))
                x += width + self.char_width
            max_x = max(max_x, x)
            lines.append(OCRLine(words=words, bbox=BoundingBox(0, y, x, y + self.line_height)))
            y += self.line_height
        return OCRPage(page_number=page_number, width=max_x, height=y, lines=lines, language=language)


class OCRPipeline:
    """Coordinate an OCR adapter with optional low-confidence filtering."""

    def __init__(self, adapter: OCRAdapter, min_word_confidence: float = 0.0) -> None:
        self._adapter = adapter
        self._min_word_confidence = min_word_confidence

    def process_pages(self, pages: list[bytes], language: str = "en") -> list[OCRPage]:
        """Run OCR over multiple page payloads and filter low-confidence tokens."""
        results: list[OCRPage] = []
        for idx, payload in enumerate(pages, start=1):
            page = self._adapter.recognize(payload, page_number=idx, language=language)
            if self._min_word_confidence > 0.0:
                filtered_lines: list[OCRLine] = []
                for line in page.lines:
                    kept = [w for w in line.words if w.confidence >= self._min_word_confidence]
                    if kept:
                        filtered_lines.append(OCRLine(words=kept, bbox=line.bbox))
                page.lines = filtered_lines
            results.append(page)
        return results
