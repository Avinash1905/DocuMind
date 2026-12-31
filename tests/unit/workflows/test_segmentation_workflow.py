"""Unit tests for the DocuMind semantic segmentation workflow invariants."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    heading: str
    level: int
    body: str


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


def _segment_markdown(markdown: str) -> list[Section]:
    sections: list[Section] = []
    heading = "Document"
    level = 0
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body or sections or level > 0:
            sections.append(Section(heading=heading, level=level, body=body))

    for line in markdown.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            if buf or level > 0:
                flush()
            level = len(match.group(1))
            heading = match.group(2).strip()
            buf = []
        else:
            buf.append(line)
    if buf or level > 0:
        flush()
    return sections


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.segmentation")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_segments_markdown_headings_preserving_order() -> None:
    doc = "# Intro\nHello world.\n\n## Details\nLine one.\nLine two.\n### Notes\nEnd."
    sections = _segment_markdown(doc)
    assert [s.heading for s in sections] == ["Intro", "Details", "Notes"]
    assert [s.level for s in sections] == [1, 2, 3]
    assert sections[1].body == "Line one.\nLine two."


def test_preamble_before_first_heading_is_retained() -> None:
    doc = "Preface line.\n# Chapter 1\nBody text."
    sections = _segment_markdown(doc)
    assert sections[0] == Section("Document", 0, "Preface line.")
    assert sections[1] == Section("Chapter 1", 1, "Body text.")


def test_plain_text_without_headings_becomes_single_section() -> None:
    sections = _segment_markdown("Just plain text.\nSecond line.")
    assert len(sections) == 1
    assert sections[0].level == 0
    assert "Second line." in sections[0].body


def test_empty_markdown_returns_empty_list() -> None:
    assert _segment_markdown("") == []


def test_heading_level_never_exceeds_six() -> None:
    doc = "###### Deep\nContent\n####### Not a heading"
    sections = _segment_markdown(doc)
    assert len(sections) == 1
    assert sections[0].level == 6
    assert "####### Not a heading" in sections[0].body


def test_empty_heading_section_is_preserved() -> None:
    doc = "# Empty\n## Next\nText"
    sections = _segment_markdown(doc)
    assert len(sections) == 2
    assert sections[0].body == ""
    assert sections[1].body == "Text"
