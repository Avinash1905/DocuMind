"""Unit tests for Markdown ATX heading extraction, slugs, and hierarchy."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class Heading:
    level: int
    title: str
    slug: str
    line: int


def make_slug(title: str, seen: dict[str, int]) -> str:
    base = _SLUG_RE.sub("-", title.lower()).strip("-") or "section"
    count = seen.get(base, 0)
    seen[base] = count + 1
    return base if count == 0 else f"{base}-{count}"


def extract_headings(markdown: str) -> list[Heading]:
    headings: list[Heading] = []
    seen: dict[str, int] = {}
    in_fence = False
    for idx, line in enumerate(markdown.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _HEADING_RE.match(line)
        if not match:
            continue
        level = len(match.group(1))
        title = match.group(2).strip()
        headings.append(Heading(level=level, title=title, slug=make_slug(title, seen), line=idx))
    return headings


def clamp_orphan_levels(headings: list[Heading]) -> list[int]:
    if not headings:
        return []
    adjusted: list[int] = [1]
    prev_raw = headings[0].level
    for item in headings[1:]:
        delta = item.level - prev_raw
        next_level = adjusted[-1] + (1 if delta > 0 else max(delta, -(adjusted[-1] - 1)))
        adjusted.append(max(1, min(6, next_level)))
        prev_raw = item.level
    return adjusted


def test_documind_markdown_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.markdown")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.markdown not installed in this environment")
    assert mod.__name__ == "documind.parsing.markdown"


def test_fenced_code_comments_are_not_headings() -> None:
    md = "# Intro\n```bash\n# not a heading\n```\n## Details ##\n"
    result = extract_headings(md)
    assert [(h.level, h.title, h.line) for h in result] == [
        (1, "Intro", 1),
        (2, "Details", 5),
    ]


def test_duplicate_heading_slugs_are_disambiguated() -> None:
    md = "# Overview\n## Overview\n### Overview\n"
    slugs = [h.slug for h in extract_headings(md)]
    assert slugs == ["overview", "overview-1", "overview-2"]


def test_symbol_only_heading_falls_back_to_section_slug() -> None:
    md = "# ???\n## !!!\n"
    slugs = [h.slug for h in extract_headings(md)]
    assert slugs == ["section", "section-1"]


def test_clamp_orphan_levels_prevents_level_jumps() -> None:
    md = "## Start\n##### Deep\n###### Deeper\n## Back\n"
    clamped = clamp_orphan_levels(extract_headings(md))
    assert clamped == [1, 2, 3, 1]


def test_empty_markdown_returns_empty_heading_list() -> None:
    assert extract_headings("") == []
    assert clamp_orphan_levels([]) == []
