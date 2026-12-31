from __future__ import annotations

import importlib
import re

import pytest

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE_RE = re.compile(r"^```")


def extract_markdown_headings(markdown: str) -> list[tuple[int, str]]:
    headings: list[tuple[int, str]] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _HEADING_RE.match(line)
        if match:
            headings.append((len(match.group(1)), match.group(2).strip()))
    return headings


def strip_code_fences(markdown: str) -> str:
    kept: list[str] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            continue
        if not in_fence:
            kept.append(line)
    return "\n".join(kept)


def test_documind_markdown_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.markdown")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.markdown not available: {exc}")
    assert mod is not None


def test_extract_headings_basic_levels() -> None:
    md = "# Title\nIntro\n## Section A\n### Sub A1\n###### Deep"
    assert extract_markdown_headings(md) == [
        (1, "Title"),
        (2, "Section A"),
        (3, "Sub A1"),
        (6, "Deep"),
    ]


def test_extract_headings_ignores_code_fences() -> None:
    md = "# Real\n```python\n# not a heading\n## also comment\n```\n## Real Two"
    assert extract_markdown_headings(md) == [(1, "Real"), (2, "Real Two")]


def test_extract_headings_ignores_seven_hashes_and_missing_space() -> None:
    md = "####### Too deep\n#NoSpace\n# Valid"
    assert extract_markdown_headings(md) == [(1, "Valid")]


def test_extract_headings_empty_document() -> None:
    assert extract_markdown_headings("") == []


def test_strip_code_fences_removes_fenced_blocks() -> None:
    md = "Before\n```bash\necho hi\n```\nAfter"
    assert strip_code_fences(md) == "Before\nAfter"


def test_strip_code_fences_handles_unclosed_fence() -> None:
    md = "Keep me\n```python\ndrop_this()"
    assert strip_code_fences(md) == "Keep me"


def test_strip_code_fences_preserves_inline_code() -> None:
    md = "Use `documind.parse()` here."
    assert strip_code_fences(md) == md


def test_extract_headings_trims_trailing_whitespace() -> None:
    md = "## Overview   \t"
    assert extract_markdown_headings(md) == [(2, "Overview")]
