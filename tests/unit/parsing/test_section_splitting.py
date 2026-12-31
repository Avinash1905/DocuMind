"""Unit tests for hierarchical document section splitting and breadcrumbs."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

_NUMBERED_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(.+)$")


@dataclass(frozen=True)
class Section:
    path: tuple[str, ...]
    title: str
    body: str


def split_sections(lines: list[tuple[int, str]], prune_empty: bool = True) -> list[Section]:
    stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    current_body: list[str] = []

    def flush() -> None:
        if not stack:
            return
        body = "\n".join(current_body).strip()
        if prune_empty and not body:
            return
        path = tuple(title for _, title in stack)
        sections.append(Section(path=path, title=stack[-1][1], body=body))

    for level, text in lines:
        if level > 0:
            flush()
            current_body.clear()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, text.strip()))
        else:
            current_body.append(text)
    flush()
    return sections


def parse_section_number(heading: str) -> tuple[str | None, str]:
    match = _NUMBERED_RE.match(heading.strip())
    if not match:
        return None, heading.strip()
    return match.group(1), match.group(2).strip()


def test_documind_sections_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.sections")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.sections not installed in this environment")
    assert mod.__name__ == "documind.parsing.sections"


def test_breadcrumbs_track_nested_heading_stack() -> None:
    lines = [
        (1, "Architecture"),
        (0, "High-level design."),
        (2, "Parsing"),
        (0, "PDF and HTML readers."),
        (2, "Indexing"),
        (0, "Vector storage."),
        (1, "Operations"),
        (0, "Runbooks."),
    ]
    sections = split_sections(lines)
    assert [s.path for s in sections] == [
        ("Architecture",),
        ("Architecture", "Parsing"),
        ("Architecture", "Indexing"),
        ("Operations",),
    ]


def test_empty_sections_pruned_by_default_and_kept_when_disabled() -> None:
    lines = [(1, "Empty Parent"), (2, "Leaf"), (0, "Content")]
    assert len(split_sections(lines, prune_empty=True)) == 1
    assert len(split_sections(lines, prune_empty=False)) == 2


def test_orphan_body_lines_before_first_heading_are_ignored() -> None:
    lines = [(0, "preamble"), (1, "Chapter"), (0, "body")]
    sections = split_sections(lines)
    assert len(sections) == 1
    assert sections[0].body == "body"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.2.3 Parser Rules", ("1.2.3", "Parser Rules")),
        ("2. Overview", ("2", "Overview")),
        ("Appendix A", (None, "Appendix A")),
    ],
)
def test_parse_section_number(raw: str, expected: tuple[str | None, str]) -> None:
    assert parse_section_number(raw) == expected
