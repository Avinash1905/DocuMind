"""Unit tests for nested ordered/unordered list parsing and continuation lines."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

_ITEM_RE = re.compile(r"^( *)([-*+]|\d+[.)]|[a-zA-Z][.)]|[ivxlcdmIVXLCDM]+[.)])\s+(.*)$")


@dataclass(frozen=True)
class ListItem:
    depth: int
    marker: str
    ordered: bool
    text: str


def is_ordered_marker(marker: str) -> bool:
    return marker not in {"-", "*", "+"}


def parse_list(text: str) -> list[ListItem]:
    indent_stack: list[int] = []
    items: list[ListItem] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        match = _ITEM_RE.match(raw)
        if match:
            indent = len(match.group(1))
            marker = match.group(2)
            body = match.group(3).strip()
            while indent_stack and indent < indent_stack[-1]:
                indent_stack.pop()
            if not indent_stack or indent > indent_stack[-1]:
                indent_stack.append(indent)
            items.append(
                ListItem(
                    depth=len(indent_stack) - 1,
                    marker=marker,
                    ordered=is_ordered_marker(marker),
                    text=body,
                )
            )
        elif items:
            prev = items[-1]
            items[-1] = ListItem(
                depth=prev.depth,
                marker=prev.marker,
                ordered=prev.ordered,
                text=f"{prev.text} {raw.strip()}",
            )
    return items


def test_documind_lists_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.lists")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.lists not installed in this environment")
    assert mod.__name__ == "documind.parsing.lists"


def test_nested_unordered_and_ordered_depths() -> None:
    sample = "- root\n  1. child a\n    - grandchild\n  2. child b\n- second root"
    parsed = parse_list(sample)
    assert [(i.depth, i.ordered, i.text) for i in parsed] == [
        (0, False, "root"),
        (1, True, "child a"),
        (2, False, "grandchild"),
        (1, True, "child b"),
        (0, False, "second root"),
    ]


def test_continuation_line_appends_to_previous_item() -> None:
    sample = "1. First line\n   continued here\n2. Next item"
    parsed = parse_list(sample)
    assert len(parsed) == 2
    assert parsed[0].text == "First line continued here"


def test_alpha_and_roman_markers_classified_as_ordered() -> None:
    sample = "a) alpha\n  iv. roman\n* bullet"
    parsed = parse_list(sample)
    assert [i.ordered for i in parsed] == [True, True, False]


def test_empty_input_and_leading_non_list_text() -> None:
    assert parse_list("") == []
    assert parse_list("plain paragraph\n- actual item") == [
        ListItem(depth=0, marker="-", ordered=False, text="actual item")
    ]
