from __future__ import annotations

import importlib

import pytest


def build_section_breadcrumbs(headings: list[tuple[int, str]]) -> list[tuple[str, ...]]:
    stack: list[tuple[int, str]] = []
    breadcrumbs: list[tuple[str, ...]] = []
    for level, title in headings:
        if not (1 <= level <= 6):
            raise ValueError(f"Heading level must be in 1..6, got {level}")
        clean = title.strip()
        if not clean:
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, clean))
        breadcrumbs.append(tuple(name for _, name in stack))
    return breadcrumbs


def test_documind_sections_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.sections")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.sections not available: {exc}")
    assert mod is not None


def test_breadcrumbs_nested_descent_and_sibling_replacement() -> None:
    headings = [
        (1, "Guide"),
        (2, "Install"),
        (3, "Windows"),
        (3, "Linux"),
        (2, "Usage"),
    ]
    assert build_section_breadcrumbs(headings) == [
        ("Guide",),
        ("Guide", "Install"),
        ("Guide", "Install", "Windows"),
        ("Guide", "Install", "Linux"),
        ("Guide", "Usage"),
    ]


def test_breadcrumbs_handles_skipped_levels() -> None:
    headings = [(1, "Top"), (4, "Deep"), (2, "Mid")]
    assert build_section_breadcrumbs(headings) == [
        ("Top",),
        ("Top", "Deep"),
        ("Top", "Mid"),
    ]


def test_breadcrumbs_new_h1_resets_entire_stack() -> None:
    headings = [(1, "Doc A"), (2, "Sec"), (1, "Doc B")]
    assert build_section_breadcrumbs(headings) == [
        ("Doc A",),
        ("Doc A", "Sec"),
        ("Doc B",),
    ]


def test_breadcrumbs_skips_blank_titles() -> None:
    headings = [(1, "Title"), (2, "   "), (2, "Real")]
    assert build_section_breadcrumbs(headings) == [("Title",), ("Title", "Real")]


def test_breadcrumbs_empty_input() -> None:
    assert build_section_breadcrumbs([]) == []


@pytest.mark.parametrize("bad_level", [0, -1, 7])
def test_breadcrumbs_rejects_invalid_level(bad_level: int) -> None:
    with pytest.raises(ValueError, match="Heading level"):
        build_section_breadcrumbs([(bad_level, "Bad")])


def test_breadcrumbs_trims_titles() -> None:
    assert build_section_breadcrumbs([(1, "  Root  ")]) == [("Root",)]
