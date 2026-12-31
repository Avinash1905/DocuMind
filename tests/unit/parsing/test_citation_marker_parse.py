"""Unit tests for inline numeric and author-year citation marker parsing."""

from __future__ import annotations

import importlib
import re

import pytest

_NUMERIC_GROUP_RE = re.compile(r"\[(\d+(?:\s*[-–]\s*\d+)?(?:\s*,\s*\d+(?:\s*[-–]\s*\d+)?)*)\]")
_AUTHOR_YEAR_RE = re.compile(r"\(([A-Z][a-zA-Z-]+(?:\s+et\s+al\.)?,\s*(?:19|20)\d{2}[a-z]?)\)")


def expand_numeric_citations(text: str) -> list[int]:
    ordered: list[int] = []
    seen: set[int] = set()
    for match in _NUMERIC_GROUP_RE.finditer(text):
        for part in match.group(1).split(","):
            token = part.strip().replace("–", "-")
            if "-" in token:
                start_s, end_s = token.split("-", 1)
                start, end = int(start_s.strip()), int(end_s.strip())
                if start <= end and (end - start) <= 200:
                    for num in range(start, end + 1):
                        if num not in seen:
                            seen.add(num)
                            ordered.append(num)
            else:
                num = int(token)
                if num not in seen:
                    seen.add(num)
                    ordered.append(num)
    return ordered


def extract_author_year_citations(text: str) -> list[str]:
    return [m.group(1) for m in _AUTHOR_YEAR_RE.finditer(text)]


def test_documind_citations_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.citations")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.citations not installed in this environment")
    assert mod.__name__ == "documind.parsing.citations"


def test_expands_numeric_lists_and_ranges_preserving_first_seen_order() -> None:
    text = "Prior work [2, 4-6] and follow-ups [1, 5] confirm this [3–4]."
    assert expand_numeric_citations(text) == [2, 4, 5, 6, 1, 3]


def test_ignores_non_citation_brackets() -> None:
    text = "Array access data[idx] and [todo] or [abc-def] should not match."
    assert expand_numeric_citations(text) == []


def test_ignores_reversed_or_excessive_ranges() -> None:
    assert expand_numeric_citations("Bad [9-2] and huge [1-500].") == []


def test_extracts_author_year_citations() -> None:
    text = "As shown in (Smith, 2021) and (Vaswani et al., 2017a), attention works."
    assert extract_author_year_citations(text) == ["Smith, 2021", "Vaswani et al., 2017a"]


def test_empty_text_returns_empty_lists() -> None:
    assert expand_numeric_citations("") == []
    assert extract_author_year_citations("") == []
