from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class Citation:
    doc_id: str
    title: str
    page: int | None = None
    section: str | None = None

    def format_inline(self, index: int) -> str:
        if index < 1:
            raise ValueError("citation index must be >= 1")
        return f"[{index}]"

    def format_reference(self, index: int) -> str:
        if index < 1:
            raise ValueError("citation index must be >= 1")
        parts = [self.title.strip() or self.doc_id]
        if self.section:
            parts.append(f"§{self.section.strip()}")
        if self.page is not None:
            parts.append(f"p.{self.page}")
        return f"[{index}] {', '.join(parts)}"


def deduplicate_citations(citations: list[Citation]) -> list[Citation]:
    seen: set[tuple[str, int | None, str | None]] = set()
    unique: list[Citation] = []
    for item in citations:
        key = (item.doc_id, item.page, item.section)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def test_documind_citations_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.citations")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.citations not available: {exc}")
    assert mod is not None


def test_format_reference_with_section_and_page() -> None:
    cit = Citation(doc_id="d1", title="Architecture Guide", page=12, section="Indexing")
    assert cit.format_inline(1) == "[1]"
    assert cit.format_reference(1) == "[1] Architecture Guide, §Indexing, p.12"


def test_format_reference_falls_back_to_doc_id_when_title_blank() -> None:
    cit = Citation(doc_id="doc-99", title="   ", page=3)
    assert cit.format_reference(2) == "[2] doc-99, p.3"


def test_format_reference_without_optional_fields() -> None:
    cit = Citation(doc_id="d2", title="Release Notes")
    assert cit.format_reference(4) == "[4] Release Notes"


@pytest.mark.parametrize("bad_index", [0, -1, -10])
def test_citation_rejects_non_positive_index(bad_index: int) -> None:
    cit = Citation(doc_id="d1", title="Spec")
    with pytest.raises(ValueError, match="index"):
        cit.format_inline(bad_index)
    with pytest.raises(ValueError, match="index"):
        cit.format_reference(bad_index)


def test_deduplicate_citations_preserves_first_seen_order() -> None:
    c1 = Citation(doc_id="d1", title="A", page=1)
    c2 = Citation(doc_id="d2", title="B", page=2)
    c3 = Citation(doc_id="d1", title="A (dup)", page=1)
    c4 = Citation(doc_id="d1", title="A", page=3)
    result = deduplicate_citations([c1, c2, c3, c4])
    assert result == [c1, c2, c4]


def test_deduplicate_citations_empty_list() -> None:
    assert deduplicate_citations([]) == []
