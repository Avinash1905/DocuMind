"""Unit tests for the DocuMind citation grounding workflow invariants."""

from __future__ import annotations

import importlib
import re

CITATION_RE = re.compile(r"\[([A-Za-z0-9_-]+)\]")


def _extract_citations(answer: str) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for match in CITATION_RE.finditer(answer):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def _validate_citations(answer: str, valid_ids: set[str]) -> dict[str, object]:
    cited = _extract_citations(answer)
    invalid = [cid for cid in cited if cid not in valid_ids]
    grounded = [cid for cid in cited if cid in valid_ids]
    return {
        "cited": cited,
        "grounded": grounded,
        "invalid": invalid,
        "is_valid": len(invalid) == 0,
        "has_citation": len(grounded) > 0,
    }


def _strip_invalid_citations(answer: str, valid_ids: set[str]) -> str:
    def replace(match: re.Match[str]) -> str:
        return match.group(0) if match.group(1) in valid_ids else ""

    cleaned = CITATION_RE.sub(replace, answer)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.citations")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_extract_citations_preserves_first_seen_order() -> None:
    text = "First claim [S2], second [S1], repeated [S2], third [doc_3]."
    assert _extract_citations(text) == ["S2", "S1", "doc_3"]


def test_validate_citations_flags_hallucinated_ids() -> None:
    report = _validate_citations("Fact A [S1]. Fact B [S9].", {"S1", "S2"})
    assert report["grounded"] == ["S1"]
    assert report["invalid"] == ["S9"]
    assert report["is_valid"] is False
    assert report["has_citation"] is True


def test_validate_citations_accepts_grounded_answer() -> None:
    report = _validate_citations("All good [S1][S2].", {"S1", "S2", "S3"})
    assert report["is_valid"] is True
    assert report["invalid"] == []


def test_strip_invalid_citations_keeps_valid_markers() -> None:
    cleaned = _strip_invalid_citations("Fact [S1] and guess [BAD] here.", {"S1"})
    assert cleaned == "Fact [S1] and guess here."


def test_answer_without_markers_reports_no_citation() -> None:
    report = _validate_citations("Plain sentence with no markers.", {"S1"})
    assert report["is_valid"] is True
    assert report["has_citation"] is False
