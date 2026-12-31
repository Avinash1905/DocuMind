"""Unit tests for grounded answer verification and citation bounds checking."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CITE_ID_RE = re.compile(r"\[(\d+)\]")
_STOPWORDS = frozenset({"the", "a", "an", "is", "are", "was", "of", "in", "to", "and"})


@dataclass(frozen=True)
class GroundingReport:
    grounded: bool
    overlap_ratio: float
    invalid_citations: list[int]


def content_tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def verify_grounding(
    answer: str,
    sources: list[str],
    min_overlap: float = 0.6,
) -> GroundingReport:
    if not sources:
        return GroundingReport(grounded=False, overlap_ratio=0.0, invalid_citations=[])
    cited = [int(m.group(1)) for m in _CITE_ID_RE.finditer(answer)]
    invalid = sorted({cid for cid in cited if not (1 <= cid <= len(sources))})
    ans_tokens = content_tokens(_CITE_ID_RE.sub(" ", answer))
    if not ans_tokens:
        return GroundingReport(grounded=False, overlap_ratio=0.0, invalid_citations=invalid)
    src_tokens: set[str] = set()
    for src in sources:
        src_tokens.update(content_tokens(src))
    overlap = len(ans_tokens & src_tokens) / len(ans_tokens)
    is_grounded = overlap >= min_overlap and not invalid
    return GroundingReport(grounded=is_grounded, overlap_ratio=overlap, invalid_citations=invalid)


def test_documind_grounding_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.grounding")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.grounding not installed in this environment")
    assert mod.__name__ == "documind.knowledge.grounding"


def test_supported_answer_with_valid_citation_is_grounded() -> None:
    sources = ["DocuMind parses PDF tables and HTML pages accurately."]
    answer = "DocuMind parses PDF tables accurately [1]."
    report = verify_grounding(answer, sources, min_overlap=0.8)
    assert report.grounded is True
    assert report.overlap_ratio == pytest.approx(1.0)
    assert report.invalid_citations == []


def test_out_of_bounds_citation_marks_answer_ungrounded() -> None:
    sources = ["Latency dropped by 40 percent after caching."]
    answer = "Latency dropped by 40 percent [2]."
    report = verify_grounding(answer, sources, min_overlap=0.7)
    assert report.grounded is False
    assert report.invalid_citations == [2]


def test_hallucinated_claim_fails_overlap_threshold() -> None:
    sources = ["The parser supports UTF-8 and Latin-1 encodings."]
    answer = "Revenue tripled in Europe during Q4."
    report = verify_grounding(answer, sources, min_overlap=0.6)
    assert report.grounded is False
    assert report.overlap_ratio == pytest.approx(0.0)


def test_empty_context_or_empty_answer_is_refused() -> None:
    assert verify_grounding("Any claim [1].", [], min_overlap=0.5).grounded is False
    assert verify_grounding("   [1] ", ["Some source text."], min_overlap=0.5).grounded is False
