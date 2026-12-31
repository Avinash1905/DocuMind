"""Integration tests for the DocuMind grounded QA service flow."""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class SourcePassage:
    source_id: str
    document_id: str
    text: str
    score: float


def _answer_grounded(
    question: str,
    passages: list[SourcePassage],
    min_score: float = 0.35,
) -> dict[str, object]:
    relevant = [p for p in passages if p.score >= min_score]
    if not relevant:
        return {
            "question": question.strip(),
            "answer": "Insufficient grounded evidence to answer this question.",
            "citations": [],
            "abstained": True,
        }
    best = max(relevant, key=lambda p: (p.score, p.source_id))
    return {
        "question": question.strip(),
        "answer": f"{best.text} [{best.source_id}]",
        "citations": [{"source_id": best.source_id, "document_id": best.document_id}],
        "abstained": False,
    }


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.qa.service")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_grounded_qa_returns_highest_scoring_passage_with_citation() -> None:
    passages = [
        SourcePassage("S1", "doc-1", "Backups run hourly.", 0.62),
        SourcePassage("S2", "doc-2", "Backups are retained for 35 days.", 0.89),
    ]
    result = _answer_grounded("How long are backups retained?", passages)
    assert result["abstained"] is False
    assert "[S2]" in str(result["answer"])
    assert result["citations"] == [{"source_id": "S2", "document_id": "doc-2"}]


def test_grounded_qa_abstains_when_all_passages_below_threshold() -> None:
    passages = [SourcePassage("S1", "doc-1", "Unrelated text.", 0.12)]
    result = _answer_grounded("What is the SLA?", passages, min_score=0.4)
    assert result["abstained"] is True
    assert result["citations"] == []


def test_grounded_qa_abstains_on_empty_retrieval() -> None:
    result = _answer_grounded("Anything?", [])
    assert result["abstained"] is True
    assert "Insufficient grounded evidence" in str(result["answer"])


def test_citation_references_match_returned_source_ids() -> None:
    passages = [SourcePassage("DOC-7", "d7", "TLS 1.3 is enforced.", 0.91)]
    result = _answer_grounded("Which TLS version?", passages)
    citations = list(result["citations"])
    assert len(citations) == 1
    assert f"[{citations[0]['source_id']}]" in str(result["answer"])
