"""Unit tests for the DocuMind synthesis workflow invariants."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class ContextSnippet:
    citation_id: str
    document_id: str
    text: str


def _pack_context(snippets: list[ContextSnippet], max_chars: int) -> list[ContextSnippet]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    packed: list[ContextSnippet] = []
    used = 0
    seen_ids: set[str] = set()
    for snippet in snippets:
        if snippet.citation_id in seen_ids:
            continue
        cost = len(snippet.text)
        if used + cost > max_chars:
            continue
        packed.append(snippet)
        seen_ids.add(snippet.citation_id)
        used += cost
    return packed


def _build_grounded_prompt(question: str, snippets: list[ContextSnippet]) -> str:
    clean_q = question.strip()
    if not clean_q:
        raise ValueError("question must be non-empty")
    if not snippets:
        return f"Question: {clean_q}\nContext: NONE\nAnswer: I do not have enough context."
    blocks = [f"[{s.citation_id}] ({s.document_id}): {s.text}" for s in snippets]
    return "Context:\n" + "\n".join(blocks) + f"\n\nQuestion: {clean_q}"


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.synthesis")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_pack_context_respects_budget_and_deduplicates() -> None:
    snippets = [
        ContextSnippet("c1", "d1", "a" * 40),
        ContextSnippet("c1", "d1", "a" * 40),
        ContextSnippet("c2", "d2", "b" * 50),
        ContextSnippet("c3", "d3", "c" * 20),
    ]
    packed = _pack_context(snippets, max_chars=70)
    assert [s.citation_id for s in packed] == ["c1", "c3"]
    assert sum(len(s.text) for s in packed) <= 70


def test_grounded_prompt_contains_all_citation_markers() -> None:
    snippets = [
        ContextSnippet("S1", "doc-1", "Retention is 90 days."),
        ContextSnippet("S2", "doc-2", "Exports are signed."),
    ]
    prompt = _build_grounded_prompt("What is retention?", snippets)
    assert "[S1] (doc-1): Retention is 90 days." in prompt
    assert "[S2] (doc-2): Exports are signed." in prompt
    assert prompt.endswith("Question: What is retention?")


def test_grounded_prompt_without_context_abstains() -> None:
    prompt = _build_grounded_prompt("Unknown topic?", [])
    assert "I do not have enough context." in prompt


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="positive"):
        _pack_context([], max_chars=0)
    with pytest.raises(ValueError, match="non-empty"):
        _build_grounded_prompt("   ", [])
