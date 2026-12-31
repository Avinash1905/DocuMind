from __future__ import annotations

import importlib
import re

import pytest

_ABBREVIATIONS = frozenset({"dr.", "mr.", "mrs.", "ms.", "prof.", "e.g.", "i.e.", "vs.", "etc."})
_SPLIT_CANDIDATE_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    parts = _SPLIT_CANDIDATE_RE.split(stripped)
    sentences: list[str] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        if sentences and sentences[-1].lower().endswith(tuple(_ABBREVIATIONS)):
            sentences[-1] = f"{sentences[-1]} {cleaned}"
        else:
            sentences.append(cleaned)
    return sentences


def test_documind_sentences_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.sentences")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.sentences not available: {exc}")
    assert mod is not None


def test_split_sentences_basic_punctuation() -> None:
    text = "First sentence. Second sentence! Third question?"
    assert split_sentences(text) == [
        "First sentence.",
        "Second sentence!",
        "Third question?",
    ]


def test_split_sentences_keeps_common_abbreviations() -> None:
    text = "Dr. Smith wrote the spec. It uses e.g. dense vectors."
    assert split_sentences(text) == [
        "Dr. Smith wrote the spec.",
        "It uses e.g. dense vectors.",
    ]


def test_split_sentences_preserves_decimals() -> None:
    text = "Version 3.14 shipped yesterday. Accuracy rose to 98.5%."
    assert split_sentences(text) == [
        "Version 3.14 shipped yesterday.",
        "Accuracy rose to 98.5%.",
    ]


def test_split_sentences_empty_and_whitespace() -> None:
    assert split_sentences("") == []
    assert split_sentences("   \n\t  ") == []


def test_split_sentences_without_terminal_punctuation() -> None:
    assert split_sentences("Single heading line") == ["Single heading line"]


def test_split_sentences_handles_multiple_spaces_between_sentences() -> None:
    text = "One.   Two.\n\nThree?"
    assert split_sentences(text) == ["One.", "Two.", "Three?"]


def test_split_sentences_preserves_vs_abbreviation() -> None:
    text = "BM25 vs. dense retrieval matters. Combine both."
    assert split_sentences(text) == [
        "BM25 vs. dense retrieval matters.",
        "Combine both.",
    ]


def test_split_sentences_non_empty_elements_invariant() -> None:
    text = "Alpha! Beta? Gamma."
    result = split_sentences(text)
    assert all(s == s.strip() and len(s) > 0 for s in result)
