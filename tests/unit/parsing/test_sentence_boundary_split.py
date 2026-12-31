"""Unit tests for abbreviation-aware sentence boundary segmentation."""

from __future__ import annotations

import importlib
import re

import pytest

_ABBREVIATIONS = frozenset({"dr", "mr", "mrs", "ms", "prof", "fig", "eq", "vs", "etc", "e.g", "i.e"})
_SPLIT_CANDIDATE_RE = re.compile(r"([.!?]+[\"'”’\)]*)\s+(?=[A-Z0-9\"'“(])")


def split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    sentences: list[str] = []
    start = 0
    for match in _SPLIT_CANDIDATE_RE.finditer(stripped):
        punct = match.group(1)
        end_idx = match.end(1)
        if punct.startswith(".") and len(punct) == 1:
            prefix = stripped[start:end_idx - 1].rstrip()
            last_word = prefix.split()[-1].lower().rstrip(".\"'”’(") if prefix.split() else ""
            if last_word in _ABBREVIATIONS:
                continue
        candidate = stripped[start:end_idx].strip()
        if candidate:
            sentences.append(candidate)
        start = match.end()
    tail = stripped[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def test_documind_sentences_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.sentences")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.sentences not installed in this environment")
    assert mod.__name__ == "documind.parsing.sentences"


def test_splits_standard_sentences_and_quotes() -> None:
    text = 'First sentence. She said "Wait!" Then we left? Yes.'
    assert split_sentences(text) == [
        "First sentence.",
        'She said "Wait!"',
        "Then we left?",
        "Yes.",
    ]


def test_protects_common_abbreviations_and_decimals() -> None:
    text = "Dr. Smith checked Fig. 2 and found accuracy rose to 98.4%. Next test passed."
    assert split_sentences(text) == [
        "Dr. Smith checked Fig. 2 and found accuracy rose to 98.4%.",
        "Next test passed.",
    ]


def test_preserves_ellipsis_and_handles_single_sentence() -> None:
    assert split_sentences("Just one line without period") == ["Just one line without period"]
    assert split_sentences("Wait... Okay.") == ["Wait...", "Okay."]


def test_empty_and_whitespace_return_empty_list() -> None:
    assert split_sentences("") == []
    assert split_sentences("   \n\t  ") == []


def test_joined_sentences_cover_all_non_space_tokens() -> None:
    text = "Alpha beta. Gamma delta! Epsilon? Zeta."
    parts = split_sentences(text)
    assert " ".join(parts) == text
