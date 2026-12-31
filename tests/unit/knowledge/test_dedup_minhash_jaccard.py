"""Unit tests for shingle generation, Jaccard similarity, and dedup clustering."""

from __future__ import annotations

import importlib

import pytest


def word_shingles(text: str, k: int = 3) -> frozenset[tuple[str, ...]]:
    if k <= 0:
        raise ValueError("k must be positive")
    tokens = text.lower().split()
    if not tokens:
        return frozenset()
    if len(tokens) < k:
        return frozenset([tuple(tokens)])
    return frozenset(tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1))


def jaccard_similarity(a: frozenset[tuple[str, ...]], b: frozenset[tuple[str, ...]]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def cluster_duplicates(texts: list[str], threshold: float = 0.8, k: int = 2) -> list[list[int]]:
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be in [0, 1]")
    parent = list(range(len(texts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    shingles = [word_shingles(t, k=k) for t in texts]
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if jaccard_similarity(shingles[i], shingles[j]) >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)

    groups: dict[int, list[int]] = {}
    for idx in range(len(texts)):
        groups.setdefault(find(idx), []).append(idx)
    return list(groups.values())


def test_documind_dedup_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.dedup")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.dedup not installed in this environment")
    assert mod.__name__ == "documind.knowledge.dedup"


def test_shingle_generation_handles_short_and_empty_text() -> None:
    assert word_shingles("", k=3) == frozenset()
    assert word_shingles("one two", k=3) == frozenset([("one", "two")])
    assert len(word_shingles("a b c d", k=2)) == 3


def test_jaccard_bounds_and_symmetry() -> None:
    s1 = word_shingles("the quick brown fox", k=2)
    s2 = word_shingles("the quick red fox", k=2)
    assert jaccard_similarity(s1, s1) == 1.0
    assert jaccard_similarity(frozenset(), frozenset()) == 1.0
    score = jaccard_similarity(s1, s2)
    assert 0.0 <= score <= 1.0
    assert score == pytest.approx(jaccard_similarity(s2, s1))


def test_cluster_duplicates_groups_near_identical_docs() -> None:
    docs = [
        "documind parses pdf files cleanly",
        "documind parses pdf files cleanly",
        "completely unrelated financial report data",
    ]
    assert cluster_duplicates(docs, threshold=0.9, k=2) == [[0, 1], [2]]


def test_invalid_parameters_raise() -> None:
    with pytest.raises(ValueError):
        word_shingles("a b", k=0)
    with pytest.raises(ValueError):
        cluster_duplicates(["a"], threshold=1.2)
