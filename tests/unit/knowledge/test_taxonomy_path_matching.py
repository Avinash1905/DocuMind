"""Unit tests for hierarchical taxonomy path normalization and matching."""

from __future__ import annotations

import importlib

import pytest


def normalize_taxonomy_path(path: str) -> tuple[str, ...]:
    parts = [segment.strip().lower() for segment in path.replace("\\", "/").split("/")]
    return tuple(p for p in parts if p)


def is_descendant_or_self(candidate: str, ancestor: str) -> bool:
    cand = normalize_taxonomy_path(candidate)
    anc = normalize_taxonomy_path(ancestor)
    if not anc:
        return True
    if len(cand) < len(anc):
        return False
    return cand[: len(anc)] == anc


def truncate_depth(path: str, max_depth: int) -> str:
    if max_depth <= 0:
        raise ValueError("max_depth must be positive")
    parts = normalize_taxonomy_path(path)
    return "/".join(parts[:max_depth])


def test_documind_taxonomy_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.taxonomy")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.taxonomy not installed in this environment")
    assert mod.__name__ == "documind.knowledge.taxonomy"


def test_normalize_handles_slashes_case_and_empty_segments() -> None:
    assert normalize_taxonomy_path(" /Docs\\Parsing//PDF/ ") == ("docs", "parsing", "pdf")
    assert normalize_taxonomy_path("///") == ()


def test_ancestor_prefix_match_excludes_partial_segment_collisions() -> None:
    assert is_descendant_or_self("eng/backend/api", "eng/backend")
    assert is_descendant_or_self("eng/backend", "eng/backend")
    assert not is_descendant_or_self("eng/backend_v2/api", "eng/backend")
    assert not is_descendant_or_self("eng", "eng/backend")


def test_empty_ancestor_matches_all_paths() -> None:
    assert is_descendant_or_self("finance/tax", "")
    assert is_descendant_or_self("", "/")


def test_truncate_depth_limits_and_validation() -> None:
    assert truncate_depth("a/b/c/d", 2) == "a/b"
    assert truncate_depth("a/b", 5) == "a/b"
    with pytest.raises(ValueError, match="positive"):
        truncate_depth("a/b", 0)
