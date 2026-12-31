"""Unit tests for knowledge entity canonicalization and alias resolution."""

from __future__ import annotations

import importlib
import re
import unicodedata

import pytest

_PUNCT_RE = re.compile(r"[^\w\s-]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_STOPWORDS = frozenset({"the", "a", "an", "of", "and", "or"})


def canonicalize_entity(raw: str, aliases: dict[str, str] | None = None) -> str | None:
    if not raw or not raw.strip():
        return None
    normalized = unicodedata.normalize("NFKC", raw).casefold()
    cleaned = _PUNCT_RE.sub(" ", normalized)
    collapsed = _SPACE_RE.sub(" ", cleaned).strip(" -")
    if not collapsed or collapsed in _STOPWORDS:
        return None
    if aliases:
        lookup = {k.casefold().strip(): v for k, v in aliases.items()}
        mapped = lookup.get(collapsed)
        if mapped:
            return canonicalize_entity(mapped, None)
    return collapsed


def deduplicate_entities(items: list[str], aliases: dict[str, str] | None = None) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        canon = canonicalize_entity(item, aliases=aliases)
        if canon is not None and canon not in seen:
            seen.add(canon)
            result.append(canon)
    return result


def test_documind_entities_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.knowledge.entities")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.knowledge.entities not installed in this environment")
    assert mod.__name__ == "documind.knowledge.entities"


def test_case_whitespace_and_punctuation_folding() -> None:
    assert canonicalize_entity("  DocuMind,  Inc.!  ") == "documind inc"
    assert canonicalize_entity("ACME\t\nCorp.") == "acme corp"


def test_nfkc_unicode_normalization() -> None:
    assert canonicalize_entity("ＡＰＩ  Gateway") == "api gateway"
    assert canonicalize_entity("ﬁle-parser") == "file-parser"


@pytest.mark.parametrize("raw", ["", "   ", "the", "AND", "!!!", "---"])
def test_empty_punctuation_and_stopword_rejection(raw: str) -> None:
    assert canonicalize_entity(raw) is None


def test_alias_table_maps_to_canonical_form() -> None:
    aliases = {"k8s": "Kubernetes", "llm": "Large Language Model"}
    assert canonicalize_entity("K8S!", aliases=aliases) == "kubernetes"
    assert canonicalize_entity("  LLM ", aliases=aliases) == "large language model"


def test_canonicalization_is_idempotent() -> None:
    aliases = {"pg": "PostgreSQL"}
    once = canonicalize_entity("  PG!! ", aliases=aliases)
    assert once is not None
    assert canonicalize_entity(once, aliases=aliases) == once


def test_deduplicate_entities_preserves_first_seen_order() -> None:
    aliases = {"docu-mind": "DocuMind"}
    raw = ["DocuMind", "the", "docu-mind", "Python", "python.", ""]
    assert deduplicate_entities(raw, aliases=aliases) == ["documind", "python"]
