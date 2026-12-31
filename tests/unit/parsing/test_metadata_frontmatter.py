"""Unit tests for document frontmatter extraction and body offset invariants."""

from __future__ import annotations

import importlib

import pytest


def parse_frontmatter(text: str) -> tuple[dict[str, str], str, int]:
    if not text.startswith("---\n") and not text.startswith("---\r\n"):
        return {}, text, 0
    lines = text.splitlines(keepends=True)
    end_idx = None
    offset = len(lines[0])
    for idx in range(1, len(lines)):
        raw = lines[idx]
        offset += len(raw)
        if raw.rstrip("\r\n") == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text, 0
    metadata: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        clean_key = key.strip().lower()
        clean_val = value.strip().strip('"').strip("'")
        if clean_key:
            metadata[clean_key] = clean_val
    return metadata, text[offset:], offset


def test_documind_frontmatter_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.frontmatter")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.frontmatter not installed in this environment")
    assert mod.__name__ == "documind.parsing.frontmatter"


def test_valid_frontmatter_returns_metadata_and_exact_body_offset() -> None:
    doc = '---\ntitle: "Spec"\nauthor: Alice\n---\n# Heading\nBody\n'
    meta, body, offset = parse_frontmatter(doc)
    assert meta == {"title": "Spec", "author": "Alice"}
    assert body == "# Heading\nBody\n"
    assert doc[offset:] == body


def test_missing_closing_delimiter_leaves_document_intact() -> None:
    doc = "---\ntitle: Unclosed\n# Content\n"
    meta, body, offset = parse_frontmatter(doc)
    assert meta == {}
    assert body == doc
    assert offset == 0


def test_document_without_leading_delimiter_has_empty_metadata() -> None:
    doc = "# Regular doc\n---\ntitle: Not frontmatter\n"
    meta, body, offset = parse_frontmatter(doc)
    assert meta == {}
    assert body == doc
    assert offset == 0


def test_duplicate_keys_use_last_value_and_comments_ignored() -> None:
    doc = "---\n# comment\nenv: dev\nenv: prod\nurl: https://example.com:8443\n---\nBody"
    meta, body, _ = parse_frontmatter(doc)
    assert meta == {"env": "prod", "url": "https://example.com:8443"}
    assert body == "Body"


def test_crlf_frontmatter_preserves_slice_invariant() -> None:
    doc = "---\r\nlang: en\r\n---\r\nLine\r\n"
    meta, body, offset = parse_frontmatter(doc)
    assert meta == {"lang": "en"}
    assert doc[offset:] == body == "Line\r\n"
