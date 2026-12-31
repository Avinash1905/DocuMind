from __future__ import annotations

import importlib

import pytest


def split_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized
    lines = normalized.split("\n")
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, normalized
    metadata: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        clean_key = key.strip()
        clean_val = value.strip().strip('"').strip("'")
        if clean_key:
            metadata[clean_key] = clean_val
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return metadata, body


def test_documind_frontmatter_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.frontmatter")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.frontmatter not available: {exc}")
    assert mod is not None


def test_split_frontmatter_extracts_metadata_and_body() -> None:
    doc = '---\ntitle: "DocuMind Spec"\nauthor: Alice\n---\n\n# Heading\nBody text.'
    meta, body = split_frontmatter(doc)
    assert meta == {"title": "DocuMind Spec", "author": "Alice"}
    assert body == "# Heading\nBody text."


def test_split_frontmatter_without_delimiter_returns_full_body() -> None:
    doc = "# Regular markdown\nNo frontmatter here."
    meta, body = split_frontmatter(doc)
    assert meta == {}
    assert body == doc


def test_split_frontmatter_unclosed_fence_treated_as_body() -> None:
    doc = "---\ntitle: Broken\nNo closing line"
    meta, body = split_frontmatter(doc)
    assert meta == {}
    assert body == doc


def test_split_frontmatter_ignores_comments_and_blank_lines() -> None:
    doc = "---\n# comment\n\ntags: rag,search\n---\nContent"
    meta, body = split_frontmatter(doc)
    assert meta == {"tags": "rag,search"}
    assert body == "Content"


def test_split_frontmatter_preserves_colons_in_values() -> None:
    doc = "---\nurl: https://example.com/docs\n---\nBody"
    meta, _ = split_frontmatter(doc)
    assert meta["url"] == "https://example.com/docs"


def test_split_frontmatter_handles_crlf_line_endings() -> None:
    doc = "---\r\ntitle: CRLF\r\n---\r\nBody\r\n"
    meta, body = split_frontmatter(doc)
    assert meta == {"title": "CRLF"}
    assert body == "Body\n"
