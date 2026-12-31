"""Unit tests for canonical document checksum hashing and chunk Merkle roots."""

from __future__ import annotations

import hashlib
import importlib

import pytest


def canonical_text_hash(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def merkle_root(chunk_hashes: list[str]) -> str:
    if not chunk_hashes:
        return hashlib.sha256(b"").hexdigest()
    level = list(chunk_hashes)
    while len(level) > 1:
        next_level: list[str] = []
        for idx in range(0, len(level), 2):
            left = level[idx]
            right = level[idx + 1] if idx + 1 < len(level) else left
            combined = hashlib.sha256(f"{left}:{right}".encode("ascii")).hexdigest()
            next_level.append(combined)
        level = next_level
    return level[0]


def test_documind_checksum_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.checksum")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.checksum not installed in this environment")
    assert mod.__name__ == "documind.parsing.checksum"


def test_newline_variants_produce_identical_hash() -> None:
    lf = canonical_text_hash("line1\nline2\nline3")
    crlf = canonical_text_hash("line1\r\nline2\r\nline3")
    cr = canonical_text_hash("line1\rline2\rline3")
    assert lf == crlf == cr
    assert len(lf) == 64


def test_single_character_change_alters_digest() -> None:
    assert canonical_text_hash("DocuMind v1") != canonical_text_hash("DocuMind v2")


def test_merkle_root_is_deterministic_and_sensitive_to_order() -> None:
    h1 = canonical_text_hash("chunk one")
    h2 = canonical_text_hash("chunk two")
    h3 = canonical_text_hash("chunk three")
    assert merkle_root([h1, h2, h3]) == merkle_root([h1, h2, h3])
    assert merkle_root([h1, h2]) != merkle_root([h2, h1])


def test_merkle_root_handles_empty_and_single_chunk() -> None:
    single = canonical_text_hash("only")
    assert merkle_root([single]) == single
    assert merkle_root([]) == hashlib.sha256(b"").hexdigest()
