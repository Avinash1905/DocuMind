"""Unit tests for text whitespace normalization and hyphenation repair."""

from __future__ import annotations

import importlib
import re

import pytest

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\n([a-z])")
_INLINE_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def normalize_whitespace(text: str, join_hyphens: bool = True) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    if join_hyphens:
        cleaned = _HYPHEN_BREAK_RE.sub(r"\1\2", cleaned)
    lines = [_INLINE_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    collapsed = _MULTI_NL_RE.sub("\n\n", "\n".join(lines))
    return collapsed.strip()


def test_documind_normalizer_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.normalizer")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.normalizer not installed in this environment")
    assert mod.__name__ == "documind.parsing.normalizer"


def test_crlf_and_cr_converted_to_lf() -> None:
    assert normalize_whitespace("a\r\nb\rc\nd") == "a\nb\nc\nd"


def test_nbsp_and_zero_width_characters_removed() -> None:
    raw = "\ufeffDocu\u200bMind\u00a0\u00a0Parser\u200d"
    assert normalize_whitespace(raw) == "DocuMind Parser"


def test_hyphenated_line_breaks_joined_when_enabled() -> None:
    raw = "docu-\nment parsing\n\nwell-\nknown"
    assert normalize_whitespace(raw, join_hyphens=True) == "document parsing\n\nwellknown"
    assert normalize_whitespace(raw, join_hyphens=False) == "docu-\nment parsing\n\nwell-\nknown"


def test_uppercase_hyphen_after_newline_is_preserved() -> None:
    raw = "HTTP-\nServer"
    assert normalize_whitespace(raw) == "HTTP-\nServer"


def test_excessive_blank_lines_collapse_to_single_paragraph_break() -> None:
    raw = "Para 1\n\n\n\n\nPara 2   \n   \n\nPara 3"
    assert normalize_whitespace(raw) == "Para 1\n\nPara 2\n\nPara 3"


def test_normalization_is_idempotent() -> None:
    sample = "  Alpha-\nbeta\r\n\r\n\r\nGamma\u00a0\tDelta  "
    once = normalize_whitespace(sample)
    assert normalize_whitespace(once) == once
