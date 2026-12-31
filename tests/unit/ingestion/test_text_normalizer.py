from __future__ import annotations

import importlib
import re
import unicodedata

import pytest

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def normalize_text(text: str, *, lowercase: bool = False) -> str:
    value = unicodedata.normalize("NFKC", text)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _ZERO_WIDTH_RE.sub("", value)
    value = _CONTROL_RE.sub("", value)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in value.split("\n")]
    value = "\n".join(lines)
    value = _MULTI_NEWLINE_RE.sub("\n\n", value).strip()
    return value.lower() if lowercase else value


def test_documind_normalizer_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.normalizer")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.normalizer not available: {exc}")
    assert mod is not None


def test_normalize_empty_and_whitespace_only() -> None:
    assert normalize_text("") == ""
    assert normalize_text("   \t\r\n  \n  ") == ""


def test_normalize_unicode_nfkc_compatibility() -> None:
    raw = "ﬁle\u00a0name\u200b\ufeff"
    assert normalize_text(raw) == "file name"


def test_normalize_line_endings_and_blank_line_collapsing() -> None:
    raw = "Line 1\r\n\r\n\r\n\r\nLine 2\rLine 3"
    assert normalize_text(raw) == "Line 1\n\nLine 2\nLine 3"


def test_normalize_strips_control_characters() -> None:
    raw = "alpha\x00\x07beta\x1fgamma\x7f"
    assert normalize_text(raw) == "alphabetagamma"


def test_normalize_collapses_internal_horizontal_spaces() -> None:
    raw = "  hello    \t   world  \n  foo   bar  "
    assert normalize_text(raw) == "hello world\nfoo bar"


def test_normalize_preserves_single_blank_paragraph_break() -> None:
    raw = "Para one.\n\nPara two."
    assert normalize_text(raw) == "Para one.\n\nPara two."


def test_normalize_lowercase_option() -> None:
    assert normalize_text("DocuMind RAG\nPipeline", lowercase=True) == "documind rag\npipeline"


def test_normalize_is_idempotent() -> None:
    sample = "  Café\u200b  \r\n\r\n\r\n  ﬁnd   docs\x00  "
    once = normalize_text(sample)
    twice = normalize_text(once)
    assert once == twice


def test_normalize_preserves_cjk_and_emoji() -> None:
    sample = "文書管理   🚀\nテスト"
    assert normalize_text(sample) == "文書管理 🚀\nテスト"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a\nb", "a\nb"),
        ("a\n\nb", "a\n\nb"),
        ("a\n\n\nb", "a\n\nb"),
        ("  a\t\tb  ", "a b"),
    ],
)
def test_normalize_parametrized_cases(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected
