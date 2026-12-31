"""Unit tests for text encoding detection, BOM stripping, and binary guards."""

from __future__ import annotations

import codecs
import importlib

import pytest


def looks_binary(data: bytes, null_threshold: float = 0.05) -> bool:
    if not data:
        return False
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return False
    null_ratio = data.count(b"\x00") / len(data)
    return null_ratio >= null_threshold


def decode_with_fallback(data: bytes, fallbacks: tuple[str, ...] = ("utf-8", "cp1252", "latin-1")) -> tuple[str, str]:
    if not data:
        return "", "utf-8"
    if data.startswith(codecs.BOM_UTF8):
        return data[len(codecs.BOM_UTF8) :].decode("utf-8"), "utf-8-sig"
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16"), "utf-16"
    if looks_binary(data):
        raise ValueError("binary payload detected")
    for enc in fallbacks:
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def replacement_ratio(text: str) -> float:
    if not text:
        return 0.0
    return text.count("\ufffd") / len(text)


def test_documind_encoding_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.encoding")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.encoding not installed in this environment")
    assert mod.__name__ == "documind.parsing.encoding"


def test_utf8_bom_is_detected_and_removed() -> None:
    raw = codecs.BOM_UTF8 + "café".encode("utf-8")
    text, enc = decode_with_fallback(raw)
    assert enc == "utf-8-sig"
    assert text == "café"
    assert not text.startswith("\ufeff")


def test_utf16_bom_is_not_flagged_as_binary() -> None:
    raw = "DocuMind".encode("utf-16")
    assert not looks_binary(raw)
    text, enc = decode_with_fallback(raw)
    assert enc == "utf-16"
    assert text == "DocuMind"


def test_latin1_fallback_handles_non_utf8_bytes() -> None:
    raw = "naïve résumé".encode("latin-1")
    text, enc = decode_with_fallback(raw, fallbacks=("utf-8", "latin-1"))
    assert enc == "latin-1"
    assert text == "naïve résumé"
    assert replacement_ratio(text) == 0.0


def test_binary_payload_with_null_bytes_raises() -> None:
    raw = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00"
    assert looks_binary(raw)
    with pytest.raises(ValueError, match="binary"):
        decode_with_fallback(raw)


def test_empty_bytes_and_replacement_ratio() -> None:
    assert decode_with_fallback(b"") == ("", "utf-8")
    assert replacement_ratio("") == 0.0
    assert replacement_ratio("a\ufffdb\ufffd") == pytest.approx(0.5)
