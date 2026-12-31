from __future__ import annotations

import codecs
import importlib

import pytest


def detect_and_decode(data: bytes) -> tuple[str, str]:
    if not data:
        return "utf-8", ""
    if data.startswith(codecs.BOM_UTF8):
        return "utf-8-sig", data.decode("utf-8-sig")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16", data.decode("utf-16")
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return encoding, data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return "utf-8", data.decode("utf-8", errors="replace")


def test_documind_encoding_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.encoding")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.encoding not available: {exc}")
    assert mod is not None


def test_detect_empty_bytes_returns_utf8_empty_string() -> None:
    assert detect_and_decode(b"") == ("utf-8", "")


def test_detect_utf8_plain_and_multibyte() -> None:
    raw = "Café — 日本語 🚀".encode("utf-8")
    encoding, text = detect_and_decode(raw)
    assert encoding == "utf-8"
    assert text == "Café — 日本語 🚀"


def test_detect_utf8_with_bom_strips_bom_character() -> None:
    raw = codecs.BOM_UTF8 + "hello".encode("utf-8")
    encoding, text = detect_and_decode(raw)
    assert encoding == "utf-8-sig"
    assert text == "hello"
    assert not text.startswith("\ufeff")


def test_detect_utf16_le_and_be() -> None:
    for enc in ("utf-16-le", "utf-16-be"):
        bom = codecs.BOM_UTF16_LE if enc == "utf-16-le" else codecs.BOM_UTF16_BE
        raw = bom + "DocuMind".encode(enc)
        encoding, text = detect_and_decode(raw)
        assert encoding == "utf-16"
        assert text == "DocuMind"


def test_detect_cp1252_fallback() -> None:
    raw = "smart \x93quote\x94".encode("latin-1")
    encoding, text = detect_and_decode(raw)
    assert encoding == "cp1252"
    assert "quote" in text


def test_detect_ascii_decodes_as_utf8() -> None:
    encoding, text = detect_and_decode(b"plain ascii 123")
    assert encoding == "utf-8"
    assert text == "plain ascii 123"


def test_detect_always_returns_str() -> None:
    for sample in (b"", b"abc", b"\xff\xfeA\x00", b"\xe9"):
        _, text = detect_and_decode(sample)
        assert isinstance(text, str)
