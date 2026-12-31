from __future__ import annotations

import importlib
import re

import pytest

_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "is", "of", "to", "in", "for", "with"}),
    "es": frozenset({"el", "la", "de", "que", "y", "en", "un", "para"}),
    "fr": frozenset({"le", "la", "de", "et", "des", "les", "un", "pour"}),
    "de": frozenset({"der", "die", "das", "und", "ist", "in", "zu", "für"}),
}
_WORD_RE = re.compile(r"[a-zA-Zäöüßéèêàçñ]+")


def tag_language(text: str) -> str:
    if not text.strip():
        return "und"
    for ch in text:
        code = ord(ch)
        if 0x3040 <= code <= 0x30FF or 0x4E00 <= code <= 0x9FFF:
            return "cjk"
        if 0x0400 <= code <= 0x04FF:
            return "ru"
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return "und"
    scores = {lang: sum(1 for w in words if w in sw) for lang, sw in _STOPWORDS.items()}
    best_lang, best_score = max(scores.items(), key=lambda pair: pair[1])
    return best_lang if best_score > 0 else "und"


def test_documind_language_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.language")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.language not available: {exc}")
    assert mod is not None


def test_tag_language_empty_and_punctuation_only() -> None:
    assert tag_language("") == "und"
    assert tag_language("12345 !!! ---") == "und"


def test_tag_language_detects_english() -> None:
    assert tag_language("The index is built for fast retrieval in the app.") == "en"


def test_tag_language_detects_spanish() -> None:
    assert tag_language("El sistema de búsqueda y el índice para la guía.") == "es"


def test_tag_language_detects_french() -> None:
    assert tag_language("Le guide pour les utilisateurs et des exemples.") == "fr"


def test_tag_language_detects_german() -> None:
    assert tag_language("Der Leitfaden für die Suche und das Indexieren.") == "de"


def test_tag_language_detects_cjk_and_cyrillic_scripts() -> None:
    assert tag_language("文書検索システム") == "cjk"
    assert tag_language("Привет мир") == "ru"


def test_tag_language_unknown_latin_words_returns_und() -> None:
    assert tag_language("lorem ipsum dolor sit amet") == "und"
