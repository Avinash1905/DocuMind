"""Unit tests for Unicode writing-script profiling and dominant script detection."""

from __future__ import annotations

import importlib
from collections import Counter

import pytest


def char_script(ch: str) -> str | None:
    cp = ord(ch)
    if (0x0041 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
        return "latin"
    if 0x0400 <= cp <= 0x04FF:
        return "cyrillic"
    if 0x0600 <= cp <= 0x06FF:
        return "arabic"
    if (0x4E00 <= cp <= 0x9FFF) or (0x3040 <= cp <= 0x30FF) or (0xAC00 <= cp <= 0xD7AF):
        return "cjk"
    return None


def script_ratios(text: str) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for ch in text:
        script = char_script(ch)
        if script is not None:
            counts[script] += 1
    total = sum(counts.values())
    if total == 0:
        return {}
    return {script: count / total for script, count in counts.items()}


def dominant_script(text: str, min_ratio: float = 0.5) -> str:
    ratios = script_ratios(text)
    if not ratios:
        return "unknown"
    top_script, top_ratio = max(ratios.items(), key=lambda item: (item[1], item[0]))
    return top_script if top_ratio >= min_ratio else "mixed"


def test_documind_language_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.language")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.language not installed in this environment")
    assert mod.__name__ == "documind.parsing.language"


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ("Hello DocuMind 2026!", "latin"),
        ("Привет мир", "cyrillic"),
        ("مرحبا بالعالم", "arabic"),
        ("文档解析系统", "cjk"),
        ("12345 !!! ---", "unknown"),
        ("", "unknown"),
    ],
)
def test_dominant_script_classification(sample: str, expected: str) -> None:
    assert dominant_script(sample) == expected


def test_mixed_script_returns_mixed_below_threshold() -> None:
    sample = "abcПриветمرحبا"
    assert dominant_script(sample, min_ratio=0.5) == "mixed"
    ratios = script_ratios(sample)
    assert sum(ratios.values()) == pytest.approx(1.0)


def test_latin_extended_accented_characters_count_as_latin() -> None:
    ratios = script_ratios("résumé naïve")
    assert list(ratios) == ["latin"]
    assert ratios["latin"] == pytest.approx(1.0)
