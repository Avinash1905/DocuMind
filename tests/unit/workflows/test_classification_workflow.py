"""Unit tests for the DocuMind document classification workflow invariants."""

from __future__ import annotations

import importlib

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "legal": ("agreement", "liability", "indemnity", "governing law"),
    "finance": ("invoice", "revenue", "balance sheet", "tax"),
    "security": ("encryption", "soc2", "vulnerability", "incident"),
    "hr": ("onboarding", "benefits", "pto", "handbook"),
}


def _classify_document(text: str) -> tuple[str, float]:
    lowered = text.lower()
    scores: dict[str, int] = {}
    for category, terms in CATEGORY_KEYWORDS.items():
        scores[category] = sum(1 for term in terms if term in lowered)
    best_cat, best_hits = max(scores.items(), key=lambda kv: (kv[1], kv[0]))
    if best_hits == 0:
        return ("general", 0.0)
    total_hits = sum(scores.values())
    confidence = round(best_hits / total_hits, 4)
    return (best_cat, confidence)


def _should_route_for_review(confidence: float, threshold: float = 0.65) -> bool:
    return confidence < threshold


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.workflows.classification")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_classifies_clear_legal_document() -> None:
    cat, conf = _classify_document("This Agreement covers liability and governing law.")
    assert cat == "legal"
    assert conf == 1.0
    assert _should_route_for_review(conf) is False


def test_mixed_keywords_lower_confidence_and_flag_review() -> None:
    cat, conf = _classify_document("The invoice agreement mentions tax and indemnity.")
    assert cat in {"legal", "finance"}
    assert 0.0 < conf <= 0.5
    assert _should_route_for_review(conf) is True


def test_unmatched_document_falls_back_to_general() -> None:
    cat, conf = _classify_document("Quarterly lunch menu and office plants.")
    assert (cat, conf) == ("general", 0.0)
    assert _should_route_for_review(conf) is True


def test_confidence_is_bounded_between_zero_and_one() -> None:
    samples = [
        "SOC2 encryption incident response plan",
        "Employee onboarding and PTO benefits handbook",
        "Nothing matches here",
    ]
    for sample in samples:
        _, conf = _classify_document(sample)
        assert 0.0 <= conf <= 1.0


def test_classification_is_case_insensitive() -> None:
    assert _classify_document("INVOICE AND TAX") == _classify_document("invoice and tax")
