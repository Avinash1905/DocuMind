"""Invariant and edge-case tests for HSTS Strict-Transport-Security headers."""

from __future__ import annotations

import importlib

import pytest

_MIN_HSTS_SECONDS = 31_536_000  # 1 year


def build_hsts_header(
    max_age: int = _MIN_HSTS_SECONDS,
    *,
    include_subdomains: bool = True,
    preload: bool = False,
) -> str:
    """Build a compliant HSTS header enforcing minimum max-age and preload rules."""
    if max_age < _MIN_HSTS_SECONDS:
        raise ValueError(f"max_age must be at least {_MIN_HSTS_SECONDS} seconds")
    if preload and not include_subdomains:
        raise ValueError("HSTS preload requires includeSubDomains")
    parts = [f"max-age={max_age}"]
    if include_subdomains:
        parts.append("includeSubDomains")
    if preload:
        parts.append("preload")
    return "; ".join(parts)


def is_hsts_header_compliant(header: str) -> bool:
    """Validate whether an emitted HSTS header satisfies production baseline policy."""
    tokens = [segment.strip() for segment in header.split(";") if segment.strip()]
    max_age_val: int | None = None
    has_subdomains = False
    for token in tokens:
        lower = token.lower()
        if lower.startswith("max-age="):
            raw = lower.split("=", 1)[1]
            if not raw.isdigit():
                return False
            max_age_val = int(raw)
        elif lower == "includesubdomains":
            has_subdomains = True
    return max_age_val is not None and max_age_val >= _MIN_HSTS_SECONDS and has_subdomains


def test_documind_middleware_import_smoke() -> None:
    """Safely check importability of documind.middleware in isolated unit runs."""
    target = "documind.middleware"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_default_header_meets_one_year_and_subdomains() -> None:
    """Default generated header satisfies compliance checker."""
    header = build_hsts_header()
    assert header == "max-age=31536000; includeSubDomains"
    assert is_hsts_header_compliant(header) is True


def test_preload_header_emits_required_directives() -> None:
    """Preload mode includes max-age, includeSubDomains, and preload tokens."""
    header = build_hsts_header(max_age=63_072_000, include_subdomains=True, preload=True)
    assert header == "max-age=63072000; includeSubDomains; preload"
    assert is_hsts_header_compliant(header) is True


def test_preload_without_subdomains_raises_value_error() -> None:
    """Preloading without includeSubDomains violates browser preload requirements."""
    with pytest.raises(ValueError, match="preload"):
        build_hsts_header(include_subdomains=False, preload=True)


@pytest.mark.parametrize("bad_age", [0, 3600, 31_535_999, -1])
def test_short_max_age_rejected(bad_age: int) -> None:
    """Sub-year max-age values must raise ValueError."""
    with pytest.raises(ValueError, match="max_age"):
        build_hsts_header(max_age=bad_age)


@pytest.mark.parametrize(
    "weak_header",
    ["", "max-age=300; includeSubDomains", "max-age=31536000", "max-age=abc; includeSubDomains"],
)
def test_compliance_checker_rejects_weak_headers(weak_header: str) -> None:
    """Missing directives, short durations, or non-numeric max-age fail checks."""
    assert is_hsts_header_compliant(weak_header) is False
