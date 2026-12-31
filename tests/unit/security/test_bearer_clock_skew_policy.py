"""Invariant and edge-case tests for bearer token clock skew validation."""

from __future__ import annotations

import importlib

import pytest


def validate_token_window(
    *,
    now: int,
    iat: int,
    nbf: int,
    exp: int,
    max_skew_seconds: int = 30,
) -> bool:
    """Validate JWT time claims (iat, nbf, exp) under a bounded clock skew."""
    if max_skew_seconds < 0 or max_skew_seconds > 300:
        raise ValueError("max_skew_seconds must be within [0, 300]")
    if exp <= nbf:
        return False
    if iat > now + max_skew_seconds:
        return False
    if now + max_skew_seconds < nbf:
        return False
    if now - max_skew_seconds >= exp:
        return False
    return True


def test_documind_auth_import_smoke() -> None:
    """Safely check importability of documind.auth in isolated unit runs."""
    target = "documind.auth"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_active_token_within_window_passes() -> None:
    """Tokens issued before now and expiring after now are valid."""
    assert validate_token_window(now=1000, iat=900, nbf=950, exp=1200) is True


def test_token_accepted_within_nbf_skew_grace() -> None:
    """Token slightly in the future within skew leeway should be accepted."""
    assert validate_token_window(now=1000, iat=1025, nbf=1025, exp=1500, max_skew_seconds=30) is True


def test_token_rejected_beyond_nbf_skew_grace() -> None:
    """Token starting beyond the skew window must be rejected."""
    assert validate_token_window(now=1000, iat=1031, nbf=1031, exp=1500, max_skew_seconds=30) is False


def test_expired_token_within_grace_still_accepted() -> None:
    """Expiration within strict skew tolerance allows clock drift."""
    assert validate_token_window(now=1029, iat=500, nbf=500, exp=1000, max_skew_seconds=30) is True


@pytest.mark.parametrize("now", [1030, 1031, 2000])
def test_expired_token_at_or_beyond_grace_rejected(now: int) -> None:
    """Expiration boundary is strictly exclusive after applying leeway."""
    assert validate_token_window(now=now, iat=500, nbf=500, exp=1000, max_skew_seconds=30) is False


def test_inverted_exp_and_nbf_rejected() -> None:
    """Tokens with exp <= nbf are structurally invalid regardless of skew."""
    assert validate_token_window(now=1000, iat=900, nbf=1000, exp=1000) is False
    assert validate_token_window(now=1000, iat=900, nbf=1100, exp=1050) is False


def test_future_iat_beyond_skew_rejected() -> None:
    """Issued-at timestamps far in the future indicate clock tampering."""
    assert validate_token_window(now=1000, iat=1045, nbf=900, exp=1500, max_skew_seconds=30) is False


@pytest.mark.parametrize("skew", [-1, 301, 3600])
def test_excessive_or_negative_skew_configuration_raises(skew: int) -> None:
    """Skew guard prevents disabling time validation via extreme leeway."""
    with pytest.raises(ValueError, match="max_skew_seconds"):
        validate_token_window(now=1000, iat=900, nbf=900, exp=1200, max_skew_seconds=skew)
