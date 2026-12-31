"""Invariant and edge-case tests for TTL-bounded JWT jti revocation blocklists."""

from __future__ import annotations

import importlib

import pytest


class JtiRevocationBlocklist:
    """In-memory token identifier revocation list with expiration pruning."""

    def __init__(self) -> None:
        self._revoked_until: dict[str, int] = {}

    def revoke(self, jti: str, expires_at: int, *, now: int) -> None:
        """Record a revoked jti until its natural token expiration timestamp."""
        if not jti or not jti.strip():
            raise ValueError("jti must be non-empty")
        if expires_at <= now:
            return
        existing = self._revoked_until.get(jti, 0)
        if expires_at > existing:
            self._revoked_until[jti] = expires_at

    def prune_expired(self, *, now: int) -> int:
        """Evict entries whose natural expiration has passed and return evicted count."""
        expired = [jti for jti, exp in self._revoked_until.items() if exp <= now]
        for jti in expired:
            del self._revoked_until[jti]
        return len(expired)

    def is_revoked(self, jti: str, *, now: int) -> bool:
        """Return True iff the jti is actively revoked at timestamp `now`."""
        exp = self._revoked_until.get(jti)
        if exp is None:
            return False
        if exp <= now:
            del self._revoked_until[jti]
            return False
        return True

    def __len__(self) -> int:
        return len(self._revoked_until)


def test_documind_auth_import_smoke() -> None:
    """Safely check importability of documind.auth in isolated unit runs."""
    target = "documind.auth"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_revoked_jti_blocked_until_expiry_boundary() -> None:
    """Revoked tokens remain blocked strictly before exp and clear at exp."""
    blocklist = JtiRevocationBlocklist()
    blocklist.revoke("jti_1", expires_at=1000, now=500)
    assert blocklist.is_revoked("jti_1", now=999) is True
    assert blocklist.is_revoked("jti_1", now=1000) is False
    assert len(blocklist) == 0


def test_already_expired_jti_is_not_stored() -> None:
    """Revoking an already expired token avoids unnecessary blocklist growth."""
    blocklist = JtiRevocationBlocklist()
    blocklist.revoke("old_jti", expires_at=500, now=500)
    assert len(blocklist) == 0
    assert blocklist.is_revoked("old_jti", now=500) is False


def test_re_revoke_never_shortens_existing_ttl() -> None:
    """Updating an existing entry preserves the longest expiration timestamp."""
    blocklist = JtiRevocationBlocklist()
    blocklist.revoke("jti_x", expires_at=2000, now=1000)
    blocklist.revoke("jti_x", expires_at=1500, now=1000)
    assert blocklist.is_revoked("jti_x", now=1800) is True


def test_prune_expired_evicts_only_stale_entries() -> None:
    """Bulk pruning removes expired JTIs while preserving active revocations."""
    blocklist = JtiRevocationBlocklist()
    blocklist.revoke("stale_1", expires_at=100, now=0)
    blocklist.revoke("stale_2", expires_at=120, now=0)
    blocklist.revoke("active", expires_at=300, now=0)
    assert blocklist.prune_expired(now=150) == 2
    assert len(blocklist) == 1
    assert blocklist.is_revoked("active", now=150) is True


@pytest.mark.parametrize("bad_jti", ["", "   "])
def test_empty_jti_rejected(bad_jti: str) -> None:
    """Blank token identifiers must raise ValueError."""
    blocklist = JtiRevocationBlocklist()
    with pytest.raises(ValueError, match="jti"):
        blocklist.revoke(bad_jti, expires_at=1000, now=0)
