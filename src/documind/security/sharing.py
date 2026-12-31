"""Share-link token issuance, expiry policies, and redemption controls."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

SharePermission = Literal["view", "comment", "download"]


class ShareLinkError(PermissionError):
    """Raised when a share link cannot be redeemed under its active policy."""


@dataclass(frozen=True)
class SharePolicy:
    """Constraints attached to an issued document share link."""

    ttl_seconds: int = 86400
    max_uses: int | None = None
    permission: SharePermission = "view"
    allowed_domains: frozenset[str] = field(default_factory=frozenset)
    require_passcode: bool = False

    def __post_init__(self) -> None:
        if self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if self.max_uses is not None and self.max_uses <= 0:
            raise ValueError("max_uses must be positive when specified")


@dataclass
class ShareLink:
    """Stored share-link record tracked by token ID (never raw token)."""

    link_id: str
    workspace_id: str
    resource_id: str
    created_by: str
    token_signature: str
    created_at: float
    expires_at: float
    policy: SharePolicy
    passcode_hash: str | None = None
    passcode_salt: str | None = None
    uses: int = 0
    revoked: bool = False

    @property
    def remaining_uses(self) -> int | None:
        """Remaining allowed redemptions, or None when unlimited."""
        if self.policy.max_uses is None:
            return None
        return max(0, self.policy.max_uses - self.uses)


@dataclass(frozen=True)
class RedemptionResult:
    """Verified share-link grant returned upon successful redemption."""

    link_id: str
    workspace_id: str
    resource_id: str
    permission: SharePermission
    uses_recorded: int
    expires_at: float


def _hash_passcode(passcode: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", passcode.encode("utf-8"), salt.encode("utf-8"), 100_000
    ).hex()


class ShareLinkManager:
    """Issue, inspect, revoke, and redeem HMAC-signed document share links."""

    def __init__(
        self,
        signing_secret: bytes | str,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        secret = signing_secret.encode("utf-8") if isinstance(signing_secret, str) else signing_secret
        if len(secret) < 16:
            raise ValueError("signing_secret must be at least 16 bytes")
        self._secret = secret
        self._clock = clock
        self._links: dict[str, ShareLink] = {}

    def _sign(self, link_id: str, nonce: str) -> str:
        msg = f"{link_id}:{nonce}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def create(
        self,
        *,
        workspace_id: str,
        resource_id: str,
        created_by: str,
        policy: SharePolicy | None = None,
        passcode: str | None = None,
    ) -> tuple[str, ShareLink]:
        """Create a share link and return ``(bearer_token, link_record)``."""
        active_policy = policy or SharePolicy()
        if active_policy.require_passcode and not passcode:
            raise ValueError("passcode is required by SharePolicy")

        link_id = secrets.token_hex(6)
        nonce = secrets.token_urlsafe(16)
        sig = self._sign(link_id, nonce)
        now = self._clock()

        salt: str | None = None
        pass_hash: str | None = None
        if passcode:
            salt = secrets.token_hex(16)
            pass_hash = _hash_passcode(passcode, salt)

        link = ShareLink(
            link_id=link_id,
            workspace_id=workspace_id,
            resource_id=resource_id,
            created_by=created_by,
            token_signature=sig,
            created_at=now,
            expires_at=now + active_policy.ttl_seconds,
            policy=active_policy,
            passcode_hash=pass_hash,
            passcode_salt=salt,
        )
        self._links[link_id] = link
        return f"sl_{link_id}_{nonce}", link

    def revoke(self, link_id: str) -> bool:
        """Immediately invalidate a share link."""
        link = self._links.get(link_id)
        if link is None:
            return False
        link.revoked = True
        return True

    def purge_expired(self) -> int:
        """Remove expired links from storage and return the count purged."""
        now = self._clock()
        expired_ids = [lid for lid, link in self._links.items() if now > link.expires_at]
        for lid in expired_ids:
            del self._links[lid]
        return len(expired_ids)

    def list_for_resource(self, workspace_id: str, resource_id: str) -> list[ShareLink]:
        """Return active and historical share links for a specific resource."""
        return [
            link
            for link in self._links.values()
            if link.workspace_id == workspace_id and link.resource_id == resource_id
        ]

    def redeem(
        self,
        token: str,
        *,
        passcode: str | None = None,
        requester_email: str | None = None,
        consume: bool = True,
    ) -> RedemptionResult:
        """Validate a share token against expiry, revocation, domain, passcode, and use cap."""
        parts = token.strip().split("_", 2)
        if len(parts) != 3 or parts[0] != "sl":
            raise ShareLinkError("Malformed share token")
        _, link_id, nonce = parts
        link = self._links.get(link_id)
        if link is None:
            raise ShareLinkError("Share link not found")
        if not hmac.compare_digest(self._sign(link_id, nonce), link.token_signature):
            raise ShareLinkError("Invalid share token signature")
        if link.revoked:
            raise ShareLinkError("Share link has been revoked")
        if self._clock() > link.expires_at:
            raise ShareLinkError("Share link has expired")
        if link.policy.max_uses is not None and link.uses >= link.policy.max_uses:
            raise ShareLinkError("Share link usage limit reached")

        if link.policy.allowed_domains:
            if not requester_email or "@" not in requester_email:
                raise ShareLinkError("Verified email required for domain-restricted link")
            domain = requester_email.rsplit("@", 1)[1].lower()
            allowed = {d.lower() for d in link.policy.allowed_domains}
            if domain not in allowed:
                raise ShareLinkError(f"Email domain '{domain}' is not permitted")

        if link.passcode_hash and link.passcode_salt:
            if not passcode:
                raise ShareLinkError("Passcode required to access share link")
            candidate = _hash_passcode(passcode, link.passcode_salt)
            if not hmac.compare_digest(candidate, link.passcode_hash):
                raise ShareLinkError("Invalid share-link passcode")

        if consume:
            link.uses += 1

        return RedemptionResult(
            link_id=link.link_id,
            workspace_id=link.workspace_id,
            resource_id=link.resource_id,
            permission=link.policy.permission,
            uses_recorded=link.uses,
            expires_at=link.expires_at,
        )

    def extend_expiry(self, link_id: str, extra_seconds: int) -> float:
        """Extend an active link's expiry timestamp by ``extra_seconds``."""
        if extra_seconds <= 0:
            raise ValueError("extra_seconds must be positive")
        link = self._links.get(link_id)
        if link is None or link.revoked:
            raise ShareLinkError("Cannot extend missing or revoked link")
        link.expires_at = max(link.expires_at, self._clock()) + extra_seconds
        return link.expires_at
