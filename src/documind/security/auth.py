"""Authentication context, HS256 JWT handling, and API-key verification."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence


class AuthenticationError(PermissionError):
    """Raised when a bearer token or API key fails verification."""


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


@dataclass(frozen=True)
class AuthContext:
    """Verified caller identity attached to workspace requests."""

    subject_id: str
    workspace_id: str
    roles: frozenset[str] = field(default_factory=frozenset)
    scopes: frozenset[str] = field(default_factory=frozenset)
    auth_method: str = "jwt"
    attributes: dict[str, str] = field(default_factory=dict)

    def has_scope(self, scope: str) -> bool:
        """Return True if the caller holds ``scope`` or wildcard ``*``."""
        return "*" in self.scopes or scope in self.scopes

    def has_role(self, role: str) -> bool:
        """Return True if the caller holds ``role``."""
        return role in self.roles


class JWTManager:
    """Minimal HS256 JWT signer and verifier using stdlib ``hmac`` and ``hashlib``."""

    def __init__(
        self,
        secret: bytes | str,
        *,
        issuer: str = "documind",
        leeway_seconds: int = 30,
        clock: Callable[[], float] = time.time,
    ) -> None:
        raw_secret = secret.encode("utf-8") if isinstance(secret, str) else secret
        if len(raw_secret) < 16:
            raise ValueError("JWT secret must be at least 16 bytes")
        self._secret = raw_secret
        self._issuer = issuer
        self._leeway = max(0, leeway_seconds)
        self._clock = clock

    def _sign(self, signing_input: bytes) -> bytes:
        return hmac.new(self._secret, signing_input, hashlib.sha256).digest()

    def issue(
        self,
        subject_id: str,
        workspace_id: str,
        *,
        roles: Sequence[str] = (),
        scopes: Sequence[str] = (),
        ttl_seconds: int = 3600,
        extra_claims: Mapping[str, Any] | None = None,
    ) -> str:
        """Create a signed HS256 JWT for the given identity and TTL."""
        now = int(self._clock())
        header = {"alg": "HS256", "typ": "JWT"}
        payload: dict[str, Any] = {
            "iss": self._issuer,
            "sub": subject_id,
            "wid": workspace_id,
            "roles": sorted(set(roles)),
            "scopes": sorted(set(scopes)),
            "iat": now,
            "nbf": now,
            "exp": now + max(1, ttl_seconds),
            "jti": secrets.token_hex(8),
        }
        if extra_claims:
            for key, value in extra_claims.items():
                if key not in payload:
                    payload[key] = value
        head_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode())
        body_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
        signing_input = f"{head_b64}.{body_b64}".encode("ascii")
        sig_b64 = _b64url_encode(self._sign(signing_input))
        return f"{head_b64}.{body_b64}.{sig_b64}"

    def verify(self, token: str, *, required_scopes: Sequence[str] = ()) -> AuthContext:
        """Verify token signature, timing claims, issuer, and required scopes."""
        parts = token.strip().split(".")
        if len(parts) != 3:
            raise AuthenticationError("Malformed JWT token")
        head_b64, body_b64, sig_b64 = parts
        try:
            header = json.loads(_b64url_decode(head_b64))
            payload = json.loads(_b64url_decode(body_b64))
            signature = _b64url_decode(sig_b64)
        except Exception as exc:
            raise AuthenticationError("Invalid JWT encoding") from exc

        if header.get("alg") != "HS256":
            raise AuthenticationError(f"Unsupported JWT algorithm: {header.get('alg')}")

        signing_input = f"{head_b64}.{body_b64}".encode("ascii")
        expected = self._sign(signing_input)
        if not hmac.compare_digest(signature, expected):
            raise AuthenticationError("JWT signature mismatch")

        now = self._clock()
        if payload.get("iss") != self._issuer:
            raise AuthenticationError("JWT issuer mismatch")
        if now > float(payload.get("exp", 0)) + self._leeway:
            raise AuthenticationError("JWT has expired")
        if now + self._leeway < float(payload.get("nbf", 0)):
            raise AuthenticationError("JWT is not yet valid")

        subject = str(payload.get("sub", ""))
        workspace = str(payload.get("wid", ""))
        if not subject or not workspace:
            raise AuthenticationError("JWT missing required 'sub' or 'wid' claim")

        context = AuthContext(
            subject_id=subject,
            workspace_id=workspace,
            roles=frozenset(str(r) for r in payload.get("roles", ())),
            scopes=frozenset(str(s) for s in payload.get("scopes", ())),
            auth_method="jwt",
        )
        missing = [scope for scope in required_scopes if not context.has_scope(scope)]
        if missing:
            raise AuthenticationError(f"Missing required scope(s): {', '.join(missing)}")
        return context


@dataclass(frozen=True)
class APIKeyRecord:
    """Stored metadata for an issued API key (plaintext is never stored)."""

    key_id: str
    prefix: str
    secret_hash: str
    subject_id: str
    workspace_id: str
    roles: frozenset[str]
    scopes: frozenset[str]
    expires_at: float | None = None
    revoked: bool = False


class APIKeyStore:
    """Issue, store, revoke, and verify prefixed API keys using SHA-256 digests."""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self._records: dict[str, APIKeyRecord] = {}
        self._clock = clock

    @staticmethod
    def _hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def create(
        self,
        subject_id: str,
        workspace_id: str,
        *,
        roles: Sequence[str] = (),
        scopes: Sequence[str] = (),
        ttl_seconds: int | None = 90 * 86400,
    ) -> tuple[str, APIKeyRecord]:
        """Generate a new API key returning ``(plaintext_key, stored_record)``."""
        key_id = secrets.token_hex(4)
        secret_part = secrets.token_urlsafe(24)
        raw_key = f"dm_{key_id}_{secret_part}"
        expires_at = self._clock() + ttl_seconds if ttl_seconds is not None else None
        record = APIKeyRecord(
            key_id=key_id,
            prefix=raw_key[:10],
            secret_hash=self._hash_key(raw_key),
            subject_id=subject_id,
            workspace_id=workspace_id,
            roles=frozenset(roles),
            scopes=frozenset(scopes),
            expires_at=expires_at,
        )
        self._records[key_id] = record
        return raw_key, record

    def revoke(self, key_id: str) -> bool:
        """Mark an existing key as revoked; returns False if unknown."""
        rec = self._records.get(key_id)
        if rec is None:
            return False
        self._records[key_id] = APIKeyRecord(
            key_id=rec.key_id,
            prefix=rec.prefix,
            secret_hash=rec.secret_hash,
            subject_id=rec.subject_id,
            workspace_id=rec.workspace_id,
            roles=rec.roles,
            scopes=rec.scopes,
            expires_at=rec.expires_at,
            revoked=True,
        )
        return True

    def verify(self, raw_key: str, *, required_scopes: Sequence[str] = ()) -> AuthContext:
        """Validate a presented API key and return its ``AuthContext``."""
        parts = raw_key.strip().split("_", 2)
        if len(parts) != 3 or parts[0] != "dm":
            raise AuthenticationError("Malformed API key")
        record = self._records.get(parts[1])
        if record is None or record.revoked:
            raise AuthenticationError("API key not found or revoked")
        if not hmac.compare_digest(self._hash_key(raw_key.strip()), record.secret_hash):
            raise AuthenticationError("Invalid API key secret")
        if record.expires_at is not None and self._clock() > record.expires_at:
            raise AuthenticationError("API key has expired")

        context = AuthContext(
            subject_id=record.subject_id,
            workspace_id=record.workspace_id,
            roles=record.roles,
            scopes=record.scopes,
            auth_method="api_key",
        )
        missing = [scope for scope in required_scopes if not context.has_scope(scope)]
        if missing:
            raise AuthenticationError(f"Missing required scope(s): {', '.join(missing)}")
        return context
