"""PBKDF2 key derivation, password hashing, and HMAC-authenticated envelopes."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import struct
from dataclasses import dataclass
from typing import Mapping

DEFAULT_ITERATIONS = 200_000
_KEY_LENGTH = 32


class CryptoError(ValueError):
    """Raised when signature verification, envelope unsealing, or key lookup fails."""


def _b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text.encode("ascii"))


def derive_key(
    secret: bytes | str,
    salt: bytes,
    *,
    iterations: int = DEFAULT_ITERATIONS,
    length: int = _KEY_LENGTH,
) -> bytes:
    """Derive a fixed-length key using PBKDF2-HMAC-SHA256."""
    if iterations < 10_000:
        raise ValueError("iterations must be at least 10000")
    if length <= 0:
        raise ValueError("length must be positive")
    raw = secret.encode("utf-8") if isinstance(secret, str) else secret
    return hashlib.pbkdf2_hmac("sha256", raw, salt, iterations, dklen=length)


def hash_password(password: str, *, iterations: int = DEFAULT_ITERATIONS) -> str:
    """Hash ``password`` into a self-describing PBKDF2-SHA256 encoded string."""
    if not password:
        raise ValueError("password must be non-empty")
    salt = secrets.token_bytes(16)
    digest = derive_key(password, salt, iterations=iterations, length=32)
    return f"pbkdf2_sha256${iterations}${_b64e(salt)}${_b64e(digest)}"


def verify_password(password: str, encoded: str) -> bool:
    """Verify ``password`` against a stored ``pbkdf2_sha256$...`` digest."""
    parts = encoded.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = _b64d(parts[2])
        expected = _b64d(parts[3])
    except Exception:
        return False
    actual = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iterations, dklen=len(expected)
    )
    return hmac.compare_digest(actual, expected)


def _xor_keystream(key: bytes, nonce: bytes, data: bytes) -> bytes:
    """Generate a deterministic HMAC-SHA256 counter-mode keystream and XOR with ``data``."""
    out = bytearray(len(data))
    block_size = 32
    offset = 0
    counter = 0
    while offset < len(data):
        counter_bytes = struct.pack(">Q", counter)
        block = hmac.new(key, nonce + counter_bytes, hashlib.sha256).digest()
        chunk_len = min(block_size, len(data) - offset)
        for idx in range(chunk_len):
            out[offset + idx] = data[offset + idx] ^ block[idx]
        offset += chunk_len
        counter += 1
    return bytes(out)


def _split_subkeys(master_key: bytes, salt: bytes) -> tuple[bytes, bytes]:
    enc_key = hmac.new(master_key, b"enc:" + salt, hashlib.sha256).digest()
    mac_key = hmac.new(master_key, b"mac:" + salt, hashlib.sha256).digest()
    return enc_key, mac_key


@dataclass(frozen=True)
class Envelope:
    """Authenticated versioned ciphertext envelope supporting key rotation."""

    version: int
    key_id: str
    nonce: str
    salt: str
    ciphertext: str
    mac: str
    aad: str = ""

    def to_json(self) -> str:
        """Serialize the envelope to compact JSON."""
        return json.dumps(
            {
                "v": self.version,
                "kid": self.key_id,
                "nonce": self.nonce,
                "salt": self.salt,
                "ct": self.ciphertext,
                "mac": self.mac,
                "aad": self.aad,
            },
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, raw: str) -> Envelope:
        """Deserialize an envelope from JSON."""
        try:
            data = json.loads(raw)
            return cls(
                version=int(data["v"]),
                key_id=str(data["kid"]),
                nonce=str(data["nonce"]),
                salt=str(data["salt"]),
                ciphertext=str(data["ct"]),
                mac=str(data["mac"]),
                aad=str(data.get("aad", "")),
            )
        except Exception as exc:
            raise CryptoError("Invalid envelope JSON") from exc


def seal_envelope(
    plaintext: bytes,
    master_key: bytes,
    *,
    key_id: str = "k1",
    aad: bytes = b"",
) -> Envelope:
    """Seal ``plaintext`` into an encrypt-then-MAC envelope using HMAC-SHA256."""
    if len(master_key) < 16:
        raise ValueError("master_key must be at least 16 bytes")
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    enc_key, mac_key = _split_subkeys(master_key, salt)
    ciphertext = _xor_keystream(enc_key, nonce, plaintext)

    mac_input = b"|".join(
        [b"1", key_id.encode("utf-8"), salt, nonce, aad, ciphertext]
    )
    tag = hmac.new(mac_key, mac_input, hashlib.sha256).digest()
    return Envelope(
        version=1,
        key_id=key_id,
        nonce=_b64e(nonce),
        salt=_b64e(salt),
        ciphertext=_b64e(ciphertext),
        mac=_b64e(tag),
        aad=_b64e(aad) if aad else "",
    )


def open_envelope(
    envelope: Envelope,
    keyring: Mapping[str, bytes],
    *,
    expected_aad: bytes | None = None,
) -> bytes:
    """Verify MAC and decrypt ``envelope`` using the matching key from ``keyring``."""
    if envelope.version != 1:
        raise CryptoError(f"Unsupported envelope version: {envelope.version}")
    master_key = keyring.get(envelope.key_id)
    if master_key is None:
        raise CryptoError(f"Unknown key_id '{envelope.key_id}'")
    try:
        salt = _b64d(envelope.salt)
        nonce = _b64d(envelope.nonce)
        ciphertext = _b64d(envelope.ciphertext)
        tag = _b64d(envelope.mac)
        aad = _b64d(envelope.aad) if envelope.aad else b""
    except Exception as exc:
        raise CryptoError("Corrupt base64 field in envelope") from exc

    if expected_aad is not None and aad != expected_aad:
        raise CryptoError("Envelope AAD mismatch")

    enc_key, mac_key = _split_subkeys(master_key, salt)
    mac_input = b"|".join(
        [b"1", envelope.key_id.encode("utf-8"), salt, nonce, aad, ciphertext]
    )
    expected_tag = hmac.new(mac_key, mac_input, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise CryptoError("Envelope authentication tag mismatch")

    return _xor_keystream(enc_key, nonce, ciphertext)


def sign_payload(payload: bytes, key: bytes) -> str:
    """Return a hex-encoded HMAC-SHA256 signature for ``payload``."""
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def verify_payload(payload: bytes, signature_hex: str, key: bytes) -> bool:
    """Constant-time verification of a hex-encoded HMAC-SHA256 signature."""
    expected = sign_payload(payload, key)
    return hmac.compare_digest(expected, signature_hex)
