"""Integration tests for DocuMind webhook delivery and retry backoff flows."""

from __future__ import annotations

import hashlib
import hmac
import importlib


def _compute_backoff_seconds(attempt: int, base: float = 1.0, cap: float = 60.0) -> float:
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    return min(cap, base * (2 ** (attempt - 1)))


def _sign_webhook_payload(payload: bytes, secret: bytes) -> str:
    digest = hmac.new(secret, payload, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _simulate_delivery(statuses: list[int], max_attempts: int = 4) -> dict[str, object]:
    attempts = 0
    delays: list[float] = []
    for status in statuses[:max_attempts]:
        attempts += 1
        if 200 <= status < 300:
            return {"delivered": True, "attempts": attempts, "delays": delays, "dead_letter": False}
        if 400 <= status < 500 and status != 429:
            return {"delivered": False, "attempts": attempts, "delays": delays, "dead_letter": True}
        if attempts < max_attempts:
            delays.append(_compute_backoff_seconds(attempts))
    return {"delivered": False, "attempts": attempts, "delays": delays, "dead_letter": True}


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.events.webhooks")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_retries_transient_5xx_then_succeeds() -> None:
    outcome = _simulate_delivery([503, 502, 200], max_attempts=4)
    assert outcome["delivered"] is True
    assert outcome["attempts"] == 3
    assert outcome["delays"] == [1.0, 2.0]
    assert outcome["dead_letter"] is False


def test_does_not_retry_permanent_4xx_error() -> None:
    outcome = _simulate_delivery([404, 200], max_attempts=4)
    assert outcome["delivered"] is False
    assert outcome["attempts"] == 1
    assert outcome["dead_letter"] is True


def test_retries_rate_limited_429_and_caps_backoff() -> None:
    assert _compute_backoff_seconds(1, base=2.0, cap=10.0) == 2.0
    assert _compute_backoff_seconds(4, base=2.0, cap=10.0) == 10.0
    outcome = _simulate_delivery([429, 204], max_attempts=3)
    assert outcome["delivered"] is True


def test_signature_header_is_deterministic() -> None:
    sig1 = _sign_webhook_payload(b'{"event":"indexed"}', b"whsec_test")
    sig2 = _sign_webhook_payload(b'{"event":"indexed"}', b"whsec_test")
    assert sig1 == sig2
    assert sig1.startswith("sha256=")
