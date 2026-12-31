"""Webhook HMAC-SHA256 signature verification, replay guard, and event routing."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from documind.core.exceptions import AuthenticationError, WebhookError


@dataclass(frozen=True)
class WebhookConfig:
    """Configuration for webhook signature and replay validation."""

    secret: str
    signature_header: str = "X-DocuMind-Signature"
    timestamp_header: str = "X-DocuMind-Timestamp"
    event_id_header: str = "X-DocuMind-Event-Id"
    event_type_header: str = "X-DocuMind-Event"
    max_skew_seconds: int = 300
    max_payload_bytes: int = 5 * 1024 * 1024
    signature_prefix: str = "sha256="
    dedup_cache_size: int = 10_000


@dataclass(frozen=True)
class WebhookEvent:
    """Verified incoming webhook event envelope."""

    event_id: str
    event_type: str
    timestamp: int
    payload: dict[str, Any]
    raw_body: bytes
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class WebhookVerificationResult:
    """Outcome of verifying a webhook request signature and timestamp."""

    valid: bool
    reason: str = ""
    timestamp: int | None = None


def compute_hmac_signature(
    secret: str,
    body: bytes,
    *,
    timestamp: int | str | None = None,
    prefix: str = "sha256=",
) -> str:
    """Compute an HMAC-SHA256 signature over optional timestamp + body bytes."""
    if not secret:
        raise WebhookError("Webhook secret must be non-empty")
    signing_payload = body if timestamp is None else f"{timestamp}.".encode("utf-8") + body
    digest = hmac.new(secret.encode("utf-8"), signing_payload, hashlib.sha256).hexdigest()
    return f"{prefix}{digest}"


def verify_hmac_signature(
    secret: str,
    body: bytes,
    provided_signature: str,
    *,
    timestamp: int | str | None = None,
    prefix: str = "sha256=",
    max_skew_seconds: int | None = 300,
    now: float | None = None,
) -> WebhookVerificationResult:
    """Verify HMAC-SHA256 signature in constant time with optional replay window check."""
    if not secret:
        return WebhookVerificationResult(False, "Webhook secret is not configured")
    if not provided_signature:
        return WebhookVerificationResult(False, "Missing signature header")

    parsed_ts: int | None = None
    if timestamp is not None:
        try:
            parsed_ts = int(str(timestamp).strip())
        except ValueError:
            return WebhookVerificationResult(False, "Invalid timestamp header")
        if max_skew_seconds is not None:
            current = time.time() if now is None else now
            if abs(current - parsed_ts) > max_skew_seconds:
                return WebhookVerificationResult(False, "Webhook timestamp outside allowed window", parsed_ts)

    expected = compute_hmac_signature(secret, body, timestamp=parsed_ts, prefix=prefix)
    if not hmac.compare_digest(expected, provided_signature.strip()):
        return WebhookVerificationResult(False, "Signature mismatch", parsed_ts)
    return WebhookVerificationResult(True, "ok", parsed_ts)


WebhookCallback = Callable[[WebhookEvent], Any]


class EventRouter:
    """Dispatches verified webhook events to registered event-type handlers."""

    def __init__(self) -> None:
        self._handlers: dict[str, list[WebhookCallback]] = {}
        self._wildcards: list[WebhookCallback] = []

    def on(self, event_type: str, handler: WebhookCallback) -> None:
        """Register a handler for a specific event type or '*' wildcard."""
        key = event_type.strip()
        if key == "*":
            self._wildcards.append(handler)
        else:
            self._handlers.setdefault(key, []).append(handler)

    def dispatch(self, event: WebhookEvent) -> list[Any]:
        """Invoke matching handlers for event and return their results."""
        results: list[Any] = []
        for handler in (*self._handlers.get(event.event_type, ()), *self._wildcards):
            results.append(handler(event))
        return results

    def registered_events(self) -> list[str]:
        """Return sorted event types with registered handlers."""
        return sorted(self._handlers.keys())


class WebhookHandler:
    """Validates, deduplicates, parses, and dispatches incoming webhook requests."""

    def __init__(
        self,
        config: WebhookConfig,
        *,
        router: EventRouter | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.router = router or EventRouter()
        self._clock = clock
        self._lock = threading.Lock()
        self._seen_ids: OrderedDict[str, float] = OrderedDict()

    @staticmethod
    def _lookup_header(headers: Mapping[str, str], target: str) -> str:
        lower = target.lower()
        for key, value in headers.items():
            if key.lower() == lower:
                return value
        return ""

    def _record_event_id(self, event_id: str) -> bool:
        if not event_id:
            return True
        with self._lock:
            if event_id in self._seen_ids:
                return False
            self._seen_ids[event_id] = self._clock()
            while len(self._seen_ids) > self.config.dedup_cache_size:
                self._seen_ids.popitem(last=False)
            return True

    def parse_and_verify(self, body: bytes, headers: Mapping[str, str]) -> WebhookEvent:
        """Verify payload bounds, signature, timestamp skew, and JSON structure."""
        if len(body) > self.config.max_payload_bytes:
            raise WebhookError(
                f"Webhook payload exceeds max_payload_bytes ({len(body)} > {self.config.max_payload_bytes})"
            )
        signature = self._lookup_header(headers, self.config.signature_header)
        timestamp_raw = self._lookup_header(headers, self.config.timestamp_header) or None
        result = verify_hmac_signature(
            self.config.secret,
            body,
            signature,
            timestamp=timestamp_raw,
            prefix=self.config.signature_prefix,
            max_skew_seconds=self.config.max_skew_seconds,
            now=self._clock(),
        )
        if not result.valid:
            raise AuthenticationError(
                f"Webhook verification failed: {result.reason}",
                details={"reason": result.reason},
            )
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WebhookError(f"Invalid webhook JSON body: {exc}", cause=exc) from exc
        if not isinstance(payload, dict):
            raise WebhookError("Webhook JSON payload must be an object")

        event_id = self._lookup_header(headers, self.config.event_id_header) or str(
            payload.get("event_id", "")
        )
        event_type = self._lookup_header(headers, self.config.event_type_header) or str(
            payload.get("event_type", "unknown")
        )
        return WebhookEvent(
            event_id=event_id,
            event_type=event_type,
            timestamp=result.timestamp or int(self._clock()),
            payload=payload,
            raw_body=body,
            headers={k.lower(): v for k, v in headers.items()},
        )

    def handle(self, body: bytes, headers: Mapping[str, str]) -> tuple[WebhookEvent, bool, list[Any]]:
        """Verify and route a webhook. Returns (event, processed, handler_results)."""
        event = self.parse_and_verify(body, headers)
        if not self._record_event_id(event.event_id):
            return event, False, []
        return event, True, self.router.dispatch(event)
