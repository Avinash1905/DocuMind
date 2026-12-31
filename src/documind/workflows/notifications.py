"""Webhook notification subscriptions, templating, signing, and dispatch."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


@dataclass(frozen=True)
class NotificationTemplate:
    """Reusable message template supporting ``{{variable}}`` substitution."""

    template_id: str
    event_type: str
    subject: str
    body: str

    def render(self, context: Mapping[str, Any]) -> tuple[str, str]:
        """Render subject and body using values from ``context``."""
        def _sub(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in context:
                raise KeyError(f"Template '{self.template_id}' missing variable '{key}'")
            return str(context[key])

        return _VAR_RE.sub(_sub, self.subject), _VAR_RE.sub(_sub, self.body)


@dataclass(frozen=True)
class WebhookSubscription:
    """Endpoint subscribed to one or more DocuMind workflow event types."""

    subscription_id: str
    workspace_id: str
    url: str
    secret: str
    events: frozenset[str] = field(default_factory=lambda: frozenset({"*"}))
    active: bool = True

    def accepts(self, workspace_id: str, event_type: str) -> bool:
        """Return True if this subscription should receive the event."""
        if not self.active or self.workspace_id != workspace_id:
            return False
        return "*" in self.events or event_type in self.events


@dataclass(frozen=True)
class WebhookDelivery:
    """Signed outbound HTTP payload prepared for transport."""

    delivery_id: str
    subscription_id: str
    url: str
    event_type: str
    timestamp: int
    body_json: str
    headers: dict[str, str]


@dataclass(frozen=True)
class DeliveryReceipt:
    """Audit outcome recorded after attempting webhook dispatch."""

    delivery_id: str
    subscription_id: str
    event_type: str
    delivered: bool
    status_code: int
    error: str = ""
    attempts: int = 1


TransportFn = Callable[[WebhookDelivery], int]


def sign_webhook_payload(secret: str, timestamp: int, body_json: str) -> str:
    """Compute an HMAC-SHA256 signature header over timestamp and body."""
    signed_content = f"{timestamp}.{body_json}".encode("utf-8")
    digest = hmac.new(secret.encode("utf-8"), signed_content, hashlib.sha256).hexdigest()
    return f"t={timestamp},v1={digest}"


def verify_webhook_signature(secret: str, signature_header: str, body_json: str) -> bool:
    """Verify a ``t=<ts>,v1=<hex>`` signature header in constant time."""
    parts = dict(item.split("=", 1) for item in signature_header.split(",") if "=" in item)
    if "t" not in parts or "v1" not in parts:
        return False
    try:
        timestamp = int(parts["t"])
    except ValueError:
        return False
    expected = sign_webhook_payload(secret, timestamp, body_json)
    return hmac.compare_digest(expected, signature_header)


class NotificationDispatcher:
    """Render templates, sign webhook payloads, and deliver to matching subscribers."""

    def __init__(
        self,
        *,
        transport: TransportFn | None = None,
        max_retries: int = 2,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._transport: TransportFn = transport or (lambda _: 200)
        self._max_retries = max(0, max_retries)
        self._clock = clock
        self._templates: dict[str, NotificationTemplate] = {}
        self._subscriptions: dict[str, WebhookSubscription] = {}
        self._receipts: list[DeliveryReceipt] = []

    def register_template(self, template: NotificationTemplate) -> None:
        """Register or replace a template keyed by ``event_type``."""
        self._templates[template.event_type] = template

    def subscribe(self, subscription: WebhookSubscription) -> None:
        """Register a webhook subscription."""
        self._subscriptions[subscription.subscription_id] = subscription

    def unsubscribe(self, subscription_id: str) -> bool:
        """Remove a webhook subscription by ID."""
        return self._subscriptions.pop(subscription_id, None) is not None

    def receipts(self) -> tuple[DeliveryReceipt, ...]:
        """Return immutable delivery history."""
        return tuple(self._receipts)

    def dispatch(
        self,
        *,
        workspace_id: str,
        event_type: str,
        data: Mapping[str, Any],
    ) -> list[DeliveryReceipt]:
        """Emit an event to all matching active workspace webhook subscriptions."""
        template = self._templates.get(event_type)
        if template is not None:
            subject, message = template.render(data)
        else:
            subject = event_type
            message = json.dumps(dict(data), sort_keys=True)

        ts = int(self._clock())
        payload = {
            "event_type": event_type,
            "workspace_id": workspace_id,
            "timestamp": ts,
            "subject": subject,
            "message": message,
            "data": dict(data),
        }
        body_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        results: list[DeliveryReceipt] = []

        for sub in sorted(self._subscriptions.values(), key=lambda s: s.subscription_id):
            if not sub.accepts(workspace_id, event_type):
                continue
            delivery_id = uuid.uuid4().hex
            sig = sign_webhook_payload(sub.secret, ts, body_json)
            delivery = WebhookDelivery(
                delivery_id=delivery_id,
                subscription_id=sub.subscription_id,
                url=sub.url,
                event_type=event_type,
                timestamp=ts,
                body_json=body_json,
                headers={
                    "Content-Type": "application/json",
                    "X-DocuMind-Event": event_type,
                    "X-DocuMind-Delivery": delivery_id,
                    "X-DocuMind-Signature": sig,
                },
            )
            receipt = self._send_with_retry(delivery)
            self._receipts.append(receipt)
            results.append(receipt)

        return results

    def _send_with_retry(self, delivery: WebhookDelivery) -> DeliveryReceipt:
        last_status = 0
        last_error = ""
        for attempt in range(1, self._max_retries + 2):
            try:
                status = int(self._transport(delivery))
                last_status = status
                if 200 <= status < 300:
                    return DeliveryReceipt(
                        delivery.delivery_id,
                        delivery.subscription_id,
                        delivery.event_type,
                        True,
                        status,
                        "",
                        attempt,
                    )
                last_error = f"HTTP {status}"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
        return DeliveryReceipt(
            delivery.delivery_id,
            delivery.subscription_id,
            delivery.event_type,
            False,
            last_status,
            last_error,
            self._max_retries + 1,
        )


def build_default_templates() -> list[NotificationTemplate]:
    """Return built-in notification templates for common DocuMind events."""
    return [
        NotificationTemplate(
            "tpl_workflow_done",
            "workflow.completed",
            "Workflow {{workflow_name}} completed",
            "Run {{run_id}} finished with status {{status}} in {{duration_ms}} ms.",
        ),
        NotificationTemplate(
            "tpl_sla_breach",
            "workflow.sla_breached",
            "SLA breached for {{workflow_name}}",
            "Run {{run_id}} exceeded target {{target_seconds}}s (elapsed {{elapsed_seconds}}s).",
        ),
    ]
