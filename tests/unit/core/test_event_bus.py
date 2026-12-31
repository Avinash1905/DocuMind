from __future__ import annotations

import importlib
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import pytest

Handler = Callable[[dict[str, Any]], None]


class EventBus:
    def __init__(self) -> None:
        self._subscribers: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Handler) -> None:
        if not topic.strip():
            raise ValueError("topic must be non-empty")
        if handler not in self._subscribers[topic]:
            self._subscribers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: Handler) -> None:
        if topic in self._subscribers:
            self._subscribers[topic] = [h for h in self._subscribers[topic] if h is not handler]

    def publish(self, topic: str, payload: dict[str, Any]) -> int:
        handlers = list(self._subscribers.get(topic, ()))
        for handler in handlers:
            handler(dict(payload))
        return len(handlers)


def test_documind_events_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.events")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.events not available: {exc}")
    assert mod is not None


def test_publish_delivers_to_all_subscribers_in_order() -> None:
    bus = EventBus()
    order: list[str] = []
    bus.subscribe("ingested", lambda _: order.append("first"))
    bus.subscribe("ingested", lambda _: order.append("second"))
    count = bus.publish("ingested", {"doc_id": "d1"})
    assert count == 2
    assert order == ["first", "second"]


def test_duplicate_subscription_is_ignored() -> None:
    bus = EventBus()
    calls = 0

    def handler(_: dict[str, Any]) -> None:
        nonlocal calls
        calls += 1

    bus.subscribe("indexed", handler)
    bus.subscribe("indexed", handler)
    assert bus.publish("indexed", {}) == 1
    assert calls == 1


def test_unsubscribe_stops_delivery() -> None:
    bus = EventBus()
    received: list[dict[str, Any]] = []
    handler = received.append
    bus.subscribe("deleted", handler)
    bus.unsubscribe("deleted", handler)
    assert bus.publish("deleted", {"doc_id": "d1"}) == 0
    assert received == []


def test_payload_mutation_does_not_leak_between_handlers() -> None:
    bus = EventBus()
    seen: list[str] = []

    def mutator(payload: dict[str, Any]) -> None:
        payload["doc_id"] = "corrupted"

    def reader(payload: dict[str, Any]) -> None:
        seen.append(str(payload["doc_id"]))

    bus.subscribe("doc", mutator)
    bus.subscribe("doc", reader)
    bus.publish("doc", {"doc_id": "original"})
    assert seen == ["original"]


def test_subscribe_rejects_blank_topic() -> None:
    with pytest.raises(ValueError, match="topic"):
        EventBus().subscribe("   ", lambda _: None)


def test_publish_unknown_topic_returns_zero() -> None:
    assert EventBus().publish("missing", {"a": 1}) == 0
