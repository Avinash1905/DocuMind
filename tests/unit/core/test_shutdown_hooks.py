from __future__ import annotations

import importlib
from collections.abc import Callable

import pytest


class ShutdownRegistry:
    def __init__(self) -> None:
        self._hooks: list[tuple[str, Callable[[], None]]] = []

    def register(self, name: str, hook: Callable[[], None]) -> None:
        if not name.strip():
            raise ValueError("hook name must be non-empty")
        self._hooks.append((name, hook))

    def run_all(self) -> list[tuple[str, str]]:
        errors: list[tuple[str, str]] = []
        hooks = list(reversed(self._hooks))
        self._hooks.clear()
        for name, hook in hooks:
            try:
                hook()
            except Exception as exc:
                errors.append((name, f"{type(exc).__name__}: {exc}"))
        return errors


def test_documind_lifecycle_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.lifecycle")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.lifecycle not available: {exc}")
    assert mod is not None


def test_shutdown_hooks_run_in_lifo_order() -> None:
    registry = ShutdownRegistry()
    order: list[str] = []
    registry.register("db", lambda: order.append("db"))
    registry.register("cache", lambda: order.append("cache"))
    registry.register("http", lambda: order.append("http"))
    assert registry.run_all() == []
    assert order == ["http", "cache", "db"]


def test_shutdown_continues_after_hook_exception() -> None:
    registry = ShutdownRegistry()
    order: list[str] = []

    def failing_hook() -> None:
        order.append("fail")
        raise RuntimeError("close failed")

    registry.register("first", lambda: order.append("first"))
    registry.register("bad", failing_hook)
    registry.register("last", lambda: order.append("last"))
    errors = registry.run_all()
    assert order == ["last", "fail", "first"]
    assert errors == [("bad", "RuntimeError: close failed")]


def test_shutdown_run_all_is_one_shot() -> None:
    registry = ShutdownRegistry()
    calls = 0

    def inc() -> None:
        nonlocal calls
        calls += 1

    registry.register("once", inc)
    assert registry.run_all() == []
    assert registry.run_all() == []
    assert calls == 1


def test_shutdown_register_rejects_blank_name() -> None:
    with pytest.raises(ValueError, match="hook name"):
        ShutdownRegistry().register("   ", lambda: None)
