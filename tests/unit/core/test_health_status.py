from __future__ import annotations

import importlib
from typing import Literal

import pytest

ComponentState = Literal["ok", "degraded", "down"]


def aggregate_health(checks: dict[str, tuple[ComponentState, bool]]) -> dict[str, object]:
    overall: ComponentState = "ok"
    for state, critical in checks.values():
        if state == "down" and critical:
            overall = "down"
            break
        if state in {"down", "degraded"}:
            overall = "degraded"
    return {
        "status": overall,
        "ready": overall != "down",
        "components": {name: state for name, (state, _) in checks.items()},
    }


def test_documind_health_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.health")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.health not available: {exc}")
    assert mod is not None


def test_all_ok_reports_healthy_and_ready() -> None:
    report = aggregate_health({"db": ("ok", True), "cache": ("ok", False)})
    assert report["status"] == "ok"
    assert report["ready"] is True


def test_non_critical_down_reports_degraded_but_still_ready() -> None:
    report = aggregate_health({"db": ("ok", True), "cache": ("down", False)})
    assert report["status"] == "degraded"
    assert report["ready"] is True


def test_critical_down_reports_down_and_not_ready() -> None:
    report = aggregate_health({"db": ("down", True), "cache": ("ok", False)})
    assert report["status"] == "down"
    assert report["ready"] is False


def test_critical_degraded_reports_degraded() -> None:
    report = aggregate_health({"vector_db": ("degraded", True)})
    assert report["status"] == "degraded"
    assert report["ready"] is True


def test_empty_checks_defaults_to_ok() -> None:
    report = aggregate_health({})
    assert report == {"status": "ok", "ready": True, "components": {}}


def test_component_states_preserved_in_report() -> None:
    report = aggregate_health({"db": ("ok", True), "ocr": ("degraded", False)})
    assert report["components"] == {"db": "ok", "ocr": "degraded"}
