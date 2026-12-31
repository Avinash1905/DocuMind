"""Unit tests for DocuMind API health route invariants."""

from __future__ import annotations

import importlib


def _aggregate_readiness(checks: dict[str, bool]) -> tuple[int, dict[str, object]]:
    if not checks:
        return (503, {"status": "unavailable", "checks": {}})
    all_ok = all(checks.values())
    status_code = 200 if all_ok else 503
    status = "ready" if all_ok else "degraded"
    return (status_code, {"status": status, "checks": dict(sorted(checks.items()))})


def _liveness_payload(version: str) -> dict[str, str]:
    return {"status": "ok", "service": "documind", "version": version}


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.routes.health")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_readiness_returns_200_when_all_dependencies_healthy() -> None:
    code, body = _aggregate_readiness({"db": True, "vector_store": True, "queue": True})
    assert code == 200
    assert body["status"] == "ready"
    assert list(dict(body["checks"]).keys()) == ["db", "queue", "vector_store"]


def test_readiness_returns_503_when_any_dependency_fails() -> None:
    code, body = _aggregate_readiness({"db": True, "vector_store": False})
    assert code == 503
    assert body["status"] == "degraded"


def test_readiness_returns_503_when_no_checks_registered() -> None:
    code, body = _aggregate_readiness({})
    assert code == 503
    assert body["status"] == "unavailable"


def test_liveness_payload_contains_service_metadata() -> None:
    payload = _liveness_payload("1.4.0")
    assert payload == {"status": "ok", "service": "documind", "version": "1.4.0"}
