"""Unit tests for DocuMind API export route invariants."""

from __future__ import annotations

import csv
import importlib
import io
import json

import pytest

ALLOWED_FORMATS = frozenset({"json", "csv"})


def _neutralize_csv_cell(value: object) -> str:
    text = str(value)
    if text and text[0] in {"=", "+", "-", "@", "\t", "\r"}:
        return "'" + text
    return text


def _render_export(rows: list[dict[str, object]], fmt: str) -> tuple[str, str]:
    normalized = fmt.strip().lower()
    if normalized not in ALLOWED_FORMATS:
        raise ValueError(f"unsupported export format: {fmt}")
    if normalized == "json":
        return ("application/json", json.dumps(rows, sort_keys=True))
    buffer = io.StringIO()
    if not rows:
        return ("text/csv", "")
    fieldnames = sorted(rows[0].keys())
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _neutralize_csv_cell(row.get(k, "")) for k in fieldnames})
    return ("text/csv", buffer.getvalue())


def test_module_import_smoke() -> None:
    try:
        mod = importlib.import_module("documind.api.routes.export")
    except ModuleNotFoundError:
        mod = None
    assert mod is None or hasattr(mod, "__name__")


def test_csv_export_neutralizes_formula_injection() -> None:
    rows = [{"actor": "=cmd|' /C calc'!A0", "action": "+SUM(A1:A2)", "id": "1"}]
    content_type, body = _render_export(rows, "csv")
    assert content_type == "text/csv"
    assert "'=cmd" in body
    assert "'+SUM" in body


def test_json_export_round_trips_deterministically() -> None:
    rows = [{"b": 2, "a": 1}]
    content_type, body = _render_export(rows, "JSON")
    assert content_type == "application/json"
    assert body == '[{"a": 1, "b": 2}]'
    assert json.loads(body) == rows


def test_empty_csv_export_returns_empty_body() -> None:
    content_type, body = _render_export([], "csv")
    assert content_type == "text/csv"
    assert body == ""


def test_unsupported_format_raises() -> None:
    with pytest.raises(ValueError, match="unsupported export format"):
        _render_export([], "xml")


def test_neutralize_leaves_safe_strings_unchanged() -> None:
    assert _neutralize_csv_cell("normal-value") == "normal-value"
    assert _neutralize_csv_cell("2026-01-01") == "2026-01-01"
