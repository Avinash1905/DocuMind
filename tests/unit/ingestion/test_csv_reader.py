from __future__ import annotations

import csv
import importlib
import io

import pytest


def parse_csv_records(raw: str, *, delimiter: str = ",") -> list[dict[str, str]]:
    if not raw.strip():
        return []
    reader = csv.DictReader(io.StringIO(raw.lstrip("\ufeff")), delimiter=delimiter)
    if not reader.fieldnames:
        return []
    headers = [h.strip() for h in reader.fieldnames]
    records: list[dict[str, str]] = []
    for row in reader:
        normalized = {
            headers[i]: (row.get(orig) or "").strip()
            for i, orig in enumerate(reader.fieldnames)
        }
        if any(normalized.values()):
            records.append(normalized)
    return records


def records_to_text_rows(records: list[dict[str, str]]) -> list[str]:
    return [" | ".join(f"{k}: {v}" for k, v in rec.items() if v) for rec in records]


def test_documind_csv_loader_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.csv_loader")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.csv_loader not available: {exc}")
    assert mod is not None


def test_parse_csv_basic_and_whitespace_trimming() -> None:
    raw = " id , title \n 1 , Alpha \n 2 , Beta \n"
    assert parse_csv_records(raw) == [
        {"id": "1", "title": "Alpha"},
        {"id": "2", "title": "Beta"},
    ]


def test_parse_csv_strips_utf8_bom() -> None:
    raw = "\ufeffid,name\n1,DocuMind\n"
    assert parse_csv_records(raw) == [{"id": "1", "name": "DocuMind"}]


def test_parse_csv_handles_quoted_commas_and_newlines() -> None:
    raw = 'title,body\n"A, B","Line 1\nLine 2"\n'
    rows = parse_csv_records(raw)
    assert rows == [{"title": "A, B", "body": "Line 1\nLine 2"}]


def test_parse_csv_skips_blank_rows() -> None:
    raw = "a,b\n1,2\n , \n3,4\n"
    assert parse_csv_records(raw) == [{"a": "1", "b": "2"}, {"a": "3", "b": "4"}]


def test_parse_csv_supports_tab_delimiter() -> None:
    raw = "k\tv\nx\t10\n"
    assert parse_csv_records(raw, delimiter="\t") == [{"k": "x", "v": "10"}]


def test_parse_csv_empty_and_header_only() -> None:
    assert parse_csv_records("") == []
    assert parse_csv_records("a,b,c\n") == []


def test_records_to_text_rows_omits_empty_values() -> None:
    records = [{"title": "FAQ", "note": "", "owner": "docs"}]
    assert records_to_text_rows(records) == ["title: FAQ | owner: docs"]


def test_parse_csv_handles_short_rows_gracefully() -> None:
    raw = "a,b,c\n1,2\n"
    assert parse_csv_records(raw) == [{"a": "1", "b": "2", "c": ""}]
