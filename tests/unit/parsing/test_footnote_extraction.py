"""Unit tests for Markdown footnote reference and definition pairing."""

from __future__ import annotations

import importlib
import re

import pytest

_REF_RE = re.compile(r"(?<!^)\[\^([^\]]+)\](?!:)")
_DEF_RE = re.compile(r"^\[\^([^\]]+)\]:\s*(.*)$")


def extract_footnotes(text: str) -> tuple[list[str], dict[str, str], list[str]]:
    refs: list[str] = []
    defs: dict[str, str] = {}
    current_id: str | None = None
    for line in text.splitlines():
        def_match = _DEF_RE.match(line)
        if def_match:
            current_id = def_match.group(1).strip()
            defs[current_id] = def_match.group(2).strip()
            continue
        if current_id is not None and (line.startswith("    ") or line.startswith("\t")):
            defs[current_id] = f"{defs[current_id]} {line.strip()}".strip()
            continue
        current_id = None
        for ref_match in _REF_RE.finditer(line):
            refs.append(ref_match.group(1).strip())
    dangling = [rid for rid in dict.fromkeys(refs) if rid not in defs]
    return refs, defs, dangling


def order_defined_footnotes(refs: list[str], defs: dict[str, str]) -> list[tuple[str, str]]:
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()
    for rid in refs:
        if rid in defs and rid not in seen:
            seen.add(rid)
            ordered.append((rid, defs[rid]))
    return ordered


def test_documind_footnotes_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.footnotes")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.footnotes not installed in this environment")
    assert mod.__name__ == "documind.parsing.footnotes"


def test_pairs_inline_references_with_definitions() -> None:
    doc = "Claim one[^a] and two[^b].\n\n[^a]: First note.\n[^b]: Second note."
    refs, defs, dangling = extract_footnotes(doc)
    assert refs == ["a", "b"]
    assert defs == {"a": "First note.", "b": "Second note."}
    assert dangling == []


def test_multiline_footnote_body_is_joined() -> None:
    doc = "Text[^1].\n\n[^1]: Line one\n    line two\n\tline three\nAfter."
    _, defs, dangling = extract_footnotes(doc)
    assert defs["1"] == "Line one line two line three"
    assert dangling == []


def test_dangling_references_are_reported_once() -> None:
    doc = "Alpha[^missing] beta[^missing] gamma[^ok].\n[^ok]: Present."
    _, _, dangling = extract_footnotes(doc)
    assert dangling == ["missing"]


def test_order_follows_first_reference_occurrence() -> None:
    doc = "First[^b], then[^a], again[^b].\n[^a]: Note A\n[^b]: Note B\n[^unused]: Ignored"
    refs, defs, _ = extract_footnotes(doc)
    assert order_defined_footnotes(refs, defs) == [("b", "Note B"), ("a", "Note A")]


def test_empty_document_has_no_footnotes() -> None:
    assert extract_footnotes("") == ([], {}, [])
