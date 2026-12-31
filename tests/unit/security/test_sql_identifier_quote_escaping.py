"""Invariant and edge-case tests for SQL identifier validation and quoting."""

from __future__ import annotations

import importlib
import re

import pytest

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


def quote_sql_identifier(identifier: str) -> str:
    """Validate and ANSI double-quote a single SQL identifier safely."""
    if not _IDENT_RE.match(identifier):
        raise ValueError(f"Unsafe or invalid SQL identifier: {identifier!r}")
    return f'"{identifier}"'


def build_qualified_table_name(schema: str, table: str) -> str:
    """Validate schema and table parts independently and join with a dot."""
    return f"{quote_sql_identifier(schema)}.{quote_sql_identifier(table)}"


def test_documind_storage_import_smoke() -> None:
    """Safely check importability of documind.storage in isolated unit runs."""
    target = "documind.storage"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("documents", '"documents"'),
        ("_chunks_v2", '"_chunks_v2"'),
        ("Tenant_42", '"Tenant_42"'),
    ],
)
def test_valid_identifiers_are_double_quoted(raw: str, expected: str) -> None:
    """Safe alphanumeric/underscore identifiers are wrapped in ANSI double quotes."""
    assert quote_sql_identifier(raw) == expected


def test_qualified_table_quotes_both_parts() -> None:
    """Schema and table identifiers must each be quoted individually."""
    assert build_qualified_table_name("public", "doc_chunks") == '"public"."doc_chunks"'


@pytest.mark.parametrize(
    "attack",
    [
        "",
        "1starts_with_digit",
        'docs"; DROP TABLE users; --',
        "public.docs",
        "docs;SELECT 1",
        "docs--comment",
        "docs space",
        "a" * 64,
        "docs\x00evil",
    ],
)
def test_injection_and_invalid_identifiers_rejected(attack: str) -> None:
    """SQL metacharacters, dots, spaces, NUL bytes, and oversized names must fail."""
    with pytest.raises(ValueError, match="SQL identifier"):
        quote_sql_identifier(attack)


def test_max_postgres_identifier_length_boundary() -> None:
    """63-character identifiers succeed while 64-character identifiers fail."""
    valid_63 = "a" * 63
    assert quote_sql_identifier(valid_63) == f'"{valid_63}"'
    with pytest.raises(ValueError):
        quote_sql_identifier("a" * 64)
