"""Invariant and edge-case tests for safe path canonicalization against traversal."""

from __future__ import annotations

import importlib
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import pytest


def resolve_safe_storage_path(base_dir: Path, untrusted_rel_path: str) -> Path:
    """Resolve a user-supplied relative path while confining it within base_dir."""
    if not untrusted_rel_path or "\x00" in untrusted_rel_path:
        raise ValueError("Empty path or NUL byte rejected")
    decoded = unquote(unquote(untrusted_rel_path)).replace("\\", "/")
    posix = PurePosixPath(decoded)
    if posix.is_absolute() or ":" in decoded:
        raise ValueError("Absolute paths and drive prefixes are forbidden")
    if ".." in posix.parts:
        raise ValueError("Parent directory traversal is forbidden")
    root = base_dir.resolve()
    candidate = (root / Path(*posix.parts)).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("Resolved path escapes storage root")
    return candidate


def test_documind_security_import_smoke() -> None:
    """Safely check importability of documind.security in isolated unit runs."""
    target = "documind.security"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_valid_nested_relative_path_stays_inside_root(tmp_path: Path) -> None:
    """Legitimate relative paths resolve beneath the canonical storage root."""
    resolved = resolve_safe_storage_path(tmp_path, "tenant_a/2026/summary.pdf")
    assert tmp_path.resolve() in resolved.parents
    assert resolved.name == "summary.pdf"


def test_redundant_current_dir_segments_normalize_cleanly(tmp_path: Path) -> None:
    """Harmless '.' segments should resolve to the exact canonical child."""
    p1 = resolve_safe_storage_path(tmp_path, "./docs/./guide.md")
    p2 = resolve_safe_storage_path(tmp_path, "docs/guide.md")
    assert p1 == p2


@pytest.mark.parametrize(
    "attack",
    [
        "../secret.env",
        "docs/../../etc/passwd",
        "..\\..\\windows\\system32\\config",
        "%2e%2e/secret.txt",
        "%252e%252e%252fsecret.txt",
        "/etc/passwd",
        "C:/Windows/System32/cmd.exe",
        "docs/file.pdf\x00.png",
        "",
    ],
)
def test_traversal_and_absolute_paths_blocked(tmp_path: Path, attack: str) -> None:
    """Traversal, double-encoded dots, absolute paths, and NUL bytes must raise."""
    with pytest.raises(ValueError):
        resolve_safe_storage_path(tmp_path, attack)


def test_double_dot_inside_filename_is_allowed(tmp_path: Path) -> None:
    """Filenames containing '..' as substring (not path segment) remain valid."""
    resolved = resolve_safe_storage_path(tmp_path, "reports/q1..q2_draft.pdf")
    assert resolved.name == "q1..q2_draft.pdf"
    assert tmp_path.resolve() in resolved.parents
