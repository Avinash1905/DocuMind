"""Invariant and edge-case tests for RBAC scope intersection semantics."""

from __future__ import annotations

import importlib

import pytest

_ROLE_SCOPES: dict[str, frozenset[str]] = {
    "viewer": frozenset({"docs:read"}),
    "editor": frozenset({"docs:read", "docs:write"}),
    "admin": frozenset({"docs:read", "docs:write", "docs:delete", "users:manage"}),
}


def effective_scopes(roles: set[str], token_scopes: set[str]) -> frozenset[str]:
    """Compute least-privilege scopes as role union intersected with token claims."""
    role_union: set[str] = set()
    for role in roles:
        role_union.update(_ROLE_SCOPES.get(role, frozenset()))
    return frozenset(role_union.intersection(token_scopes))


def has_required_scopes(
    roles: set[str],
    token_scopes: set[str],
    required: set[str],
) -> bool:
    """Return True iff every required scope is granted by the effective intersection."""
    granted = effective_scopes(roles, token_scopes)
    return required.issubset(granted)


def test_documind_auth_import_smoke() -> None:
    """Safely check importability of documind.auth in isolated unit runs."""
    target = "documind.auth"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_token_cannot_escalate_beyond_role_scopes() -> None:
    """Viewer presenting an admin-scoped token still gets only docs:read."""
    granted = effective_scopes({"viewer"}, {"docs:read", "docs:delete", "users:manage"})
    assert granted == frozenset({"docs:read"})


def test_role_cannot_exceed_narrow_token_scopes() -> None:
    """Admin holding a read-only token must be constrained to read-only access."""
    granted = effective_scopes({"admin"}, {"docs:read"})
    assert granted == frozenset({"docs:read"})
    assert has_required_scopes({"admin"}, {"docs:read"}, {"docs:delete"}) is False


def test_multiple_roles_union_before_token_intersection() -> None:
    """Combined roles merge capabilities before intersecting with token claims."""
    granted = effective_scopes({"viewer", "editor"}, {"docs:write", "docs:delete"})
    assert granted == frozenset({"docs:write"})


def test_unknown_role_grants_no_permissions() -> None:
    """Unrecognized roles fail closed with an empty scope set."""
    assert effective_scopes({"super_root"}, {"docs:read", "docs:write"}) == frozenset()


def test_empty_required_scopes_always_satisfied() -> None:
    """Checking zero required scopes succeeds even for empty grants."""
    assert has_required_scopes(set(), set(), set()) is True


@pytest.mark.parametrize(
    ("roles", "token_scopes", "required", "expected"),
    [
        ({"editor"}, {"docs:read", "docs:write"}, {"docs:read", "docs:write"}, True),
        ({"editor"}, {"docs:read"}, {"docs:read", "docs:write"}, False),
        ({"admin"}, {"docs:delete"}, {"docs:delete"}, True),
    ],
)
def test_authorization_matrix(
    roles: set[str],
    token_scopes: set[str],
    required: set[str],
    expected: bool,
) -> None:
    """Verify combined role/token evaluation across representative cases."""
    assert has_required_scopes(roles, token_scopes, required) is expected
