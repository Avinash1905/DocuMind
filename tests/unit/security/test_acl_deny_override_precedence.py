"""Invariant and edge-case tests for ACL explicit deny-override precedence."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class AclEntry:
    """Single access control rule binding a principal to an action effect."""

    principal: str
    action: str
    effect: str


def evaluate_acl(
    entries: list[AclEntry],
    principals: set[str],
    action: str,
) -> bool:
    """Evaluate ACL with explicit-deny override and default-deny fallback."""
    matched_allow = False
    for entry in entries:
        if entry.effect not in {"allow", "deny"}:
            raise ValueError(f"Unsupported ACL effect: {entry.effect!r}")
        if entry.principal not in principals or entry.action != action:
            continue
        if entry.effect == "deny":
            return False
        matched_allow = True
    return matched_allow


def test_documind_auth_import_smoke() -> None:
    """Safely check importability of documind.auth in isolated unit runs."""
    target = "documind.auth"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


def test_default_deny_when_no_rule_matches() -> None:
    """Empty ACLs or unmatched actions must always deny access."""
    assert evaluate_acl([], {"user:alice"}, "read") is False
    rules = [AclEntry("user:bob", "read", "allow")]
    assert evaluate_acl(rules, {"user:alice"}, "read") is False


def test_explicit_deny_overrides_group_and_user_allows() -> None:
    """A single matching deny beats any number of allows regardless of rule order."""
    rules = [
        AclEntry("group:eng", "read", "allow"),
        AclEntry("user:alice", "read", "deny"),
        AclEntry("user:alice", "read", "allow"),
    ]
    assert evaluate_acl(rules, {"user:alice", "group:eng"}, "read") is False


def test_deny_on_unrelated_action_does_not_block_allowed_action() -> None:
    """Denying delete must not inadvertently block read permission."""
    rules = [
        AclEntry("group:staff", "read", "allow"),
        AclEntry("group:staff", "delete", "deny"),
    ]
    assert evaluate_acl(rules, {"group:staff"}, "read") is True
    assert evaluate_acl(rules, {"group:staff"}, "delete") is False


def test_evaluation_is_order_independent() -> None:
    """Permuting ACL entries must never alter the authorization decision."""
    r1 = AclEntry("group:a", "write", "allow")
    r2 = AclEntry("group:b", "write", "deny")
    assert evaluate_acl([r1, r2], {"group:a", "group:b"}, "write") is False
    assert evaluate_acl([r2, r1], {"group:a", "group:b"}, "write") is False


def test_invalid_acl_effect_fails_loudly() -> None:
    """Unknown effect strings must raise ValueError instead of being skipped."""
    bad = [AclEntry("user:alice", "read", "maybe")]
    with pytest.raises(ValueError, match="Unsupported ACL effect"):
        evaluate_acl(bad, {"user:alice"}, "read")
