"""Tests for RBAC validation, security headers, and audit hash chains."""

from __future__ import annotations

import pytest

from documind.api.app import AppConfig, AppState
from documind.api.middleware import default_security_headers
from documind.api.routes_admin import add_workspace_member, verify_audit_chain
from documind.api.routes_documents import ingest_document
from documind.api.schemas import DocumentUploadRequest, MemberInviteRequest


def test_audit_chain_detects_tampering() -> None:
    state = AppState(AppConfig())
    ingest_document(state, DocumentUploadRequest(filename="a.txt", text_content="first"))
    ingest_document(state, DocumentUploadRequest(filename="b.txt", text_content="second"))

    valid, broken = verify_audit_chain(state.audit_events)
    assert valid is True
    assert broken is None

    state.audit_events[1]["action"] = "tampered.action"
    valid_after, broken_after = verify_audit_chain(state.audit_events)
    assert valid_after is False
    assert broken_after == 1


def test_workspace_member_role_validation() -> None:
    state = AppState(AppConfig())
    member = add_workspace_member(
        state,
        "ws_default",
        MemberInviteRequest(user_id="u_1", email="alice@example.com", role="editor"),
    )
    assert member is not None
    assert member["role"] == "editor"

    with pytest.raises(ValueError, match="Unsupported role"):
        add_workspace_member(
            state,
            "ws_default",
            MemberInviteRequest(user_id="u_2", email="bob@example.com", role="superroot"),
        )


def test_default_security_headers_are_hardened() -> None:
    headers = default_security_headers().as_dict()
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert "max-age=" in headers["Strict-Transport-Security"]


def test_security_package_present() -> None:
    security = pytest.importorskip("documind.security")
    assert security is not None
