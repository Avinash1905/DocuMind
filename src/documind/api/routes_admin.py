"""Workspace administration and tamper-evident audit log routes."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any, Dict, List, Optional, Tuple

from documind.api.schemas import MemberInviteRequest, WorkspaceUpdateRequest, utc_now_iso

try:
    from fastapi import APIRouter, HTTPException, Query, Request

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    APIRouter = None  # type: ignore[assignment,misc]
    HTTPException = RuntimeError  # type: ignore[assignment,misc]
    Query = None  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment,misc]
    _HAS_FASTAPI = False

ALLOWED_ROLES = {"owner", "admin", "editor", "viewer"}


def _record_audit(state: Any, workspace_id: str, actor: str, action: str, resource: str, details: Dict[str, Any]) -> Dict[str, Any]:
    prev_hash = state.audit_events[-1]["event_hash"] if state.audit_events else "0" * 64
    ts = utc_now_iso()
    digest = hashlib.sha256(f"{prev_hash}|{workspace_id}|{action}|{resource}|{ts}".encode("utf-8")).hexdigest()
    event = {
        "event_id": f"evt_{uuid.uuid4().hex[:12]}",
        "workspace_id": workspace_id,
        "actor": actor,
        "action": action,
        "resource": resource,
        "timestamp": ts,
        "prev_hash": prev_hash,
        "event_hash": digest,
        "details": details,
    }
    state.audit_events.append(event)
    return event


def verify_audit_chain(events: List[Dict[str, Any]]) -> Tuple[bool, Optional[int]]:
    """Verify hash-chain integrity across ordered audit events."""
    expected_prev = "0" * 64
    for index, event in enumerate(events):
        if event.get("prev_hash") != expected_prev:
            return False, index
        recomputed = hashlib.sha256(
            f"{event['prev_hash']}|{event['workspace_id']}|{event['action']}|{event['resource']}|{event['timestamp']}".encode(
                "utf-8"
            )
        ).hexdigest()
        if event.get("event_hash") != recomputed:
            return False, index
        expected_prev = recomputed
    return True, None


def update_workspace(state: Any, workspace_id: str, payload: WorkspaceUpdateRequest) -> Optional[Dict[str, Any]]:
    """Apply partial updates to workspace settings."""
    ws = state.workspaces.get(workspace_id)
    if ws is None:
        return None
    if payload.name is not None:
        ws["name"] = payload.name
    if payload.retention_days is not None:
        ws["retention_days"] = payload.retention_days
    if payload.max_upload_mb is not None:
        ws["max_upload_mb"] = payload.max_upload_mb
    _record_audit(state, workspace_id, "admin", "workspace.updated", workspace_id, ws.copy())
    return ws


def add_workspace_member(state: Any, workspace_id: str, payload: MemberInviteRequest) -> Optional[Dict[str, str]]:
    """Add or update a workspace member with role validation."""
    if payload.role not in ALLOWED_ROLES:
        raise ValueError(f"Unsupported role '{payload.role}'. Expected one of: {sorted(ALLOWED_ROLES)}")
    ws = state.workspaces.get(workspace_id)
    if ws is None:
        return None
    members: List[Dict[str, str]] = ws.setdefault("members", [])
    members[:] = [m for m in members if m.get("user_id") != payload.user_id]
    member = {
        "user_id": payload.user_id,
        "email": payload.email,
        "role": payload.role,
    }
    members.append(member)
    _record_audit(state, workspace_id, "admin", "member.upserted", payload.user_id, member)
    return member


def query_audit_events(
    state: Any,
    workspace_id: Optional[str] = None,
    action: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Return audit events matching optional filters."""
    items = [
        e
        for e in state.audit_events
        if (workspace_id is None or e.get("workspace_id") == workspace_id)
        and (action is None or e.get("action") == action)
    ]
    return items[-max(1, limit) :]


if _HAS_FASTAPI:
    router = APIRouter(prefix="/admin", tags=["admin"])

    @router.get("/workspaces")
    async def list_workspaces(request: Request) -> Dict[str, Any]:
        state = request.app.state.documind
        items = list(state.workspaces.values())
        return {"items": items, "total": len(items)}

    @router.get("/workspaces/{workspace_id}")
    async def get_workspace(workspace_id: str, request: Request) -> Dict[str, Any]:
        state = request.app.state.documind
        ws = state.workspaces.get(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found")
        return ws

    @router.patch("/workspaces/{workspace_id}")
    async def patch_workspace(workspace_id: str, payload: WorkspaceUpdateRequest, request: Request) -> Dict[str, Any]:
        state = request.app.state.documind
        ws = update_workspace(state, workspace_id, payload)
        if ws is None:
            raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found")
        return ws

    @router.post("/workspaces/{workspace_id}/members", status_code=201)
    async def invite_member(workspace_id: str, payload: MemberInviteRequest, request: Request) -> Dict[str, str]:
        state = request.app.state.documind
        member = add_workspace_member(state, workspace_id, payload)
        if member is None:
            raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found")
        return member

    @router.get("/audit")
    async def get_audit_log(
        request: Request,
        workspace_id: Optional[str] = Query(default=None),
        action: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> Dict[str, Any]:
        state = request.app.state.documind
        items = query_audit_events(state, workspace_id=workspace_id, action=action, limit=limit)
        valid, broken_index = verify_audit_chain(state.audit_events)
        return {
            "items": items,
            "total": len(items),
            "chain_valid": valid,
            "broken_index": broken_index,
        }

else:
    router = None
