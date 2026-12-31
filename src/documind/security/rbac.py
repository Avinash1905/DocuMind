"""Combined RBAC and ABAC workspace authorization policy engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Mapping, Sequence

from documind.security.auth import AuthContext

Effect = Literal["allow", "deny"]

DEFAULT_ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"doc:read", "qa:ask"}),
    "editor": frozenset({"doc:read", "doc:write", "qa:ask", "workflow:run"}),
    "analyst": frozenset({"doc:read", "qa:ask", "audit:read", "report:export"}),
    "admin": frozenset({"*"}),
}


@dataclass(frozen=True)
class Resource:
    """Protected entity targeted by an authorization check."""

    resource_id: str
    workspace_id: str
    kind: str = "document"
    owner_id: str = ""
    classification: str = "internal"
    tags: frozenset[str] = field(default_factory=frozenset)
    attributes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyRule:
    """ABAC rule matching actions, roles, and arbitrary context predicates."""

    rule_id: str
    effect: Effect
    actions: frozenset[str]
    resource_kinds: frozenset[str] = frozenset({"*"})
    condition: Callable[[AuthContext, Resource], bool] | None = None
    description: str = ""

    def matches(self, context: AuthContext, action: str, resource: Resource) -> bool:
        """Return True when action, resource kind, and optional predicate match."""
        action_ok = "*" in self.actions or action in self.actions or _wildcard_match(action, self.actions)
        kind_ok = "*" in self.resource_kinds or resource.kind in self.resource_kinds
        if not (action_ok and kind_ok):
            return False
        return True if self.condition is None else bool(self.condition(context, resource))


@dataclass(frozen=True)
class PolicyDecision:
    """Result returned by evaluating a policy check."""

    allowed: bool
    reason: str
    matched_rules: tuple[str, ...] = ()


def _wildcard_match(action: str, granted: frozenset[str]) -> bool:
    if "*" in granted or action in granted:
        return True
    if ":" in action:
        prefix = action.split(":", 1)[0]
        return f"{prefix}:*" in granted
    return False


class PolicyEngine:
    """Evaluate workspace isolation, RBAC grants, and ABAC deny-overrides rules."""

    def __init__(
        self,
        *,
        role_permissions: Mapping[str, Sequence[str] | frozenset[str]] | None = None,
        enforce_workspace_isolation: bool = True,
    ) -> None:
        source = role_permissions if role_permissions is not None else DEFAULT_ROLE_PERMISSIONS
        self._role_perms: dict[str, frozenset[str]] = {
            role: frozenset(perms) for role, perms in source.items()
        }
        self._rules: list[PolicyRule] = []
        self.enforce_workspace_isolation = enforce_workspace_isolation

    def define_role(self, role: str, permissions: Sequence[str], *, inherits: Sequence[str] = ()) -> None:
        """Register or replace a role with optional permission inheritance."""
        combined: set[str] = set(permissions)
        for parent in inherits:
            combined.update(self._role_perms.get(parent, frozenset()))
        self._role_perms[role] = frozenset(combined)

    def add_rule(self, rule: PolicyRule) -> None:
        """Register an ABAC policy rule."""
        self._rules.append(rule)

    def permissions_for(self, context: AuthContext) -> frozenset[str]:
        """Expand all RBAC permissions granted by the caller's roles."""
        granted: set[str] = set()
        for role in context.roles:
            granted.update(self._role_perms.get(role, frozenset()))
        return frozenset(granted)

    def evaluate(self, context: AuthContext, action: str, resource: Resource) -> PolicyDecision:
        """Decide whether ``context`` may perform ``action`` on ``resource``."""
        if self.enforce_workspace_isolation and context.workspace_id != resource.workspace_id:
            if not context.has_role("superadmin"):
                return PolicyDecision(
                    allowed=False,
                    reason=(
                        f"Cross-workspace access denied "
                        f"({context.workspace_id} != {resource.workspace_id})"
                    ),
                )

        matched_allow: list[str] = []
        matched_deny: list[str] = []
        for rule in self._rules:
            if rule.matches(context, action, resource):
                if rule.effect == "deny":
                    matched_deny.append(rule.rule_id)
                else:
                    matched_allow.append(rule.rule_id)

        if matched_deny:
            return PolicyDecision(
                allowed=False,
                reason=f"Explicitly denied by rule(s): {', '.join(matched_deny)}",
                matched_rules=tuple(matched_deny),
            )

        if matched_allow:
            return PolicyDecision(
                allowed=True,
                reason=f"Allowed by ABAC rule(s): {', '.join(matched_allow)}",
                matched_rules=tuple(matched_allow),
            )

        role_perms = self.permissions_for(context)
        if _wildcard_match(action, role_perms):
            return PolicyDecision(allowed=True, reason=f"Allowed by RBAC for action '{action}'")

        if context.has_scope(action):
            return PolicyDecision(allowed=True, reason=f"Allowed by explicit scope '{action}'")

        return PolicyDecision(
            allowed=False,
            reason=f"No matching role permission or policy rule for '{action}'",
        )

    def require(self, context: AuthContext, action: str, resource: Resource) -> None:
        """Raise ``PermissionError`` when the policy decision denies access."""
        decision = self.evaluate(context, action, resource)
        if not decision.allowed:
            raise PermissionError(decision.reason)


def build_default_policy_engine() -> PolicyEngine:
    """Create a policy engine preconfigured with DocuMind classification guardrails."""
    engine = PolicyEngine()
    engine.add_rule(
        PolicyRule(
            rule_id="deny-restricted-non-cleared",
            effect="deny",
            actions=frozenset({"doc:read", "report:export"}),
            resource_kinds=frozenset({"document"}),
            condition=lambda ctx, res: (
                res.classification == "restricted"
                and ctx.attributes.get("clearance") != "high"
                and not ctx.has_role("admin")
            ),
            description="Block reading or exporting restricted documents without high clearance.",
        )
    )
    engine.add_rule(
        PolicyRule(
            rule_id="allow-owner-manage",
            effect="allow",
            actions=frozenset({"doc:read", "doc:write", "doc:delete"}),
            resource_kinds=frozenset({"document"}),
            condition=lambda ctx, res: bool(res.owner_id) and ctx.subject_id == res.owner_id,
            description="Allow document owners to manage their own documents.",
        )
    )
    return engine
