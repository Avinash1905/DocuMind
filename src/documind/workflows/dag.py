"""DAG workflow engine with cycle detection and explicit state machine."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping


class CycleError(ValueError):
    """Raised when a workflow graph contains a dependency cycle."""


class InvalidTransitionError(RuntimeError):
    """Raised when a node attempts an illegal state-machine transition."""


class NodeState(str, Enum):
    """Lifecycle states of an individual DAG node."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class RunState(str, Enum):
    """Aggregate lifecycle states for a workflow execution."""

    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"


_ALLOWED_TRANSITIONS: dict[NodeState, frozenset[NodeState]] = {
    NodeState.PENDING: frozenset({NodeState.RUNNING, NodeState.SKIPPED}),
    NodeState.RUNNING: frozenset({NodeState.SUCCEEDED, NodeState.FAILED}),
    NodeState.SUCCEEDED: frozenset(),
    NodeState.FAILED: frozenset(),
    NodeState.SKIPPED: frozenset(),
}

TaskHandler = Callable[[Mapping[str, Any]], Any]


@dataclass(frozen=True)
class NodeSpec:
    """Definition of one executable task node within a DAG."""

    node_id: str
    handler: TaskHandler
    depends_on: frozenset[str] = field(default_factory=frozenset)
    retries: int = 0
    continue_on_error: bool = False


@dataclass
class NodeExecution:
    """Runtime execution trace captured for a single node."""

    node_id: str
    state: NodeState = NodeState.PENDING
    attempts: int = 0
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0

    def transition(self, target: NodeState) -> None:
        """Advance node state enforcing the DAG transition table."""
        if target not in _ALLOWED_TRANSITIONS[self.state]:
            raise InvalidTransitionError(
                f"Node '{self.node_id}' cannot transition {self.state.value} -> {target.value}"
            )
        self.state = target


@dataclass(frozen=True)
class RunResult:
    """Summary returned when a DAG execution completes."""

    state: RunState
    order: tuple[str, ...]
    executions: dict[str, NodeExecution]
    total_duration_ms: float

    def outputs(self) -> dict[str, Any]:
        """Return outputs of all nodes that completed successfully."""
        return {
            nid: exe.output
            for nid, exe in self.executions.items()
            if exe.state == NodeState.SUCCEEDED
        }


class DAGEngine:
    """Validate, topologically order, and execute task DAGs deterministically."""

    def __init__(self) -> None:
        self._nodes: dict[str, NodeSpec] = {}

    def add_node(
        self,
        node_id: str,
        handler: TaskHandler,
        *,
        depends_on: tuple[str, ...] | list[str] | set[str] | frozenset[str] = (),
        retries: int = 0,
        continue_on_error: bool = False,
    ) -> NodeSpec:
        """Register a node and its upstream dependencies."""
        if not node_id:
            raise ValueError("node_id must be non-empty")
        if node_id in self._nodes:
            raise ValueError(f"Duplicate node_id '{node_id}'")
        if retries < 0:
            raise ValueError("retries must be non-negative")
        spec = NodeSpec(
            node_id=node_id,
            handler=handler,
            depends_on=frozenset(depends_on),
            retries=retries,
            continue_on_error=continue_on_error,
        )
        self._nodes[node_id] = spec
        return spec

    def validate(self) -> list[str]:
        """Verify dependencies exist, reject cycles, and return topological order."""
        for spec in self._nodes.values():
            missing = sorted(spec.depends_on - self._nodes.keys())
            if missing:
                raise KeyError(f"Node '{spec.node_id}' references unknown deps: {', '.join(missing)}")

        in_degree: dict[str, int] = {nid: len(spec.depends_on) for nid, spec in self._nodes.items()}
        children: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for spec in self._nodes.values():
            for dep in spec.depends_on:
                children[dep].append(spec.node_id)

        ready = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
        order: list[str] = []
        while ready:
            current = ready.popleft()
            order.append(current)
            for child in sorted(children[current]):
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    ready.append(child)

        if len(order) != len(self._nodes):
            remaining = sorted(set(self._nodes) - set(order))
            raise CycleError(f"Cycle detected involving nodes: {', '.join(remaining)}")
        return order

    def run(self, initial_context: Mapping[str, Any] | None = None) -> RunResult:
        """Execute all registered nodes in topological order with retry support."""
        order = self.validate()
        run_start = time.perf_counter()
        executions: dict[str, NodeExecution] = {
            nid: NodeExecution(node_id=nid) for nid in order
        }
        context: dict[str, Any] = dict(initial_context or {})

        for nid in order:
            spec = self._nodes[nid]
            exe = executions[nid]
            blocked_deps = [
                dep
                for dep in spec.depends_on
                if executions[dep].state in (NodeState.FAILED, NodeState.SKIPPED)
                and not self._nodes[dep].continue_on_error
            ]
            if blocked_deps:
                exe.transition(NodeState.SKIPPED)
                exe.error = f"Skipped due to upstream failure: {', '.join(sorted(blocked_deps))}"
                continue

            exe.transition(NodeState.RUNNING)
            node_start = time.perf_counter()
            last_error: str | None = None
            succeeded = False

            for attempt in range(spec.retries + 1):
                exe.attempts = attempt + 1
                try:
                    dep_inputs = dict(context)
                    for dep in spec.depends_on:
                        if executions[dep].state == NodeState.SUCCEEDED:
                            dep_inputs[dep] = executions[dep].output
                    exe.output = spec.handler(dep_inputs)
                    succeeded = True
                    break
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"

            exe.duration_ms = round((time.perf_counter() - node_start) * 1000.0, 3)
            if succeeded:
                exe.transition(NodeState.SUCCEEDED)
                context[nid] = exe.output
            else:
                exe.error = last_error
                exe.transition(NodeState.FAILED)

        total_ms = round((time.perf_counter() - run_start) * 1000.0, 3)
        states = {exe.state for exe in executions.values()}
        if not states or states == {NodeState.SUCCEEDED}:
            run_state = RunState.SUCCEEDED
        elif NodeState.SUCCEEDED in states:
            run_state = RunState.PARTIAL
        else:
            run_state = RunState.FAILED

        return RunResult(
            state=run_state,
            order=tuple(order),
            executions=executions,
            total_duration_ms=total_ms,
        )
