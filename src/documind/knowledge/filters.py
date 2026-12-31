"""Declarative metadata filter AST and predicate compiler."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from documind.knowledge.base import FilterPredicate


class FilterSyntaxError(ValueError):
    """Raised when a metadata filter expression is malformed."""


@dataclass(slots=True, frozen=True)
class ComparisonNode:
    """Leaf AST node comparing a metadata field against a literal value."""

    field: str
    op: str
    value: Any


@dataclass(slots=True, frozen=True)
class LogicalNode:
    """Boolean combinator AST node (`and` / `or`)."""

    op: str
    children: tuple[FilterNode, ...]


@dataclass(slots=True, frozen=True)
class NotNode:
    """Negation AST node."""

    child: FilterNode


FilterNode = ComparisonNode | LogicalNode | NotNode

_COMPARISON_OPS = frozenset(
    {
        "$eq", "$ne", "$gt", "$gte", "$lt", "$lte",
        "$in", "$nin", "$contains", "$startswith", "$exists",
    }
)


def _lookup_path(metadata: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    current: Any = metadata
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return False, None
    return True, current


def _eval_comparison(node: ComparisonNode, metadata: dict[str, Any]) -> bool:
    exists, actual = _lookup_path(metadata, node.field)
    op = node.op
    expected = node.value

    if op == "$exists":
        return exists is bool(expected)
    if not exists:
        return op == "$ne"
    if op == "$eq":
        return actual == expected
    if op == "$ne":
        return actual != expected
    if op == "$in":
        return actual in expected
    if op == "$nin":
        return actual not in expected
    if op == "$contains":
        if isinstance(actual, str) and isinstance(expected, str):
            return expected.lower() in actual.lower()
        if isinstance(actual, (list, tuple, set)):
            return expected in actual
        return False
    if op == "$startswith":
        return isinstance(actual, str) and isinstance(expected, str) and actual.startswith(expected)

    try:
        if op == "$gt":
            return bool(actual > expected)
        if op == "$gte":
            return bool(actual >= expected)
        if op == "$lt":
            return bool(actual < expected)
        if op == "$lte":
            return bool(actual <= expected)
    except TypeError:
        return False
    raise FilterSyntaxError(f"Unsupported operator: {op}")


class FilterCompiler:
    """Parse declarative filter dictionaries into ASTs and compiled predicates."""

    def parse(self, expression: Mapping[str, Any]) -> FilterNode:
        """Convert a declarative dict expression into a validated AST node."""
        if not isinstance(expression, Mapping) or not expression:
            raise FilterSyntaxError("Filter expression must be a non-empty mapping")

        nodes: list[FilterNode] = []
        for key, value in expression.items():
            if key in {"$and", "$or"}:
                if not isinstance(value, (list, tuple)) or not value:
                    raise FilterSyntaxError(f"{key} requires a non-empty list of sub-expressions")
                children = tuple(self.parse(item) for item in value)
                nodes.append(LogicalNode(op=key[1:], children=children))
            elif key == "$not":
                if not isinstance(value, Mapping):
                    raise FilterSyntaxError("$not requires a mapping sub-expression")
                nodes.append(NotNode(child=self.parse(value)))
            elif key.startswith("$"):
                raise FilterSyntaxError(f"Unknown top-level operator: {key}")
            else:
                nodes.append(self._parse_field(key, value))

        if len(nodes) == 1:
            return nodes[0]
        return LogicalNode(op="and", children=tuple(nodes))

    def _parse_field(self, field: str, spec: Any) -> FilterNode:
        if isinstance(spec, Mapping) and any(k.startswith("$") for k in spec):
            comparisons: list[FilterNode] = []
            for op, val in spec.items():
                if op not in _COMPARISON_OPS:
                    raise FilterSyntaxError(f"Unknown operator '{op}' for field '{field}'")
                if op in {"$in", "$nin"} and not isinstance(val, (list, tuple, set, frozenset)):
                    raise FilterSyntaxError(f"Operator '{op}' requires a collection")
                comparisons.append(ComparisonNode(field=field, op=op, value=val))
            return comparisons[0] if len(comparisons) == 1 else LogicalNode(op="and", children=tuple(comparisons))
        return ComparisonNode(field=field, op="$eq", value=spec)

    def compile_node(self, node: FilterNode) -> FilterPredicate:
        """Compile an AST node into a callable `FilterPredicate`."""
        if isinstance(node, ComparisonNode):
            return lambda meta, n=node: _eval_comparison(n, meta)
        if isinstance(node, NotNode):
            inner = self.compile_node(node.child)
            return lambda meta, fn=inner: not fn(meta)
        compiled = [self.compile_node(child) for child in node.children]
        if node.op == "and":
            return lambda meta, fns=compiled: all(fn(meta) for fn in fns)
        return lambda meta, fns=compiled: any(fn(meta) for fn in fns)

    def compile(self, expression: Mapping[str, Any] | None) -> FilterPredicate | None:
        """Parse and compile a filter dictionary, returning `None` if empty."""
        if not expression:
            return None
        return self.compile_node(self.parse(expression))


class FilterBuilder:
    """Fluent helper for constructing validated metadata filter expressions."""

    def __init__(self) -> None:
        self._clauses: list[dict[str, Any]] = []

    def eq(self, field: str, value: Any) -> FilterBuilder:
        self._clauses.append({field: {"$eq": value}})
        return self

    def ne(self, field: str, value: Any) -> FilterBuilder:
        self._clauses.append({field: {"$ne": value}})
        return self

    def in_(self, field: str, values: list[Any]) -> FilterBuilder:
        self._clauses.append({field: {"$in": values}})
        return self

    def between(self, field: str, low: Any, high: Any) -> FilterBuilder:
        self._clauses.append({field: {"$gte": low, "$lte": high}})
        return self

    def contains(self, field: str, value: Any) -> FilterBuilder:
        self._clauses.append({field: {"$contains": value}})
        return self

    def exists(self, field: str, flag: bool = True) -> FilterBuilder:
        self._clauses.append({field: {"$exists": flag}})
        return self

    def to_dict(self) -> dict[str, Any]:
        """Return the assembled declarative filter mapping."""
        if not self._clauses:
            return {}
        if len(self._clauses) == 1:
            return dict(self._clauses[0])
        return {"$and": list(self._clauses)}

    def build(self) -> FilterPredicate | None:
        """Compile the accumulated clauses into a `FilterPredicate`."""
        return FilterCompiler().compile(self.to_dict())
