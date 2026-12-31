"""Generic plugin registry and lightweight dependency injection container."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar

from documind.core.exceptions import PluginError

T = TypeVar("T")


class ServiceLifetime(str, Enum):
    """Lifecycle policy for services registered in a Container."""

    SINGLETON = "singleton"
    TRANSIENT = "transient"


@dataclass(frozen=True)
class RegistryEntry(Generic[T]):
    """Metadata wrapper for a registered plugin implementation."""

    name: str
    item: T
    version: str = "1.0.0"
    description: str = ""
    aliases: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class PluginRegistry(Generic[T]):
    """Thread-safe named registry supporting aliases, overrides, and discovery."""

    def __init__(self, namespace: str) -> None:
        self.namespace = namespace
        self._lock = threading.RLock()
        self._entries: dict[str, RegistryEntry[T]] = {}
        self._aliases: dict[str, str] = {}

    def register(
        self,
        name: str,
        item: T,
        *,
        version: str = "1.0.0",
        description: str = "",
        aliases: tuple[str, ...] = (),
        metadata: dict[str, Any] | None = None,
        override: bool = False,
    ) -> RegistryEntry[T]:
        """Register a named item and optional lookup aliases."""
        normalized = name.strip().lower()
        if not normalized:
            raise PluginError(f"Plugin name in '{self.namespace}' cannot be empty")
        entry = RegistryEntry(
            name=normalized,
            item=item,
            version=version,
            description=description,
            aliases=tuple(a.strip().lower() for a in aliases if a.strip()),
            metadata=dict(metadata) if metadata else {},
        )
        with self._lock:
            if normalized in self._entries and not override:
                raise PluginError(
                    f"Plugin '{normalized}' is already registered in '{self.namespace}'",
                    details={"namespace": self.namespace, "name": normalized},
                )
            for alias in entry.aliases:
                existing = self._aliases.get(alias)
                if existing is not None and existing != normalized and not override:
                    raise PluginError(
                        f"Alias '{alias}' in '{self.namespace}' already points to '{existing}'"
                    )
            self._entries[normalized] = entry
            for alias in entry.aliases:
                self._aliases[alias] = normalized
        return entry

    def plugin(
        self,
        name: str,
        *,
        version: str = "1.0.0",
        description: str = "",
        aliases: tuple[str, ...] = (),
        override: bool = False,
    ) -> Callable[[T], T]:
        """Decorator registering a class or callable under the given name."""

        def decorator(item: T) -> T:
            self.register(
                name,
                item,
                version=version,
                description=description,
                aliases=aliases,
                override=override,
            )
            return item

        return decorator

    def _resolve_name(self, name: str) -> str:
        key = name.strip().lower()
        if key in self._entries:
            return key
        return self._aliases.get(key, key)

    def get(self, name: str) -> T:
        """Retrieve a registered item by canonical name or alias."""
        with self._lock:
            resolved = self._resolve_name(name)
            entry = self._entries.get(resolved)
            if entry is None:
                raise PluginError(
                    f"Unknown plugin '{name}' in '{self.namespace}'",
                    details={"namespace": self.namespace, "available": sorted(self._entries)},
                )
            return entry.item

    def get_optional(self, name: str, default: T | None = None) -> T | None:
        """Return a registered item if present, otherwise default."""
        with self._lock:
            entry = self._entries.get(self._resolve_name(name))
            return entry.item if entry is not None else default

    def get_entry(self, name: str) -> RegistryEntry[T]:
        """Return full RegistryEntry metadata for a plugin."""
        with self._lock:
            entry = self._entries.get(self._resolve_name(name))
            if entry is None:
                raise PluginError(f"Unknown plugin '{name}' in '{self.namespace}'")
            return entry

    def unregister(self, name: str) -> bool:
        """Remove a plugin and its aliases. Return True if removed."""
        with self._lock:
            resolved = self._resolve_name(name)
            entry = self._entries.pop(resolved, None)
            if entry is None:
                return False
            for alias in entry.aliases:
                if self._aliases.get(alias) == resolved:
                    self._aliases.pop(alias, None)
            return True

    def list_names(self) -> list[str]:
        """Return sorted canonical plugin names."""
        with self._lock:
            return sorted(self._entries.keys())

    def entries(self) -> list[RegistryEntry[T]]:
        """Return all registered entries ordered by name."""
        with self._lock:
            return [self._entries[k] for k in sorted(self._entries.keys())]

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        with self._lock:
            return self._resolve_name(name) in self._entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        return iter(self.list_names())


@dataclass
class _ServiceBinding:
    factory: Callable[[Container], Any]
    lifetime: ServiceLifetime
    instance: Any = None
    initialized: bool = False


class Container:
    """Thread-safe dependency injection container supporting factory bindings."""

    def __init__(self, parent: Container | None = None) -> None:
        self._parent = parent
        self._lock = threading.RLock()
        self._bindings: dict[Any, _ServiceBinding] = {}

    def register_singleton(
        self,
        key: Any,
        factory: Callable[[Container], T],
        *,
        override: bool = False,
    ) -> None:
        """Register a lazily constructed singleton service."""
        self._bind(key, factory, ServiceLifetime.SINGLETON, override=override)

    def register_transient(
        self,
        key: Any,
        factory: Callable[[Container], T],
        *,
        override: bool = False,
    ) -> None:
        """Register a factory producing a new instance on each resolve."""
        self._bind(key, factory, ServiceLifetime.TRANSIENT, override=override)

    def register_instance(self, key: Any, instance: T, *, override: bool = False) -> None:
        """Register a pre-built singleton instance."""
        with self._lock:
            if key in self._bindings and not override:
                raise PluginError(f"Service '{key!r}' is already registered")
            self._bindings[key] = _ServiceBinding(
                factory=lambda _: instance,
                lifetime=ServiceLifetime.SINGLETON,
                instance=instance,
                initialized=True,
            )

    def _bind(
        self,
        key: Any,
        factory: Callable[[Container], Any],
        lifetime: ServiceLifetime,
        *,
        override: bool,
    ) -> None:
        with self._lock:
            if key in self._bindings and not override:
                raise PluginError(f"Service '{key!r}' is already registered")
            self._bindings[key] = _ServiceBinding(factory=factory, lifetime=lifetime)

    def resolve(self, key: Any) -> Any:
        """Resolve a service by type or string key, delegating to parent if needed."""
        with self._lock:
            binding = self._bindings.get(key)
            if binding is None:
                if self._parent is not None:
                    return self._parent.resolve(key)
                raise PluginError(f"No binding registered for service '{key!r}'")
            if binding.lifetime == ServiceLifetime.TRANSIENT:
                return binding.factory(self)
            if not binding.initialized:
                binding.instance = binding.factory(self)
                binding.initialized = True
            return binding.instance

    def has(self, key: Any) -> bool:
        """Return True if a binding exists locally or in an ancestor container."""
        with self._lock:
            if key in self._bindings:
                return True
        return self._parent.has(key) if self._parent is not None else False

    def create_scope(self) -> Container:
        """Create a child container inheriting bindings from this container."""
        return Container(parent=self)

    def clear(self) -> None:
        """Remove all local bindings."""
        with self._lock:
            self._bindings.clear()


_default_container = Container()


def get_default_container() -> Container:
    """Return the process-wide default DI container."""
    return _default_container
