"""Structured logging, secret redaction, and correlation context propagation."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import sys
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, IO

_REDACTED = "***REDACTED***"

_correlation_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "documind_correlation_id", default=None
)
_workspace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "documind_workspace_id", default=None
)
_extra_context: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "documind_extra_context", default={}
)

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


@dataclass(frozen=True)
class CorrelationContext:
    """Snapshot of the active logging correlation context."""

    correlation_id: str | None
    workspace_id: str | None
    extra: dict[str, Any]


def get_correlation_id() -> str | None:
    """Return the active correlation ID, if set."""
    return _correlation_id.get()


def new_correlation_id() -> str:
    """Generate a new random correlation identifier."""
    return f"req_{uuid.uuid4().hex[:16]}"


def get_context() -> CorrelationContext:
    """Return a snapshot of the current correlation context."""
    return CorrelationContext(
        correlation_id=_correlation_id.get(),
        workspace_id=_workspace_id.get(),
        extra=dict(_extra_context.get()),
    )


@contextlib.contextmanager
def context_scope(
    *,
    correlation_id: str | None = None,
    workspace_id: str | None = None,
    **extra: Any,
) -> Iterator[CorrelationContext]:
    """Bind correlation metadata for the duration of a block."""
    tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]] = []
    try:
        if correlation_id is not None:
            tokens.append((_correlation_id, _correlation_id.set(correlation_id)))
        if workspace_id is not None:
            tokens.append((_workspace_id, _workspace_id.set(workspace_id)))
        if extra:
            merged = dict(_extra_context.get())
            merged.update(extra)
            tokens.append((_extra_context, _extra_context.set(merged)))
        yield get_context()
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def _redact_value(value: Any, sensitive_keys: frozenset[str]) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _REDACTED
            if str(k).lower() in sensitive_keys
            else _redact_value(v, sensitive_keys)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item, sensitive_keys) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item, sensitive_keys) for item in value)
    return value


class CorrelationFilter(logging.Filter):
    """Attach active correlation context fields to every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = _correlation_id.get()  # type: ignore[attr-defined]
        record.workspace_id = _workspace_id.get()  # type: ignore[attr-defined]
        record.context_extra = dict(_extra_context.get())  # type: ignore[attr-defined]
        return True


class RedactingFilter(logging.Filter):
    """Redact sensitive keys found in structured extra fields."""

    def __init__(
        self,
        sensitive_keys: tuple[str, ...] = (
            "password",
            "secret",
            "token",
            "api_key",
            "authorization",
            "cookie",
        ),
    ) -> None:
        super().__init__()
        self._sensitive_keys = frozenset(k.lower() for k in sensitive_keys)

    def filter(self, record: logging.LogRecord) -> bool:
        for key in list(record.__dict__.keys()):
            if key in _STANDARD_RECORD_ATTRS:
                continue
            if key.lower() in self._sensitive_keys:
                record.__dict__[key] = _REDACTED
            else:
                record.__dict__[key] = _redact_value(record.__dict__[key], self._sensitive_keys)
        return True


class StructuredFormatter(logging.Formatter):
    """Emit log records as single-line JSON documents."""

    def __init__(self, *, service_name: str = "documind") -> None:
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
        payload: dict[str, Any] = {
            "timestamp": ts,
            "level": record.levelname,
            "service": self.service_name,
            "logger": record.name,
            "message": record.getMessage(),
        }
        correlation_id = getattr(record, "correlation_id", None)
        if correlation_id:
            payload["correlation_id"] = correlation_id
        workspace_id = getattr(record, "workspace_id", None)
        if workspace_id:
            payload["workspace_id"] = workspace_id
        context_extra = getattr(record, "context_extra", None)
        if context_extra:
            payload["context"] = context_extra

        extras = {
            k: v
            for k, v in record.__dict__.items()
            if k not in _STANDARD_RECORD_ATTRS
            and k not in {"correlation_id", "workspace_id", "context_extra"}
        }
        if extras:
            payload["extra"] = extras

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)

        return json.dumps(payload, default=str, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    """Human-readable log formatter for local development."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%H:%M:%S")
        parts = [f"{ts} {record.levelname:<8} [{record.name}]"]
        correlation_id = getattr(record, "correlation_id", None)
        if correlation_id:
            parts.append(f"(cid={correlation_id})")
        parts.append(record.getMessage())
        line = " ".join(parts)
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


def configure_logging(
    *,
    level: str = "INFO",
    json_output: bool = True,
    service_name: str = "documind",
    stream: IO[str] | None = None,
    sensitive_keys: tuple[str, ...] | None = None,
) -> logging.Logger:
    """Configure the root DocuMind logger with correlation and redaction filters."""
    logger = logging.getLogger("documind")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(
        StructuredFormatter(service_name=service_name) if json_output else ConsoleFormatter()
    )
    handler.addFilter(CorrelationFilter())
    if sensitive_keys is not None:
        handler.addFilter(RedactingFilter(sensitive_keys))
    else:
        handler.addFilter(RedactingFilter())

    logger.addHandler(handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger namespaced under documind."""
    if name.startswith("documind.") or name == "documind":
        return logging.getLogger(name)
    return logging.getLogger(f"documind.{name}")
