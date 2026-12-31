"""Structured exception hierarchy for DocuMind."""

from __future__ import annotations

from typing import Any


class DocuMindError(Exception):
    """Base exception for all structured DocuMind errors.

    Attributes:
        message: Human-readable description of the failure.
        code: Stable machine-readable error code.
        details: Optional structured diagnostic payload.
        retryable: Whether callers may reasonably retry the operation.
    """

    default_code: str = "DOCUMIND_ERROR"
    default_retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        retryable: bool | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.details: dict[str, Any] = dict(details) if details else {}
        self.retryable = self.default_retryable if retryable is None else retryable
        if cause is not None:
            self.__cause__ = cause

    def to_dict(self) -> dict[str, Any]:
        """Serialize the error into a structured dictionary suitable for APIs/logs."""
        payload: dict[str, Any] = {
            "error": self.__class__.__name__,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }
        if self.details:
            payload["details"] = self.details
        if self.__cause__ is not None:
            payload["cause"] = f"{type(self.__cause__).__name__}: {self.__cause__}"
        return payload

    def with_detail(self, key: str, value: Any) -> DocuMindError:
        """Attach an additional diagnostic field and return self for chaining."""
        self.details[key] = value
        return self

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(message={self.message!r}, "
            f"code={self.code!r}, retryable={self.retryable!r})"
        )


class ConfigError(DocuMindError):
    """Raised when configuration loading or validation fails."""

    default_code = "CONFIG_ERROR"


class ValidationError(DocuMindError):
    """Raised when input data fails schema or domain validation."""

    default_code = "VALIDATION_ERROR"


class ResourceNotFoundError(DocuMindError):
    """Raised when a requested workspace, document, or artifact does not exist."""

    default_code = "RESOURCE_NOT_FOUND"


class AuthenticationError(DocuMindError):
    """Raised when credentials or signatures fail verification."""

    default_code = "AUTHENTICATION_ERROR"


class IngestionError(DocuMindError):
    """Base error for document ingestion failures."""

    default_code = "INGESTION_ERROR"


class ConnectorError(IngestionError):
    """Raised when an external or local connector fails to list or fetch content."""

    default_code = "CONNECTOR_ERROR"
    default_retryable = True


class ArchiveSecurityError(IngestionError):
    """Raised when an archive violates zip-slip, size, or bomb protections."""

    default_code = "ARCHIVE_SECURITY_ERROR"


class DuplicateDocumentError(IngestionError):
    """Raised when an ingested artifact matches an existing content digest."""

    default_code = "DUPLICATE_DOCUMENT"


class QuarantineError(IngestionError):
    """Raised when a file fails magic-byte or safety checks and is quarantined."""

    default_code = "DOCUMENT_QUARANTINED"


class WebhookError(IngestionError):
    """Raised when a webhook payload cannot be verified or dispatched."""

    default_code = "WEBHOOK_ERROR"


class ParsingError(DocuMindError):
    """Base error for document parsing failures."""

    default_code = "PARSING_ERROR"


class UnsupportedFormatError(ParsingError):
    """Raised when no parser supports the requested MIME type or extension."""

    default_code = "UNSUPPORTED_FORMAT"


class CorruptDocumentError(ParsingError):
    """Raised when a document is malformed, truncated, or structurally invalid."""

    default_code = "CORRUPT_DOCUMENT"


class DependencyMissingError(DocuMindError):
    """Raised when an optional third-party dependency is required but missing."""

    default_code = "DEPENDENCY_MISSING"


class CacheError(DocuMindError):
    """Raised when a cache read/write operation fails."""

    default_code = "CACHE_ERROR"


class PluginError(DocuMindError):
    """Raised when plugin registration or dependency injection fails."""

    default_code = "PLUGIN_ERROR"


class ResilienceError(DocuMindError):
    """Base error for retry, rate limit, bulkhead, and circuit-breaker failures."""

    default_code = "RESILIENCE_ERROR"


class CircuitOpenError(ResilienceError):
    """Raised when a circuit breaker rejects calls while open."""

    default_code = "CIRCUIT_OPEN"
    default_retryable = True


class RetryExhaustedError(ResilienceError):
    """Raised when all retry attempts have failed."""

    default_code = "RETRY_EXHAUSTED"
    default_retryable = True


class RateLimitExceededError(ResilienceError):
    """Raised when an operation exceeds its configured rate budget."""

    default_code = "RATE_LIMIT_EXCEEDED"
    default_retryable = True


def format_exception_chain(exc: BaseException) -> list[str]:
    """Return human-readable entries walking an exception's __cause__ chain."""
    chain: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(f"{type(current).__name__}: {current}")
        current = current.__cause__
    return chain


def is_retryable_error(exc: BaseException) -> bool:
    """Return True if an exception indicates a transient, retryable failure."""
    if isinstance(exc, DocuMindError):
        return exc.retryable
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))
