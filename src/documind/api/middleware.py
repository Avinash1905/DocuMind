"""HTTP middleware utilities for request tracing, security headers, and rate limiting."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Tuple

try:
    from fastapi import Request, Response
    from starlette.middleware.base import BaseHTTPMiddleware

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover - exercised when FastAPI is absent
    Request = Any  # type: ignore[assignment,misc]
    Response = Any  # type: ignore[assignment,misc]
    BaseHTTPMiddleware = object  # type: ignore[assignment,misc]
    _HAS_FASTAPI = False


@dataclass(frozen=True)
class RequestContext:
    """Metadata attached to every incoming API request."""

    request_id: str
    method: str
    path: str
    client_ip: str = "127.0.0.1"
    workspace_id: Optional[str] = None
    started_at: float = field(default_factory=time.monotonic)

    def elapsed_ms(self) -> float:
        """Return elapsed processing time in milliseconds."""
        return max(0.0, (time.monotonic() - self.started_at) * 1000.0)


@dataclass(frozen=True)
class SecurityHeaders:
    """Standard defensive HTTP response headers."""

    content_security_policy: str = "default-src 'self'"
    x_content_type_options: str = "nosniff"
    x_frame_options: str = "DENY"
    referrer_policy: str = "strict-origin-when-cross-origin"
    strict_transport_security: str = "max-age=63072000; includeSubDomains"

    def as_dict(self) -> Dict[str, str]:
        return {
            "Content-Security-Policy": self.content_security_policy,
            "X-Content-Type-Options": self.x_content_type_options,
            "X-Frame-Options": self.x_frame_options,
            "Referrer-Policy": self.referrer_policy,
            "Strict-Transport-Security": self.strict_transport_security,
        }


def default_security_headers() -> SecurityHeaders:
    """Return the default security header configuration."""
    return SecurityHeaders()


def build_request_id(incoming: Optional[str] = None) -> str:
    """Normalize an incoming request ID or mint a new UUID4 identifier."""
    if incoming:
        cleaned = incoming.strip()
        if cleaned and len(cleaned) <= 128 and all(32 < ord(ch) < 127 for ch in cleaned):
            return cleaned
    return f"req_{uuid.uuid4().hex}"


@dataclass(frozen=True)
class RateLimitRule:
    """Sliding-window rate-limit configuration."""

    max_requests: int = 120
    window_seconds: float = 60.0

    def __post_init__(self) -> None:
        if self.max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter."""

    def __init__(self, rule: Optional[RateLimitRule] = None) -> None:
        self.rule = rule or RateLimitRule()
        self._buckets: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: Optional[float] = None) -> Tuple[bool, int, float]:
        """Check whether ``key`` may proceed.

        Returns ``(allowed, remaining, retry_after_seconds)``.
        """
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.rule.window_seconds
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.rule.max_requests:
                retry_after = max(0.0, self.rule.window_seconds - (ts - bucket[0]))
                return False, 0, retry_after
            bucket.append(ts)
            remaining = max(0, self.rule.max_requests - len(bucket))
            return True, remaining, 0.0

    def reset(self, key: Optional[str] = None) -> None:
        """Reset rate-limit state for one key or all keys."""
        with self._lock:
            if key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(key, None)


def apply_cors_headers(
    headers: Dict[str, str],
    origin: Optional[str],
    allowed_origins: Iterable[str],
) -> Dict[str, str]:
    """Return a copy of ``headers`` with CORS directives when origin is permitted."""
    result = dict(headers)
    allowed = list(allowed_origins)
    if origin and ("*" in allowed or origin in allowed):
        result["Access-Control-Allow-Origin"] = "*" if "*" in allowed else origin
        result["Access-Control-Allow-Methods"] = "GET,POST,PUT,PATCH,DELETE,OPTIONS"
        result["Access-Control-Allow-Headers"] = "Authorization,Content-Type,X-Request-ID,X-Workspace-ID"
        result["Vary"] = "Origin"
    return result


if _HAS_FASTAPI:

    class RequestContextMiddleware(BaseHTTPMiddleware):  # type: ignore[misc]
        """Attach request ID, timing, security headers, and rate limits to responses."""

        def __init__(
            self,
            app: Any,
            *,
            rate_limiter: Optional[SlidingWindowRateLimiter] = None,
            security_headers: Optional[SecurityHeaders] = None,
            exempt_paths: Optional[List[str]] = None,
        ) -> None:
            super().__init__(app)
            self.rate_limiter = rate_limiter or SlidingWindowRateLimiter()
            self.security_headers = security_headers or default_security_headers()
            self.exempt_paths = set(exempt_paths or ["/health", "/ready"])

        async def dispatch(self, request: Request, call_next: Callable[[Request], Any]) -> Response:
            request_id = build_request_id(request.headers.get("x-request-id"))
            client_ip = request.client.host if getattr(request, "client", None) else "unknown"
            ctx = RequestContext(
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                client_ip=client_ip,
                workspace_id=request.headers.get("x-workspace-id"),
            )
            request.state.context = ctx

            if ctx.path not in self.exempt_paths:
                allowed, remaining, retry_after = self.rate_limiter.allow(f"{client_ip}:{ctx.workspace_id or 'default'}")
                if not allowed:
                    from fastapi.responses import JSONResponse

                    resp = JSONResponse(
                        status_code=429,
                        content={"detail": "Rate limit exceeded", "request_id": request_id},
                    )
                    resp.headers["Retry-After"] = f"{int(retry_after) + 1}"
                    resp.headers["X-Request-ID"] = request_id
                    return resp
            else:
                remaining = self.rate_limiter.rule.max_requests

            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Response-Time-Ms"] = f"{ctx.elapsed_ms():.2f}"
            response.headers["X-RateLimit-Remaining"] = str(remaining)
            for name, value in self.security_headers.as_dict().items():
                response.headers.setdefault(name, value)
            return response

else:

    class RequestContextMiddleware:  # pragma: no cover - fallback when FastAPI is absent
        """Placeholder middleware when FastAPI is not installed."""

        def __init__(self, app: Any, **kwargs: Any) -> None:
            self.app = app
            self.options = kwargs
