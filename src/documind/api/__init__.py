"""DocuMind HTTP API package.

Optional runtime dependencies (``fastapi``, ``pydantic``, ``httpx``,
``uvicorn``) are guarded so core library imports always succeed.
"""

from __future__ import annotations

from documind.api.app import AppConfig, create_app, has_fastapi
from documind.api.middleware import (
    RateLimitRule,
    RequestContext,
    SecurityHeaders,
    SlidingWindowRateLimiter,
    build_request_id,
    default_security_headers,
)

__all__ = [
    "AppConfig",
    "RateLimitRule",
    "RequestContext",
    "SecurityHeaders",
    "SlidingWindowRateLimiter",
    "build_request_id",
    "create_app",
    "default_security_headers",
    "has_fastapi",
]
