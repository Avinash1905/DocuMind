"""FastAPI application factory for DocuMind."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from documind.api.middleware import (
    RateLimitRule,
    RequestContextMiddleware,
    SlidingWindowRateLimiter,
    default_security_headers,
)

try:
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    _HAS_FASTAPI = True
except ImportError:  # pragma: no cover
    FastAPI = None  # type: ignore[assignment,misc]
    CORSMiddleware = None  # type: ignore[assignment,misc]
    JSONResponse = None  # type: ignore[assignment,misc]
    _HAS_FASTAPI = False


def has_fastapi() -> bool:
    """Return True when FastAPI is available in the current environment."""
    return _HAS_FASTAPI


@dataclass
class AppConfig:
    """Runtime configuration for the DocuMind HTTP API."""

    title: str = "DocuMind API"
    version: str = "0.1.0"
    description: str = "Enterprise document intelligence, hybrid search, and grounded Q&A API."
    debug: bool = False
    cors_origins: List[str] = field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])
    rate_limit: RateLimitRule = field(default_factory=RateLimitRule)
    docs_url: Optional[str] = "/docs"
    openapi_url: Optional[str] = "/openapi.json"
    api_prefix: str = "/api/v1"

    def health_payload(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "documind",
            "version": self.version,
        }


class AppState:
    """In-memory backing state wired into FastAPI ``app.state`` by default."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.workspaces: Dict[str, Dict[str, Any]] = {
            "ws_default": {
                "workspace_id": "ws_default",
                "name": "Default Workspace",
                "retention_days": 365,
                "max_upload_mb": 50,
                "members": [],
            }
        }
        self.audit_events: List[Dict[str, Any]] = []
        self.rate_limiter = SlidingWindowRateLimiter(config.rate_limit)


def _register_optional_routers(app: Any, prefix: str) -> None:
    """Register route modules when present."""
    for module_name in (
        "documind.api.routes_documents",
        "documind.api.routes_qa",
        "documind.api.routes_admin",
    ):
        try:
            module = __import__(module_name, fromlist=["router"])
        except ImportError:
            continue
        router = getattr(module, "router", None)
        if router is not None:
            app.include_router(router, prefix=prefix)


def create_app(config: Optional[AppConfig] = None) -> Any:
    """Create and configure a FastAPI application instance.

    Raises ``RuntimeError`` with a clear installation hint when FastAPI is absent.
    """
    if not _HAS_FASTAPI:
        raise RuntimeError(
            "FastAPI is not installed. Install API dependencies with `pip install 'documind[api]'`."
        )

    cfg = config or AppConfig()
    app = FastAPI(
        title=cfg.title,
        version=cfg.version,
        description=cfg.description,
        debug=cfg.debug,
        docs_url=cfg.docs_url,
        openapi_url=cfg.openapi_url,
    )
    state = AppState(cfg)
    app.state.documind = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(
        RequestContextMiddleware,
        rate_limiter=state.rate_limiter,
        security_headers=default_security_headers(),
    )

    @app.get("/health", tags=["system"])
    async def health() -> Dict[str, Any]:
        return cfg.health_payload()

    @app.get("/ready", tags=["system"])
    async def ready() -> Dict[str, Any]:
        return {
            "status": "ready",
            "documents": len(state.documents),
            "workspaces": len(state.workspaces),
        }

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Any, exc: ValueError) -> Any:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    _register_optional_routers(app, cfg.api_prefix)
    return app
