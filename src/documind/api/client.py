"""Python SDK client for DocuMind HTTP API with optional ``httpx`` support."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

try:
    import httpx

    _HAS_HTTPX = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
    _HAS_HTTPX = False


class DocuMindClientError(RuntimeError):
    """Raised when the DocuMind API returns an error status or invalid payload."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ClientConfig:
    base_url: str = "http://127.0.0.1:8000"
    api_prefix: str = "/api/v1"
    api_key: Optional[str] = None
    workspace_id: str = "ws_default"
    timeout_seconds: float = 30.0


class DocuMindClient:
    """Synchronous HTTP client for DocuMind."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        api_key: Optional[str] = None,
        workspace_id: str = "ws_default",
        timeout_seconds: float = 30.0,
        api_prefix: str = "/api/v1",
        transport: Any = None,
    ) -> None:
        self.config = ClientConfig(
            base_url=base_url.rstrip("/"),
            api_prefix=api_prefix.rstrip("/"),
            api_key=api_key,
            workspace_id=workspace_id,
            timeout_seconds=timeout_seconds,
        )
        self._transport = transport

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Workspace-ID": self.config.workspace_id,
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _url(self, path: str, *, prefixed: bool = True) -> str:
        clean = path if path.startswith("/") else f"/{path}"
        if prefixed:
            return f"{self.config.base_url}{self.config.api_prefix}{clean}"
        return f"{self.config.base_url}{clean}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Optional[Dict[str, Any]] = None,
        prefixed: bool = True,
    ) -> Dict[str, Any]:
        url = self._url(path, prefixed=prefixed)
        headers = self._headers()

        if _HAS_HTTPX:
            with httpx.Client(timeout=self.config.timeout_seconds, transport=self._transport) as client:
                response = client.request(method, url, headers=headers, json=payload)
                if response.status_code >= 400:
                    raise DocuMindClientError(
                        f"API request failed ({response.status_code}): {response.text}",
                        status_code=response.status_code,
                    )
                return response.json()

        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib_request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib_request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib_error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise DocuMindClientError(f"API request failed ({exc.code}): {body}", status_code=exc.code) from exc
        except urllib_error.URLError as exc:
            raise DocuMindClientError(f"Failed to reach DocuMind API at {url}: {exc.reason}") from exc

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health", prefixed=False)

    def upload_text(
        self,
        filename: str,
        text_content: str,
        *,
        content_type: str = "text/plain",
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/documents",
            payload={
                "filename": filename,
                "text_content": text_content,
                "content_type": content_type,
                "workspace_id": self.config.workspace_id,
                "tags": tags or [],
                "metadata": metadata or {},
            },
        )

    def list_documents(self) -> Dict[str, Any]:
        return self._request("GET", f"/documents?workspace_id={self.config.workspace_id}")

    def get_document(self, document_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/documents/{document_id}")

    def delete_document(self, document_id: str) -> Dict[str, Any]:
        return self._request("DELETE", f"/documents/{document_id}")

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/jobs/{job_id}")

    def search(self, query: str, *, mode: str = "hybrid", top_k: int = 10, alpha: float = 0.5) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/search",
            payload={
                "query": query,
                "workspace_id": self.config.workspace_id,
                "mode": mode,
                "top_k": top_k,
                "alpha": alpha,
            },
        )

    def ask(self, question: str, *, top_k: int = 6, strict_citations: bool = True) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/qa",
            payload={
                "question": question,
                "workspace_id": self.config.workspace_id,
                "top_k": top_k,
                "strict_citations": strict_citations,
                "stream": False,
            },
        )

    def get_audit_log(self, *, limit: int = 100) -> Dict[str, Any]:
        return self._request("GET", f"/admin/audit?workspace_id={self.config.workspace_id}&limit={limit}")


__all__ = ["ClientConfig", "DocuMindClient", "DocuMindClientError"]
