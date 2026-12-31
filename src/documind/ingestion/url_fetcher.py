"""HTTP URL fetcher, XML sitemap parser, and URL connector (pure stdlib)."""

from __future__ import annotations

import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from documind.core.cache import sha256_bytes
from documind.core.exceptions import ConnectorError
from documind.core.models import SourceRef
from documind.core.utils import detect_mime_from_bytes, validate_url
from documind.ingestion.base import (
    BaseConnector,
    ConnectorCheckpoint,
    ConnectorConfig,
    RawArtifact,
)


@dataclass(frozen=True)
class URLFetcherConfig:
    """Configuration controlling HTTP fetch timeouts, headers, and limits."""

    user_agent: str = "DocuMindBot/0.1 (+https://github.com/documind/documind)"
    timeout_seconds: float = 15.0
    max_bytes: int = 25 * 1024 * 1024
    allow_private_urls: bool = False
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FetchResult:
    """HTTP response envelope returned by URLFetcher.fetch()."""

    url: str
    status_code: int
    content: bytes
    content_type: str
    etag: str | None = None
    last_modified: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    not_modified: bool = False


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler validating every target URL against SSRF rules."""

    def __init__(self, *, allow_private: bool) -> None:
        super().__init__()
        self._allow_private = allow_private

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_url(newurl, allow_private=self._allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class URLFetcher:
    """Safe HTTP/HTTPS fetcher built on urllib with size and scheme enforcement."""

    def __init__(self, config: URLFetcherConfig | None = None) -> None:
        self.config = config or URLFetcherConfig()
        handler = _SafeRedirectHandler(allow_private=self.config.allow_private_urls)
        self._opener = urllib.request.build_opener(handler)

    def fetch(
        self,
        url: str,
        *,
        etag: str | None = None,
        if_modified_since: str | None = None,
    ) -> FetchResult:
        """Download a URL with optional conditional GET headers."""
        safe_url = validate_url(url, allow_private=self.config.allow_private_urls)
        headers = {"User-Agent": self.config.user_agent, **self.config.extra_headers}
        if etag:
            headers["If-None-Match"] = etag
        if if_modified_since:
            headers["If-Modified-Since"] = if_modified_since

        request = urllib.request.Request(safe_url, headers=headers, method="GET")
        try:
            with self._opener.open(request, timeout=self.config.timeout_seconds) as resp:
                raw_content_type = resp.headers.get("Content-Type", "")
                content_type = raw_content_type.split(";", 1)[0].strip().lower()
                data = self._read_bounded(resp)
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return FetchResult(
                    url=resp.geturl(),
                    status_code=getattr(resp, "status", 200),
                    content=data,
                    content_type=content_type or detect_mime_from_bytes(data[:512]),
                    etag=resp.headers.get("ETag"),
                    last_modified=resp.headers.get("Last-Modified"),
                    headers=resp_headers,
                )
        except urllib.error.HTTPError as exc:
            if exc.code == 304:
                return FetchResult(
                    url=safe_url,
                    status_code=304,
                    content=b"",
                    content_type="",
                    etag=etag,
                    last_modified=if_modified_since,
                    not_modified=True,
                )
            retryable = exc.code >= 500 or exc.code == 429
            raise ConnectorError(
                f"HTTP {exc.code} fetching {safe_url}",
                details={"url": safe_url, "status_code": exc.code},
                retryable=retryable,
                cause=exc,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ConnectorError(
                f"Network error fetching {safe_url}: {exc}",
                details={"url": safe_url},
                retryable=True,
                cause=exc,
            ) from exc

    def _read_bounded(self, response: object) -> bytes:
        chunks: list[bytes] = []
        total = 0
        read = response.read  # type: ignore[attr-defined]
        while True:
            chunk = read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > self.config.max_bytes:
                raise ConnectorError(
                    f"Response exceeded max_bytes ({self.config.max_bytes})",
                    retryable=False,
                )
            chunks.append(chunk)
        return b"".join(chunks)


@dataclass(frozen=True)
class SitemapEntry:
    """Single URL entry extracted from an XML sitemap."""

    loc: str
    lastmod: str | None = None
    changefreq: str | None = None


class SitemapParser:
    """Parses standard sitemap <urlset> and <sitemapindex> XML documents."""

    @staticmethod
    def _strip_ns(tag: str) -> str:
        return tag.split("}", 1)[-1] if "}" in tag else tag

    def parse(self, xml_bytes: bytes) -> tuple[list[SitemapEntry], list[str]]:
        """Return (url_entries, nested_sitemap_urls) parsed from XML bytes."""
        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            raise ConnectorError(f"Malformed sitemap XML: {exc}", retryable=False, cause=exc) from exc

        root_name = self._strip_ns(root.tag)
        entries: list[SitemapEntry] = []
        child_sitemaps: list[str] = []

        if root_name == "sitemapindex":
            for node in root:
                if self._strip_ns(node.tag) != "sitemap":
                    continue
                for child in node:
                    if self._strip_ns(child.tag) == "loc" and child.text:
                        child_sitemaps.append(child.text.strip())
        elif root_name == "urlset":
            for node in root:
                if self._strip_ns(node.tag) != "url":
                    continue
                loc = lastmod = changefreq = None
                for child in node:
                    tag = self._strip_ns(child.tag)
                    text = (child.text or "").strip()
                    if tag == "loc":
                        loc = text
                    elif tag == "lastmod":
                        lastmod = text or None
                    elif tag == "changefreq":
                        changefreq = text or None
                if loc:
                    entries.append(SitemapEntry(loc=loc, lastmod=lastmod, changefreq=changefreq))
        else:
            raise ConnectorError(f"Unexpected sitemap root element: <{root_name}>", retryable=False)

        return entries, child_sitemaps


class URLConnector(BaseConnector):
    """Connector ingesting an explicit list of URLs or sitemap roots."""

    def __init__(
        self,
        config: ConnectorConfig,
        *,
        urls: Sequence[str] = (),
        sitemap_urls: Sequence[str] = (),
        fetcher: URLFetcher | None = None,
        max_sitemap_depth: int = 2,
    ) -> None:
        super().__init__(config)
        self._urls = list(urls)
        self._sitemap_urls = list(sitemap_urls)
        self._fetcher = fetcher or URLFetcher(URLFetcherConfig(max_bytes=config.max_file_size_bytes))
        self._sitemap_parser = SitemapParser()
        self._max_sitemap_depth = max_sitemap_depth

    def _expand_sitemap(self, sitemap_url: str, depth: int, seen: set[str]) -> Iterator[SitemapEntry]:
        if depth > self._max_sitemap_depth or sitemap_url in seen:
            return
        seen.add(sitemap_url)
        fetched = self._fetcher.fetch(sitemap_url)
        entries, nested = self._sitemap_parser.parse(fetched.content)
        yield from entries
        for child in nested:
            yield from self._expand_sitemap(child, depth + 1, seen)

    def discover(self, checkpoint: ConnectorCheckpoint | None = None) -> Iterator[SourceRef]:
        """Yield SourceRef entries for configured URLs and expanded sitemaps."""
        self._ensure_open()
        seen_sitemaps: set[str] = set()
        seen_urls: set[str] = set()
        for url in self._urls:
            if url not in seen_urls:
                seen_urls.add(url)
                yield SourceRef(connector=self.name, uri=url, external_id=url)
        for sitemap in self._sitemap_urls:
            for entry in self._expand_sitemap(sitemap, 0, seen_sitemaps):
                if entry.loc not in seen_urls:
                    seen_urls.add(entry.loc)
                    yield SourceRef(
                        connector=self.name,
                        uri=entry.loc,
                        external_id=entry.loc,
                        metadata={"lastmod": entry.lastmod, "changefreq": entry.changefreq},
                    )

    def fetch(self, source: SourceRef) -> RawArtifact:
        """Fetch a remote URL and convert it to a RawArtifact."""
        self._ensure_open()
        result = self._fetcher.fetch(source.uri, etag=source.etag)
        filename = Path(urlparse(result.url).path).name or "index.html"
        return RawArtifact(
            source=source,
            filename=filename,
            payload=result.content,
            mime_type=result.content_type or detect_mime_from_bytes(result.content[:512], filename=filename),
            content_hash=sha256_bytes(result.content),
            metadata={"status_code": result.status_code, "etag": result.etag},
        )
