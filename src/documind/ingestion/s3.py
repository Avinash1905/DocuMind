"""S3-compatible object storage connector with guarded boto3 and SigV4 helper."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from documind.core.cache import sha256_bytes
from documind.core.exceptions import ConnectorError, DependencyMissingError
from documind.core.models import SourceRef
from documind.core.utils import detect_mime_from_bytes
from documind.ingestion.base import (
    BaseConnector,
    ConnectorCheckpoint,
    ConnectorConfig,
    RawArtifact,
)

try:
    import boto3  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    boto3 = None


@dataclass(frozen=True)
class S3Config(ConnectorConfig):
    """Configuration for connecting to AWS S3 or S3-compatible stores (MinIO/R2)."""

    bucket: str = ""
    prefix: str = ""
    region: str = "us-east-1"
    endpoint_url: str | None = None
    access_key_id: str | None = None
    secret_access_key: str | None = None
    session_token: str | None = None
    page_size: int = 1000


@dataclass(frozen=True)
class S3ObjectMeta:
    """Lightweight descriptor returned when listing objects."""

    key: str
    size_bytes: int
    etag: str | None = None
    last_modified: datetime | None = None
    content_type: str | None = None


class S3ClientProtocol(Protocol):
    """Minimal subset of boto3 S3 client methods used by S3Connector."""

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
        ...

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        ...


def _hmac_sha256(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


class SigV4Signer:
    """Pure-stdlib AWS Signature Version 4 header signer for S3 HTTP calls."""

    def __init__(self, access_key: str, secret_key: str, region: str, service: str = "s3") -> None:
        self.access_key = access_key
        self.secret_key = secret_key
        self.region = region
        self.service = service

    def _derive_signing_key(self, date_stamp: str) -> bytes:
        k_date = _hmac_sha256(f"AWS4{self.secret_key}".encode("utf-8"), date_stamp)
        k_region = _hmac_sha256(k_date, self.region)
        k_service = _hmac_sha256(k_region, self.service)
        return _hmac_sha256(k_service, "aws4_request")

    def sign_headers(
        self,
        *,
        method: str,
        canonical_uri: str,
        canonical_query: str,
        headers: dict[str, str],
        payload: bytes = b"",
        timestamp: datetime | None = None,
    ) -> dict[str, str]:
        """Return signed request headers including Authorization and x-amz-date."""
        now = (timestamp or datetime.now(timezone.utc)).astimezone(timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        payload_hash = sha256_bytes(payload)

        normalized = {k.lower(): " ".join(v.strip().split()) for k, v in headers.items()}
        normalized["x-amz-date"] = amz_date
        normalized["x-amz-content-sha256"] = payload_hash

        sorted_keys = sorted(normalized.keys())
        canonical_headers = "".join(f"{k}:{normalized[k]}\n" for k in sorted_keys)
        signed_headers = ";".join(sorted_keys)
        canonical_request = "\n".join(
            [method.upper(), canonical_uri, canonical_query, canonical_headers, signed_headers, payload_hash]
        )

        scope = f"{date_stamp}/{self.region}/{self.service}/aws4_request"
        string_to_sign = "\n".join(
            ["AWS4-HMAC-SHA256", amz_date, scope, sha256_bytes(canonical_request.encode("utf-8"))]
        )
        signing_key = self._derive_signing_key(date_stamp)
        signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

        result = dict(headers)
        result["x-amz-date"] = amz_date
        result["x-amz-content-sha256"] = payload_hash
        result["Authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key}/{scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )
        return result


def build_boto3_s3_client(config: S3Config) -> S3ClientProtocol:
    """Instantiate a boto3 S3 client if the optional boto3 package is installed."""
    if boto3 is None:
        raise DependencyMissingError(
            "Optional dependency 'boto3' is required for S3Connector. Install with: pip install 'documind[s3]'"
        )
    kwargs: dict[str, Any] = {"region_name": config.region}
    if config.endpoint_url:
        kwargs["endpoint_url"] = config.endpoint_url
    if config.access_key_id and config.secret_access_key:
        kwargs["aws_access_key_id"] = config.access_key_id
        kwargs["aws_secret_access_key"] = config.secret_access_key
        if config.session_token:
            kwargs["aws_session_token"] = config.session_token
    return boto3.client("s3", **kwargs)  # type: ignore[no-any-return]


class S3Connector(BaseConnector):
    """Lists and fetches documents from an S3 or S3-compatible bucket."""

    def __init__(self, config: S3Config, *, client: S3ClientProtocol | None = None) -> None:
        super().__init__(config)
        if not config.bucket:
            raise ConnectorError("S3Config.bucket is required", retryable=False)
        self.s3_config = config
        self._client = client if client is not None else build_boto3_s3_client(config)

    def _s3_uri(self, key: str) -> str:
        return f"s3://{self.s3_config.bucket}/{key}"

    def discover(self, checkpoint: ConnectorCheckpoint | None = None) -> Iterator[SourceRef]:
        """Paginate through bucket objects matching prefix and extension filters."""
        self._ensure_open()
        token: str | None = checkpoint.cursor if checkpoint else None
        while True:
            params: dict[str, Any] = {
                "Bucket": self.s3_config.bucket,
                "Prefix": self.s3_config.prefix,
                "MaxKeys": self.s3_config.page_size,
            }
            if token:
                params["ContinuationToken"] = token
            try:
                response = self._client.list_objects_v2(**params)
            except Exception as exc:
                raise ConnectorError(f"Failed listing S3 bucket {self.s3_config.bucket}: {exc}", cause=exc) from exc

            for item in response.get("Contents", []):
                key = str(item["Key"])
                size = int(item.get("Size", 0))
                if key.endswith("/") or not self._allowed_size(size) or not self._allowed_extension(key):
                    continue
                etag = str(item["ETag"]).strip('"') if item.get("ETag") else None
                last_mod = item.get("LastModified")
                yield SourceRef(
                    connector=self.name,
                    uri=self._s3_uri(key),
                    external_id=key,
                    etag=etag,
                    last_modified=last_mod if isinstance(last_mod, datetime) else None,
                    metadata={"bucket": self.s3_config.bucket, "size_bytes": size},
                )

            if not response.get("IsTruncated"):
                break
            token = response.get("NextContinuationToken")
            if not token:
                break

    def fetch(self, source: SourceRef) -> RawArtifact:
        """Download an S3 object body and wrap it in a RawArtifact."""
        self._ensure_open()
        key = source.external_id
        try:
            response = self._client.get_object(Bucket=self.s3_config.bucket, Key=key)
            body = response["Body"]
            payload = body.read() if hasattr(body, "read") else bytes(body)
        except Exception as exc:
            raise ConnectorError(f"Failed fetching {self._s3_uri(key)}: {exc}", cause=exc) from exc

        if not self._allowed_size(len(payload)):
            raise ConnectorError(
                f"S3 object {key} exceeds max_file_size_bytes ({len(payload)})",
                retryable=False,
            )
        filename = Path(key).name or "object"
        content_type = response.get("ContentType") or detect_mime_from_bytes(payload[:512], filename=filename)
        return RawArtifact(
            source=source,
            filename=filename,
            payload=payload,
            mime_type=content_type,
            content_hash=sha256_bytes(payload),
            metadata={
                "bucket": self.s3_config.bucket,
                "key": key,
                "etag": str(response.get("ETag", "")).strip('"') or source.etag,
            },
        )
