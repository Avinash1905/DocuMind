"""Google Cloud Storage and Azure Blob Storage ingestion connectors."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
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
    from google.cloud import storage as gcs_storage  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    gcs_storage = None

try:
    from azure.storage.blob import BlobServiceClient  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    BlobServiceClient = None


@dataclass(frozen=True)
class CloudObjectMeta:
    """Normalized metadata record across cloud object stores."""

    provider: str
    container: str
    name: str
    size_bytes: int
    etag: str | None = None
    last_modified: datetime | None = None
    content_type: str | None = None


@dataclass(frozen=True)
class GCSConfig(ConnectorConfig):
    """Configuration for Google Cloud Storage ingestion."""

    bucket: str = ""
    prefix: str = ""
    project: str | None = None


class GCSClientProtocol(Protocol):
    """Minimal protocol satisfied by google.cloud.storage.Client or test doubles."""

    def list_blobs(self, bucket_name: str, *, prefix: str = "") -> Iterable[Any]:
        ...

    def bucket(self, bucket_name: str) -> Any:
        ...


def build_gcs_client(config: GCSConfig) -> GCSClientProtocol:
    """Create a Google Cloud Storage client when optional package is available."""
    if gcs_storage is None:
        raise DependencyMissingError(
            "Optional dependency 'google-cloud-storage' is required. Install with: pip install 'documind[gcs]'"
        )
    return gcs_storage.Client(project=config.project)  # type: ignore[no-any-return]


class GCSConnector(BaseConnector):
    """Connector listing and downloading blobs from Google Cloud Storage."""

    def __init__(self, config: GCSConfig, *, client: GCSClientProtocol | None = None) -> None:
        super().__init__(config)
        if not config.bucket:
            raise ConnectorError("GCSConfig.bucket is required", retryable=False)
        self.gcs_config = config
        self._client = client if client is not None else build_gcs_client(config)

    def _gcs_uri(self, blob_name: str) -> str:
        return f"gs://{self.gcs_config.bucket}/{blob_name}"

    def discover(self, checkpoint: ConnectorCheckpoint | None = None) -> Iterator[SourceRef]:
        """Yield SourceRef entries for blobs under the configured bucket prefix."""
        self._ensure_open()
        cutoff: datetime | None = None
        if checkpoint and checkpoint.last_synced_at:
            cutoff = checkpoint.last_synced_at
        try:
            blobs = self._client.list_blobs(self.gcs_config.bucket, prefix=self.gcs_config.prefix)
        except Exception as exc:
            raise ConnectorError(f"Failed listing GCS bucket {self.gcs_config.bucket}: {exc}", cause=exc) from exc

        for blob in blobs:
            name = str(getattr(blob, "name"))
            size = int(getattr(blob, "size", 0) or 0)
            updated = getattr(blob, "updated", None)
            if name.endswith("/") or not self._allowed_size(size) or not self._allowed_extension(name):
                continue
            if cutoff and isinstance(updated, datetime) and updated <= cutoff:
                continue
            yield SourceRef(
                connector=self.name,
                uri=self._gcs_uri(name),
                external_id=name,
                etag=getattr(blob, "etag", None),
                last_modified=updated if isinstance(updated, datetime) else None,
                metadata={
                    "provider": "gcs",
                    "bucket": self.gcs_config.bucket,
                    "size_bytes": size,
                },
            )

    def fetch(self, source: SourceRef) -> RawArtifact:
        """Download a GCS blob payload into a RawArtifact."""
        self._ensure_open()
        try:
            bucket = self._client.bucket(self.gcs_config.bucket)
            blob = bucket.blob(source.external_id)
            payload = bytes(blob.download_as_bytes())
        except Exception as exc:
            raise ConnectorError(f"Failed fetching {self._gcs_uri(source.external_id)}: {exc}", cause=exc) from exc
        if not self._allowed_size(len(payload)):
            raise ConnectorError(f"GCS blob exceeds max_file_size_bytes ({len(payload)})", retryable=False)
        filename = Path(source.external_id).name or "blob"
        content_type = getattr(blob, "content_type", None) or detect_mime_from_bytes(
            payload[:512], filename=filename
        )
        return RawArtifact(
            source=source,
            filename=filename,
            payload=payload,
            mime_type=content_type,
            content_hash=sha256_bytes(payload),
            metadata={"provider": "gcs", "bucket": self.gcs_config.bucket, "blob": source.external_id},
        )


@dataclass(frozen=True)
class AzureBlobConfig(ConnectorConfig):
    """Configuration for Azure Blob Storage ingestion."""

    container: str = ""
    prefix: str = ""
    connection_string: str | None = None
    account_url: str | None = None


class AzureContainerProtocol(Protocol):
    """Minimal protocol satisfied by azure.storage.blob.ContainerClient."""

    def list_blobs(self, *, name_starts_with: str | None = None) -> Iterable[Any]:
        ...

    def download_blob(self, blob: str) -> Any:
        ...


def build_azure_container_client(config: AzureBlobConfig) -> AzureContainerProtocol:
    """Create an Azure ContainerClient when optional package is available."""
    if BlobServiceClient is None:
        raise DependencyMissingError(
            "Optional dependency 'azure-storage-blob' is required. Install with: pip install 'documind[azure]'"
        )
    if config.connection_string:
        service = BlobServiceClient.from_connection_string(config.connection_string)
    elif config.account_url:
        service = BlobServiceClient(account_url=config.account_url)
    else:
        raise ConnectorError("AzureBlobConfig requires connection_string or account_url", retryable=False)
    return service.get_container_client(config.container)  # type: ignore[no-any-return]


class AzureBlobConnector(BaseConnector):
    """Connector listing and downloading blobs from Azure Blob Storage."""

    def __init__(
        self,
        config: AzureBlobConfig,
        *,
        container_client: AzureContainerProtocol | None = None,
    ) -> None:
        super().__init__(config)
        if not config.container:
            raise ConnectorError("AzureBlobConfig.container is required", retryable=False)
        self.azure_config = config
        self._container = (
            container_client if container_client is not None else build_azure_container_client(config)
        )

    def _azure_uri(self, blob_name: str) -> str:
        return f"azure://{self.azure_config.container}/{blob_name}"

    def discover(self, checkpoint: ConnectorCheckpoint | None = None) -> Iterator[SourceRef]:
        """Yield SourceRef entries for blobs matching prefix and filters."""
        self._ensure_open()
        cutoff = checkpoint.last_synced_at if checkpoint else None
        try:
            blobs = self._container.list_blobs(name_starts_with=self.azure_config.prefix or None)
        except Exception as exc:
            raise ConnectorError(
                f"Failed listing Azure container {self.azure_config.container}: {exc}", cause=exc
            ) from exc

        for blob in blobs:
            name = str(getattr(blob, "name"))
            size = int(getattr(blob, "size", 0) or 0)
            last_mod = getattr(blob, "last_modified", None)
            if name.endswith("/") or not self._allowed_size(size) or not self._allowed_extension(name):
                continue
            if cutoff and isinstance(last_mod, datetime) and last_mod <= cutoff:
                continue
            yield SourceRef(
                connector=self.name,
                uri=self._azure_uri(name),
                external_id=name,
                etag=getattr(blob, "etag", None),
                last_modified=last_mod if isinstance(last_mod, datetime) else None,
                metadata={
                    "provider": "azure",
                    "container": self.azure_config.container,
                    "size_bytes": size,
                },
            )

    def fetch(self, source: SourceRef) -> RawArtifact:
        """Download an Azure blob into a RawArtifact."""
        self._ensure_open()
        try:
            downloader = self._container.download_blob(source.external_id)
            payload = bytes(downloader.readall())
        except Exception as exc:
            raise ConnectorError(
                f"Failed fetching {self._azure_uri(source.external_id)}: {exc}", cause=exc
            ) from exc
        if not self._allowed_size(len(payload)):
            raise ConnectorError(f"Azure blob exceeds max_file_size_bytes ({len(payload)})", retryable=False)
        filename = Path(source.external_id).name or "blob"
        return RawArtifact(
            source=source,
            filename=filename,
            payload=payload,
            mime_type=detect_mime_from_bytes(payload[:512], filename=filename),
            content_hash=sha256_bytes(payload),
            metadata={
                "provider": "azure",
                "container": self.azure_config.container,
                "blob": source.external_id,
            },
        )
