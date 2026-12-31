"""Typed configuration dataclasses and environment variable loader."""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class Environment(str, Enum):
    """Supported deployment environments."""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TEST = "test"


class LogLevel(str, Enum):
    """Supported logging verbosity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class StorageBackend(str, Enum):
    """Supported artifact storage backends."""

    LOCAL = "local"
    S3 = "s3"
    GCS = "gcs"
    AZURE = "azure"


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean environment value: {value!r}")


def _parse_int(value: str | None, default: int, *, minimum: int | None = None) -> int:
    if value is None or value.strip() == "":
        parsed = default
    else:
        parsed = int(value.strip())
    if minimum is not None and parsed < minimum:
        raise ValueError(f"Integer value {parsed} must be >= {minimum}")
    return parsed


def _parse_csv(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None or value.strip() == "":
        return default
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class DatabaseConfig:
    """Relational metadata store configuration."""

    url: str = "sqlite:///.documind/metadata.sqlite3"
    pool_size: int = 5
    echo_sql: bool = False
    connect_timeout_seconds: int = 10


@dataclass(frozen=True)
class StorageConfig:
    """Blob and artifact storage configuration."""

    backend: StorageBackend = StorageBackend.LOCAL
    local_root: Path = field(default_factory=lambda: Path(".documind/storage"))
    bucket: str = ""
    region: str = "us-east-1"
    endpoint_url: str | None = None
    prefix: str = "documind/"


@dataclass(frozen=True)
class IngestionConfig:
    """Ingestion pipeline limits and defaults."""

    max_file_size_bytes: int = 50 * 1024 * 1024
    max_archive_depth: int = 3
    max_archive_entries: int = 1000
    dedup_db_path: Path = field(default_factory=lambda: Path(".documind/dedup.sqlite3"))
    quarantine_dir: Path = field(default_factory=lambda: Path(".documind/quarantine"))
    allowed_extensions: tuple[str, ...] = (
        ".pdf",
        ".docx",
        ".xlsx",
        ".csv",
        ".tsv",
        ".pptx",
        ".txt",
        ".md",
        ".eml",
    )
    poll_interval_seconds: float = 5.0
    batch_size: int = 50


@dataclass(frozen=True)
class ParsingConfig:
    """Document parsing defaults and resource guards."""

    extract_tables: bool = True
    extract_notes: bool = True
    max_pages: int = 1000
    max_cells_per_sheet: int = 200_000
    default_encoding: str = "utf-8"
    preserve_whitespace: bool = False


@dataclass(frozen=True)
class ObservabilityConfig:
    """Logging, metrics, and tracing settings."""

    log_level: LogLevel = LogLevel.INFO
    json_logs: bool = True
    service_name: str = "documind"
    metrics_enabled: bool = True
    trace_sample_rate: float = 1.0


@dataclass(frozen=True)
class SecurityConfig:
    """Security and webhook verification settings."""

    webhook_secret: str = ""
    max_webhook_skew_seconds: int = 300
    allow_private_urls: bool = False
    redact_keys: tuple[str, ...] = ("password", "secret", "token", "api_key", "authorization")


@dataclass(frozen=True)
class Settings:
    """Top-level immutable DocuMind runtime configuration."""

    env: Environment = Environment.DEVELOPMENT
    debug: bool = False
    workspace_root: Path = field(default_factory=lambda: Path(".documind"))
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    parsing: ParsingConfig = field(default_factory=ParsingConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)

    def validate(self) -> None:
        """Validate cross-field invariants and raise ValueError on misconfiguration."""
        if self.database.pool_size < 1:
            raise ValueError("database.pool_size must be at least 1")
        if self.ingestion.max_file_size_bytes < 1:
            raise ValueError("ingestion.max_file_size_bytes must be positive")
        if self.ingestion.batch_size < 1:
            raise ValueError("ingestion.batch_size must be at least 1")
        if not 0.0 <= self.observability.trace_sample_rate <= 1.0:
            raise ValueError("observability.trace_sample_rate must be within [0.0, 1.0]")
        if self.storage.backend != StorageBackend.LOCAL and not self.storage.bucket:
            raise ValueError(f"storage.bucket is required for backend {self.storage.backend.value}")
        if self.env == Environment.PRODUCTION and self.debug:
            raise ValueError("debug mode cannot be enabled in production")

    def to_dict(self, *, redact_secrets: bool = True) -> dict[str, Any]:
        """Serialize settings into a JSON-compatible dictionary."""
        data = asdict(self)
        data["env"] = self.env.value
        data["workspace_root"] = str(self.workspace_root)
        data["storage"]["backend"] = self.storage.backend.value
        data["storage"]["local_root"] = str(self.storage.local_root)
        data["ingestion"]["dedup_db_path"] = str(self.ingestion.dedup_db_path)
        data["ingestion"]["quarantine_dir"] = str(self.ingestion.quarantine_dir)
        data["observability"]["log_level"] = self.observability.log_level.value
        if redact_secrets and data["security"]["webhook_secret"]:
            data["security"]["webhook_secret"] = "***REDACTED***"
        return data


def load_settings(
    environ: Mapping[str, str] | None = None,
    *,
    prefix: str = "DOCUMIND_",
) -> Settings:
    """Load and validate Settings from an environment mapping."""
    env_map = os.environ if environ is None else environ

    def get(key: str) -> str | None:
        return env_map.get(f"{prefix}{key}")

    env = Environment((get("ENV") or Environment.DEVELOPMENT.value).lower())
    log_level = LogLevel((get("LOG_LEVEL") or LogLevel.INFO.value).upper())
    backend = StorageBackend((get("STORAGE_BACKEND") or StorageBackend.LOCAL.value).lower())
    workspace_root = Path(get("WORKSPACE_ROOT") or ".documind")

    settings = Settings(
        env=env,
        debug=_parse_bool(get("DEBUG"), env == Environment.DEVELOPMENT),
        workspace_root=workspace_root,
        database=DatabaseConfig(
            url=get("DATABASE_URL") or f"sqlite:///{workspace_root / 'metadata.sqlite3'}",
            pool_size=_parse_int(get("DB_POOL_SIZE"), 5, minimum=1),
            echo_sql=_parse_bool(get("DB_ECHO_SQL"), False),
            connect_timeout_seconds=_parse_int(get("DB_TIMEOUT"), 10, minimum=1),
        ),
        storage=StorageConfig(
            backend=backend,
            local_root=Path(get("STORAGE_LOCAL_ROOT") or workspace_root / "storage"),
            bucket=get("STORAGE_BUCKET") or "",
            region=get("STORAGE_REGION") or "us-east-1",
            endpoint_url=get("STORAGE_ENDPOINT_URL") or None,
            prefix=get("STORAGE_PREFIX") or "documind/",
        ),
        ingestion=IngestionConfig(
            max_file_size_bytes=_parse_int(get("MAX_FILE_SIZE_BYTES"), 50 * 1024 * 1024, minimum=1),
            max_archive_depth=_parse_int(get("MAX_ARCHIVE_DEPTH"), 3, minimum=0),
            max_archive_entries=_parse_int(get("MAX_ARCHIVE_ENTRIES"), 1000, minimum=1),
            dedup_db_path=Path(get("DEDUP_DB_PATH") or workspace_root / "dedup.sqlite3"),
            quarantine_dir=Path(get("QUARANTINE_DIR") or workspace_root / "quarantine"),
            allowed_extensions=_parse_csv(
                get("ALLOWED_EXTENSIONS"), IngestionConfig().allowed_extensions
            ),
            poll_interval_seconds=float(get("POLL_INTERVAL_SECONDS") or 5.0),
            batch_size=_parse_int(get("BATCH_SIZE"), 50, minimum=1),
        ),
        parsing=ParsingConfig(
            extract_tables=_parse_bool(get("EXTRACT_TABLES"), True),
            extract_notes=_parse_bool(get("EXTRACT_NOTES"), True),
            max_pages=_parse_int(get("MAX_PAGES"), 1000, minimum=1),
            max_cells_per_sheet=_parse_int(get("MAX_CELLS_PER_SHEET"), 200_000, minimum=1),
            default_encoding=get("DEFAULT_ENCODING") or "utf-8",
            preserve_whitespace=_parse_bool(get("PRESERVE_WHITESPACE"), False),
        ),
        observability=ObservabilityConfig(
            log_level=log_level,
            json_logs=_parse_bool(get("JSON_LOGS"), True),
            service_name=get("SERVICE_NAME") or "documind",
            metrics_enabled=_parse_bool(get("METRICS_ENABLED"), True),
            trace_sample_rate=float(get("TRACE_SAMPLE_RATE") or 1.0),
        ),
        security=SecurityConfig(
            webhook_secret=get("WEBHOOK_SECRET") or "",
            max_webhook_skew_seconds=_parse_int(get("MAX_WEBHOOK_SKEW_SECONDS"), 300, minimum=1),
            allow_private_urls=_parse_bool(get("ALLOW_PRIVATE_URLS"), False),
        ),
    )
    settings.validate()
    return settings


_settings_lock = threading.Lock()
_cached_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the process-wide cached Settings instance."""
    global _cached_settings
    if _cached_settings is None:
        with _settings_lock:
            if _cached_settings is None:
                _cached_settings = load_settings()
    return _cached_settings


def reset_settings() -> None:
    """Clear the cached Settings singleton (primarily for tests)."""
    global _cached_settings
    with _settings_lock:
        _cached_settings = None
