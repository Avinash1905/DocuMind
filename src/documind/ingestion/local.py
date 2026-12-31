"""Local filesystem connector and polling directory watcher."""

from __future__ import annotations

import fnmatch
import os
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from documind.core.cache import sha256_bytes
from documind.core.exceptions import ConnectorError, ResourceNotFoundError
from documind.core.models import SourceRef
from documind.core.utils import detect_mime_from_bytes, is_within_directory
from documind.ingestion.base import (
    BaseConnector,
    ConnectorCheckpoint,
    ConnectorConfig,
    RawArtifact,
)


class FileEventType(str, Enum):
    """Types of filesystem changes detected by PollingFolderWatcher."""

    CREATED = "created"
    MODIFIED = "modified"
    DELETED = "deleted"


@dataclass(frozen=True)
class LocalFileEvent:
    """Snapshot event representing a filesystem change."""

    event_type: FileEventType
    path: Path
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True)
class LocalConnectorConfig(ConnectorConfig):
    """Configuration for scanning a local directory tree."""

    root_dir: Path = Path(".")
    recursive: bool = True
    follow_symlinks: bool = False
    ignore_hidden: bool = True


class LocalFolderConnector(BaseConnector):
    """Scans and fetches documents from a local directory with safety checks."""

    def __init__(self, config: LocalConnectorConfig) -> None:
        super().__init__(config)
        self.local_config = config
        self.root_dir = Path(config.root_dir).resolve()

    def _is_ignored(self, rel_path: Path) -> bool:
        if self.local_config.ignore_hidden and any(
            part.startswith(".") for part in rel_path.parts
        ):
            return True
        rel_posix = rel_path.as_posix()
        for pattern in self.local_config.exclude_patterns:
            if fnmatch.fnmatch(rel_posix, pattern) or fnmatch.fnmatch(rel_path.name, pattern):
                return True
        return False

    def _iter_files(self) -> Iterator[Path]:
        if not self.root_dir.is_dir():
            raise ConnectorError(
                f"Local root directory does not exist: {self.root_dir}",
                retryable=False,
            )
        if self.local_config.recursive:
            for dirpath, dirnames, filenames in os.walk(
                self.root_dir, followlinks=self.local_config.follow_symlinks
            ):
                base = Path(dirpath)
                if self.local_config.ignore_hidden:
                    dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                else:
                    dirnames.sort()
                for filename in sorted(filenames):
                    yield base / filename
        else:
            for entry in sorted(self.root_dir.iterdir()):
                if entry.is_file():
                    yield entry

    def discover(self, checkpoint: ConnectorCheckpoint | None = None) -> Iterator[SourceRef]:
        """Yield SourceRef entries modified after the optional checkpoint cursor."""
        self._ensure_open()
        min_mtime_ns = 0
        if checkpoint and checkpoint.cursor:
            try:
                min_mtime_ns = int(checkpoint.cursor)
            except ValueError as exc:
                raise ConnectorError(f"Invalid local checkpoint cursor: {checkpoint.cursor!r}", cause=exc) from exc

        for file_path in self._iter_files():
            if not self.local_config.follow_symlinks and file_path.is_symlink():
                continue
            resolved = file_path.resolve()
            if not is_within_directory(self.root_dir, resolved):
                continue
            rel_path = resolved.relative_to(self.root_dir)
            if self._is_ignored(rel_path):
                continue
            if not self._allowed_extension(rel_path.name):
                continue
            try:
                stat = resolved.stat()
            except OSError:
                continue
            if not self._allowed_size(stat.st_size):
                continue
            if stat.st_mtime_ns <= min_mtime_ns:
                continue

            modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
            yield SourceRef(
                connector=self.name,
                uri=resolved.as_uri(),
                external_id=rel_path.as_posix(),
                etag=f"{stat.st_size}-{stat.st_mtime_ns}",
                last_modified=modified,
                metadata={"relative_path": rel_path.as_posix(), "size_bytes": stat.st_size},
            )

    def fetch(self, source: SourceRef) -> RawArtifact:
        """Read bytes for a local file referenced by source.external_id."""
        self._ensure_open()
        target = (self.root_dir / source.external_id).resolve()
        if not is_within_directory(self.root_dir, target):
            raise ConnectorError(f"Refusing to read path outside root: {source.external_id}", retryable=False)
        if not target.is_file():
            raise ResourceNotFoundError(f"Local file not found: {target}")
        stat = target.stat()
        if not self._allowed_size(stat.st_size):
            raise ConnectorError(
                f"File exceeds max_file_size_bytes ({stat.st_size} > {self.config.max_file_size_bytes})",
                retryable=False,
            )
        payload = target.read_bytes()
        mime = detect_mime_from_bytes(payload[:512], filename=target.name)
        return RawArtifact(
            source=source,
            filename=target.name,
            payload=payload,
            mime_type=mime,
            content_hash=sha256_bytes(payload),
            metadata={"path": str(target), "relative_path": source.external_id},
        )

    def health_check(self) -> bool:
        return not self._closed and self.root_dir.is_dir()


class PollingFolderWatcher:
    """Stat-based polling watcher emitting created, modified, and deleted file events."""

    def __init__(
        self,
        root_dir: Path | str,
        *,
        interval_seconds: float = 2.0,
        include_extensions: tuple[str, ...] = (),
        ignore_hidden: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.interval_seconds = max(0.05, interval_seconds)
        self.include_extensions = tuple(ext.lower() for ext in include_extensions)
        self.ignore_hidden = ignore_hidden
        self._snapshot: dict[Path, tuple[int, int]] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _scan(self) -> dict[Path, tuple[int, int]]:
        state: dict[Path, tuple[int, int]] = {}
        if not self.root_dir.is_dir():
            return state
        for dirpath, dirnames, filenames in os.walk(self.root_dir):
            if self.ignore_hidden:
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for name in filenames:
                if self.ignore_hidden and name.startswith("."):
                    continue
                if self.include_extensions and not name.lower().endswith(self.include_extensions):
                    continue
                path = Path(dirpath) / name
                try:
                    stat = path.stat()
                    state[path] = (stat.st_size, stat.st_mtime_ns)
                except OSError:
                    continue
        return state

    def poll_once(self) -> list[LocalFileEvent]:
        """Compare current directory state against the previous snapshot."""
        current = self._scan()
        events: list[LocalFileEvent] = []
        for path, (size, mtime_ns) in sorted(current.items()):
            prev = self._snapshot.get(path)
            if prev is None:
                events.append(LocalFileEvent(FileEventType.CREATED, path, size, mtime_ns))
            elif prev != (size, mtime_ns):
                events.append(LocalFileEvent(FileEventType.MODIFIED, path, size, mtime_ns))
        for path, (size, mtime_ns) in sorted(self._snapshot.items()):
            if path not in current:
                events.append(LocalFileEvent(FileEventType.DELETED, path, size, mtime_ns))
        self._snapshot = current
        return events

    def start(self, callback: Callable[[list[LocalFileEvent]], None]) -> None:
        """Start background polling thread invoking callback on non-empty batches."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._snapshot = self._scan()

        def _loop() -> None:
            while not self._stop_event.wait(self.interval_seconds):
                events = self.poll_once()
                if events:
                    callback(events)

        self._thread = threading.Thread(target=_loop, name="documind-folder-watcher", daemon=True)
        self._thread.start()

    def stop(self, *, timeout: float = 5.0) -> None:
        """Signal the background polling thread to exit."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
