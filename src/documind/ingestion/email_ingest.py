"""RFC 5322 EML message and attachment ingester (pure stdlib)."""

from __future__ import annotations

import email
import email.policy
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path

from documind.core.cache import sha256_bytes
from documind.core.exceptions import IngestionError
from documind.core.models import SourceRef
from documind.core.utils import detect_mime_from_bytes, safe_filename
from documind.ingestion.base import (
    BaseConnector,
    ConnectorCheckpoint,
    ConnectorConfig,
    RawArtifact,
)


@dataclass(frozen=True)
class EmailAttachment:
    """Single attachment extracted from a MIME message."""

    filename: str
    content_type: str
    payload: bytes
    content_hash: str
    content_id: str | None = None
    is_inline: bool = False

    @property
    def size_bytes(self) -> int:
        return len(self.payload)


@dataclass(frozen=True)
class ParsedEmail:
    """Structured representation of a parsed EML message."""

    message_id: str
    subject: str
    sender: str
    recipients: tuple[str, ...]
    cc: tuple[str, ...]
    sent_at: datetime | None
    body_text: str
    body_html: str
    attachments: tuple[EmailAttachment, ...] = ()
    headers: dict[str, str] = field(default_factory=dict)


class EMLIngester:
    """Parses raw EML bytes into headers, text/HTML bodies, and safe attachments."""

    def __init__(
        self,
        *,
        max_attachment_bytes: int = 25 * 1024 * 1024,
        max_attachments: int = 50,
        include_inline: bool = False,
        allowed_attachment_types: tuple[str, ...] = (),
    ) -> None:
        self.max_attachment_bytes = max_attachment_bytes
        self.max_attachments = max_attachments
        self.include_inline = include_inline
        self.allowed_attachment_types = tuple(t.lower() for t in allowed_attachment_types)

    def _parse_addresses(self, values: list[str] | None) -> tuple[str, ...]:
        if not values:
            return ()
        return tuple(addr for _, addr in getaddresses(values) if addr)

    def _parse_date(self, value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            return parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None

    def _extract_bodies(self, msg: EmailMessage) -> tuple[str, str]:
        text_parts: list[str] = []
        html_parts: list[str] = []
        if msg.is_multipart():
            for part in msg.walk():
                if part.is_multipart():
                    continue
                disposition = (part.get_content_disposition() or "").lower()
                if disposition == "attachment":
                    continue
                ctype = part.get_content_type().lower()
                if ctype == "text/plain":
                    content = part.get_content()
                    if isinstance(content, str):
                        text_parts.append(content)
                elif ctype == "text/html":
                    content = part.get_content()
                    if isinstance(content, str):
                        html_parts.append(content)
        else:
            ctype = msg.get_content_type().lower()
            content = msg.get_content()
            if isinstance(content, str):
                if ctype == "text/html":
                    html_parts.append(content)
                elif ctype == "text/plain":
                    text_parts.append(content)
        return "\n".join(text_parts).strip(), "\n".join(html_parts).strip()

    def _extract_attachments(self, msg: EmailMessage) -> tuple[EmailAttachment, ...]:
        attachments: list[EmailAttachment] = []
        for part in msg.walk():
            if part.is_multipart():
                continue
            disposition = (part.get_content_disposition() or "").lower()
            raw_filename = part.get_filename()
            is_inline = disposition == "inline"
            if disposition != "attachment" and not (self.include_inline and is_inline and raw_filename):
                continue
            if len(attachments) >= self.max_attachments:
                raise IngestionError(f"Email exceeds max_attachments limit ({self.max_attachments})")

            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            if not isinstance(payload, (bytes, bytearray)):
                payload = str(payload).encode("utf-8", errors="replace")
            raw_bytes = bytes(payload)
            if len(raw_bytes) > self.max_attachment_bytes:
                raise IngestionError(
                    f"Attachment exceeds max_attachment_bytes ({len(raw_bytes)} > {self.max_attachment_bytes})"
                )

            filename = safe_filename(raw_filename or f"attachment_{len(attachments) + 1}")
            content_type = part.get_content_type().lower() or detect_mime_from_bytes(
                raw_bytes[:512], filename=filename
            )
            if self.allowed_attachment_types and content_type not in self.allowed_attachment_types:
                continue
            attachments.append(
                EmailAttachment(
                    filename=filename,
                    content_type=content_type,
                    payload=raw_bytes,
                    content_hash=sha256_bytes(raw_bytes),
                    content_id=part.get("Content-ID"),
                    is_inline=is_inline,
                )
            )
        return tuple(attachments)

    def parse(self, raw_eml: bytes) -> ParsedEmail:
        """Parse raw EML bytes into a ParsedEmail dataclass."""
        try:
            msg = email.message_from_bytes(raw_eml, policy=email.policy.default)
        except Exception as exc:
            raise IngestionError(f"Failed to parse EML message: {exc}", cause=exc) from exc

        assert isinstance(msg, EmailMessage)
        body_text, body_html = self._extract_bodies(msg)
        attachments = self._extract_attachments(msg)
        sender_addrs = self._parse_addresses(msg.get_all("From"))
        return ParsedEmail(
            message_id=(msg.get("Message-ID") or "").strip(),
            subject=(msg.get("Subject") or "").strip(),
            sender=sender_addrs[0] if sender_addrs else (msg.get("From") or "").strip(),
            recipients=self._parse_addresses(msg.get_all("To")),
            cc=self._parse_addresses(msg.get_all("Cc")),
            sent_at=self._parse_date(msg.get("Date")),
            body_text=body_text,
            body_html=body_html,
            attachments=attachments,
            headers={k: str(v) for k, v in msg.items()},
        )

    def to_artifacts(self, raw_eml: bytes, source: SourceRef, *, include_body: bool = True) -> list[RawArtifact]:
        """Convert an EML message into RawArtifacts for its body and attachments."""
        parsed = self.parse(raw_eml)
        artifacts: list[RawArtifact] = []
        base_meta = {
            "message_id": parsed.message_id,
            "subject": parsed.subject,
            "sender": parsed.sender,
            "recipients": list(parsed.recipients),
        }
        if include_body and (parsed.body_text or parsed.body_html):
            body_bytes = (parsed.body_text or parsed.body_html).encode("utf-8")
            body_mime = "text/plain" if parsed.body_text else "text/html"
            ext = ".txt" if parsed.body_text else ".html"
            artifacts.append(
                RawArtifact(
                    source=source,
                    filename=safe_filename(f"{parsed.subject or 'email'}{ext}"),
                    payload=body_bytes,
                    mime_type=body_mime,
                    content_hash=sha256_bytes(body_bytes),
                    metadata={**base_meta, "part": "body"},
                )
            )
        for att in parsed.attachments:
            att_source = SourceRef(
                connector=source.connector,
                uri=f"{source.uri}#attachment:{att.filename}",
                external_id=f"{source.external_id}:{att.filename}",
                last_modified=parsed.sent_at,
                metadata={**base_meta, "part": "attachment"},
            )
            artifacts.append(
                RawArtifact(
                    source=att_source,
                    filename=att.filename,
                    payload=att.payload,
                    mime_type=att.content_type,
                    content_hash=att.content_hash,
                    metadata={**base_meta, "content_id": att.content_id, "is_inline": att.is_inline},
                )
            )
        return artifacts


class EMLFolderConnector(BaseConnector):
    """Discovers `.eml` files in a folder and fetches their bodies/attachments."""

    def __init__(
        self,
        config: ConnectorConfig,
        root_dir: Path | str,
        *,
        ingester: EMLIngester | None = None,
    ) -> None:
        super().__init__(config)
        self.root_dir = Path(root_dir).resolve()
        self.ingester = ingester or EMLIngester(max_attachment_bytes=config.max_file_size_bytes)

    def discover(self, checkpoint: ConnectorCheckpoint | None = None) -> Iterator[SourceRef]:
        """Yield SourceRef entries for all `.eml` files in root_dir."""
        self._ensure_open()
        if not self.root_dir.is_dir():
            return
        for path in sorted(self.root_dir.rglob("*.eml")):
            if path.is_file():
                rel = path.relative_to(self.root_dir).as_posix()
                yield SourceRef(connector=self.name, uri=path.as_uri(), external_id=rel)

    def fetch(self, source: SourceRef) -> RawArtifact:
        """Fetch raw EML file payload."""
        self._ensure_open()
        path = (self.root_dir / source.external_id).resolve()
        payload = path.read_bytes()
        return RawArtifact(
            source=source,
            filename=path.name,
            payload=payload,
            mime_type="message/rfc822",
            content_hash=sha256_bytes(payload),
        )
