"""RFC 5322 email parser, quote/signature stripper, and thread builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser, Parser
from email.utils import getaddresses, parsedate_to_datetime
import re


@dataclass(slots=True)
class AttachmentInfo:
    """Metadata summary for a MIME attachment."""

    filename: str
    content_type: str
    size_bytes: int


@dataclass(slots=True)
class ParsedEmail:
    """Structured representation of a single email message."""

    message_id: str
    subject: str
    sender: str
    recipients: list[str]
    cc: list[str]
    date: datetime | None
    body_text: str
    clean_body: str
    quoted_text: str
    signature: str
    in_reply_to: str = ""
    references: list[str] = field(default_factory=list)
    attachments: list[AttachmentInfo] = field(default_factory=list)


@dataclass(slots=True)
class EmailThread:
    """Chronologically ordered group of related email messages."""

    thread_id: str
    subject: str
    messages: list[ParsedEmail] = field(default_factory=list)
    participants: list[str] = field(default_factory=list)


class QuoteStripper:
    """Separate fresh email content from quoted replies and trailing signatures."""

    _REPLY_HEADER_PATTERNS = (
        re.compile(r"^On .+wrote:\s*$", re.IGNORECASE),
        re.compile(r"^-{2,}\s*Original Message\s*-{2,}\s*$", re.IGNORECASE),
        re.compile(r"^From:\s+.+$", re.IGNORECASE),
        re.compile(r"^_{5,}\s*$"),
    )
    _SIG_MARKERS = (
        re.compile(r"^--\s*$"),
        re.compile(r"^Sent from my (?:iPhone|iPad|Android|mobile)", re.IGNORECASE),
        re.compile(r"^Best regards,?\s*$|^Kind regards,?\s*$|^Regards,?\s*$|^Thanks,?\s*$", re.IGNORECASE),
    )

    def strip(self, body: str) -> tuple[str, str, str]:
        """Return `(clean_body, quoted_text, signature)` for an email body."""
        lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        clean_lines: list[str] = []
        quoted_lines: list[str] = []
        sig_lines: list[str] = []

        quote_started = False
        sig_started = False

        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not quote_started:
                if stripped.startswith(">"):
                    quote_started = True
                    quoted_lines.append(line)
                    continue
                if any(pat.match(stripped) for pat in self._REPLY_HEADER_PATTERNS):
                    if stripped.lower().startswith("from:") and not self._looks_like_header_block(lines[idx + 1 : idx + 4]):
                        clean_lines.append(line)
                        continue
                    quote_started = True
                    quoted_lines.append(line)
                    continue

            if quote_started:
                quoted_lines.append(line)
                continue

            if not sig_started and any(pat.match(line) or pat.match(stripped) for pat in self._SIG_MARKERS):
                if idx >= max(0, len(lines) - 12):
                    sig_started = True
                    sig_lines.append(line)
                    continue

            if sig_started:
                sig_lines.append(line)
            else:
                clean_lines.append(line)

        clean_body = self._trim_blank_edges("\n".join(clean_lines))
        quoted_text = self._trim_blank_edges("\n".join(quoted_lines))
        signature = self._trim_blank_edges("\n".join(sig_lines))
        return clean_body, quoted_text, signature

    @staticmethod
    def _looks_like_header_block(lookahead: list[str]) -> bool:
        hits = sum(
            1
            for item in lookahead
            if re.match(r"^(?:Sent|Date|To|Cc|Subject):", item.strip(), re.IGNORECASE)
        )
        return hits >= 1

    @staticmethod
    def _trim_blank_edges(text: str) -> str:
        return re.sub(r"\n{3,}", "\n\n", text).strip()


def normalize_subject(subject: str) -> str:
    """Remove leading `Re:`, `Fwd:`, and `Fw:` prefixes from an email subject."""
    cleaned = subject.strip()
    while True:
        updated = re.sub(r"^(?:re|fwd|fw)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        if updated == cleaned:
            return cleaned
        cleaned = updated.strip()


def _extract_addresses(values: list[str]) -> list[str]:
    pairs = getaddresses(values)
    return [addr for _, addr in pairs if addr]


def _extract_msg_ids(header: str) -> list[str]:
    return re.findall(r"<[^>]+>", header or "")


def _html_to_text(html: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", "", html)
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class EmailParser:
    """Parse raw RFC 5322 messages and organize them into conversation threads."""

    def __init__(self, quote_stripper: QuoteStripper | None = None) -> None:
        self._stripper = quote_stripper or QuoteStripper()

    def parse_bytes(self, raw: bytes) -> ParsedEmail:
        """Parse raw email bytes into a `ParsedEmail`."""
        msg = BytesParser(policy=policy.default).parsebytes(raw)
        return self._from_message(msg)

    def parse_text(self, raw: str) -> ParsedEmail:
        """Parse a raw RFC 5322 string into a `ParsedEmail`."""
        msg = Parser(policy=policy.default).parsestr(raw)
        return self._from_message(msg)

    def _from_message(self, msg: EmailMessage) -> ParsedEmail:
        body_text = self._extract_body(msg)
        clean_body, quoted_text, signature = self._stripper.strip(body_text)
        attachments = self._extract_attachments(msg)

        parsed_date: datetime | None = None
        if msg.get("Date"):
            try:
                parsed_date = parsedate_to_datetime(str(msg["Date"]))
            except (TypeError, ValueError):
                parsed_date = None

        senders = _extract_addresses(msg.get_all("From", []))
        refs = _extract_msg_ids(str(msg.get("References", "")))
        in_reply_to_ids = _extract_msg_ids(str(msg.get("In-Reply-To", "")))
        msg_id = str(msg.get("Message-ID", "")).strip()

        return ParsedEmail(
            message_id=msg_id,
            subject=str(msg.get("Subject", "")).strip(),
            sender=senders[0] if senders else "",
            recipients=_extract_addresses(msg.get_all("To", [])),
            cc=_extract_addresses(msg.get_all("Cc", [])),
            date=parsed_date,
            body_text=body_text,
            clean_body=clean_body,
            quoted_text=quoted_text,
            signature=signature,
            in_reply_to=in_reply_to_ids[0] if in_reply_to_ids else "",
            references=refs,
            attachments=attachments,
        )

    @staticmethod
    def _extract_body(msg: EmailMessage) -> str:
        plain_parts: list[str] = []
        html_parts: list[str] = []
        for part in msg.walk():
            if part.is_multipart() or part.get_content_disposition() == "attachment":
                continue
            ctype = part.get_content_type()
            try:
                payload = part.get_content()
            except (KeyError, LookupError, ValueError):
                continue
            if not isinstance(payload, str):
                continue
            if ctype == "text/plain":
                plain_parts.append(payload)
            elif ctype == "text/html":
                html_parts.append(payload)
        if plain_parts:
            return "\n".join(plain_parts).strip()
        if html_parts:
            return _html_to_text("\n".join(html_parts))
        return ""

    @staticmethod
    def _extract_attachments(msg: EmailMessage) -> list[AttachmentInfo]:
        items: list[AttachmentInfo] = []
        for part in msg.walk():
            if part.get_content_disposition() != "attachment":
                continue
            payload = part.get_payload(decode=True) or b""
            items.append(
                AttachmentInfo(
                    filename=part.get_filename() or "unnamed",
                    content_type=part.get_content_type(),
                    size_bytes=len(payload),
                )
            )
        return items

    def group_threads(self, emails: list[ParsedEmail]) -> list[EmailThread]:
        """Group related emails into threads using headers with subject fallback."""
        parent: dict[str, str] = {}

        def find(node: str) -> str:
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        subject_anchor: dict[str, str] = {}
        keys: list[str] = []

        for idx, email_obj in enumerate(emails):
            key = email_obj.message_id or f"__anon_{idx}"
            keys.append(key)
            find(key)
            if email_obj.in_reply_to:
                union(key, email_obj.in_reply_to)
            for ref in email_obj.references:
                union(key, ref)
            norm_subj = normalize_subject(email_obj.subject).lower()
            if norm_subj:
                if norm_subj in subject_anchor:
                    union(key, subject_anchor[norm_subj])
                else:
                    subject_anchor[norm_subj] = key

        buckets: dict[str, list[ParsedEmail]] = {}
        for key, email_obj in zip(keys, emails):
            root = find(key)
            buckets.setdefault(root, []).append(email_obj)

        threads: list[EmailThread] = []
        for root, msgs in buckets.items():
            ordered = sorted(msgs, key=lambda m: (m.date is None, m.date or datetime.min))
            participants: list[str] = []
            seen: set[str] = set()
            for m in ordered:
                for addr in [m.sender, *m.recipients, *m.cc]:
                    if addr and addr not in seen:
                        seen.add(addr)
                        participants.append(addr)
            threads.append(
                EmailThread(
                    thread_id=root,
                    subject=normalize_subject(ordered[0].subject),
                    messages=ordered,
                    participants=participants,
                )
            )
        return threads
