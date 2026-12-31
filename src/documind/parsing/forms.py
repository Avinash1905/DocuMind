"""Key-value and checkbox form field extractor for structured text."""

from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass(slots=True)
class FormField:
    """Single extracted key-value pair from a form document."""

    key: str
    normalized_key: str
    value: str
    line_number: int
    confidence: float = 0.9
    pattern: str = "colon"


@dataclass(slots=True)
class CheckboxField:
    """Extracted boolean checkbox option."""

    label: str
    checked: bool
    line_number: int


@dataclass(slots=True)
class ExtractedForm:
    """Aggregated result of extracting fields and checkboxes from a form."""

    fields: list[FormField] = field(default_factory=list)
    checkboxes: list[CheckboxField] = field(default_factory=list)
    unmatched_lines: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, str]:
        """Return fields keyed by their normalized snake_case names."""
        result: dict[str, str] = {}
        for f in self.fields:
            if f.normalized_key not in result or not result[f.normalized_key]:
                result[f.normalized_key] = f.value
        return result

    def get(self, key: str, default: str = "") -> str:
        """Look up a field by raw or normalized key name."""
        target = normalize_field_key(key)
        for f in self.fields:
            if f.normalized_key == target:
                return f.value
        return default


def normalize_field_key(raw_key: str) -> str:
    """Convert a form label into a canonical snake_case key."""
    cleaned = raw_key.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    return cleaned.strip("_")


class FormExtractor:
    """Extract key-value pairs, multi-line fields, and checkboxes from text."""

    _CHECKBOX_RE = re.compile(r"^\s*(?:(\[[ xX✓✔]\])|([☑☒☐]))\s*(.+?)\s*$")
    _INLINE_CHECKBOX_RE = re.compile(r"(?:(\[[ xX✓✔]\])|([☑☒☐]))\s*([^\[☑☒☐]+)")
    _DOTTED_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 /()#&-]{1,55}?)\s*[._]{3,}\s*(.+?)\s*$")
    _TAB_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 /()#&-]{1,55}?)(?:\t+|\s{3,})(.+?)\s*$")
    _KV_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 /()#&-]{1,55}?)\s*[:=]\s*(.*?)\s*$")

    def __init__(self, *, allow_multiline: bool = True, max_key_words: int = 7) -> None:
        self.allow_multiline = allow_multiline
        self.max_key_words = max_key_words

    def extract(self, text: str) -> ExtractedForm:
        """Extract all form fields and checkboxes from `text`."""
        fields: list[FormField] = []
        checkboxes: list[CheckboxField] = []
        unmatched: list[str] = []

        lines = text.replace("\r\n", "\n").splitlines()
        last_field: FormField | None = None

        for idx, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                last_field = None
                continue

            # Inline or leading checkboxes.
            cb_hits = self._extract_checkboxes(stripped, idx)
            if cb_hits:
                checkboxes.extend(cb_hits)
                last_field = None
                continue

            matched = self._match_kv_line(stripped, idx)
            if matched is not None:
                fields.append(matched)
                last_field = matched
                continue

            if (
                self.allow_multiline
                and last_field is not None
                and (raw_line.startswith(("  ", "\t")) or not last_field.value)
            ):
                if last_field.value:
                    last_field.value = f"{last_field.value} {stripped}"
                else:
                    last_field.value = stripped
                continue

            unmatched.append(stripped)
            last_field = None

        return ExtractedForm(fields=fields, checkboxes=checkboxes, unmatched_lines=unmatched)

    def extract_typed(self, text: str) -> dict[str, object]:
        """Extract fields and coerce common booleans, integers, and floats."""
        form = self.extract(text)
        typed: dict[str, object] = {}
        for key, value in form.as_dict().items():
            typed[key] = self._coerce_value(value)
        for cb in form.checkboxes:
            typed[normalize_field_key(cb.label)] = cb.checked
        return typed

    def _match_kv_line(self, line: str, line_number: int) -> FormField | None:
        for pattern_name, regex, confidence in (
            ("dotted", self._DOTTED_RE, 0.92),
            ("colon", self._KV_RE, 0.95),
            ("tab", self._TAB_RE, 0.78),
        ):
            match = regex.match(line)
            if not match:
                continue
            key, val = match.group(1).strip(), match.group(2).strip()
            if not self._is_valid_key(key):
                continue
            # Avoid misclassifying URLs like "https://..."
            if pattern_name == "colon" and key.lower() in {"http", "https", "ftp"}:
                continue
            norm = normalize_field_key(key)
            if not norm:
                continue
            return FormField(
                key=key,
                normalized_key=norm,
                value=val,
                line_number=line_number,
                confidence=confidence,
                pattern=pattern_name,
            )
        return None

    def _is_valid_key(self, key: str) -> bool:
        words = key.split()
        if not words or len(words) > self.max_key_words:
            return False
        if len(key) < 2:
            return False
        return True

    def _extract_checkboxes(self, line: str, line_number: int) -> list[CheckboxField]:
        single = self._CHECKBOX_RE.match(line)
        if single:
            marker = single.group(1) or single.group(2) or ""
            checked = marker in {"[x]", "[X]", "[✓]", "[✔]", "☑", "☒"}
            return [CheckboxField(label=single.group(3).strip(), checked=checked, line_number=line_number)]
        if line.count("[") >= 2 or any(ch in line for ch in ("☑", "☒", "☐")):
            items: list[CheckboxField] = []
            for m in self._INLINE_CHECKBOX_RE.finditer(line):
                marker = m.group(1) or m.group(2) or ""
                label = m.group(3).strip(" ,;|")
                if label:
                    checked = marker in {"[x]", "[X]", "[✓]", "[✔]", "☑", "☒"}
                    items.append(CheckboxField(label=label, checked=checked, line_number=line_number))
            return items
        return []

    @staticmethod
    def _coerce_value(value: str) -> object:
        low = value.strip().lower()
        if low in {"yes", "true", "checked"}:
            return True
        if low in {"no", "false", "unchecked"}:
            return False
        if re.fullmatch(r"[+-]?\d+", value.strip()):
            return int(value.strip())
        if re.fullmatch(r"[+-]?\d+\.\d+", value.strip()):
            return float(value.strip())
        return value.strip()
