"""Invoice and receipt parser with line-item extraction and total reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re


@dataclass(slots=True)
class LineItem:
    """Single billed line item on an invoice or receipt."""

    description: str
    quantity: Decimal
    unit_price: Decimal
    amount: Decimal


@dataclass(slots=True)
class ParsedInvoice:
    """Structured invoice or receipt extracted from OCR/plain text."""

    vendor: str = ""
    invoice_number: str = ""
    invoice_date: str = ""
    due_date: str = ""
    currency: str = "USD"
    subtotal: Decimal | None = None
    tax: Decimal | None = None
    total: Decimal | None = None
    line_items: list[LineItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def computed_subtotal(self) -> Decimal:
        """Sum of extracted line item amounts."""
        return sum((item.amount for item in self.line_items), Decimal("0"))

    def is_balanced(self, tolerance: Decimal = Decimal("0.02")) -> bool:
        """Check whether extracted totals reconcile within `tolerance`."""
        if self.total is None:
            return False
        base = self.subtotal if self.subtotal is not None else (
            self.computed_subtotal if self.line_items else None
        )
        if base is None:
            return False
        tax_amt = self.tax or Decimal("0")
        return abs((base + tax_amt) - self.total) <= tolerance


_MONEY_PATTERN = r"[$€£¥]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})|\d+(?:\.\d{2})?)"
_CURRENCY_MAP = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}


def _to_decimal(raw: str | None) -> Decimal | None:
    if not raw:
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", raw.replace(",", ""))
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


class InvoiceExtractor:
    """Extract metadata, line items, and totals from invoice or receipt text."""

    _INVOICE_NO_RE = re.compile(
        r"\b(?:invoice|inv|receipt|order)\s*(?:#|no\.?|number)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9\-/]{2,})",
        re.IGNORECASE,
    )
    _DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b")
    _SUBTOTAL_RE = re.compile(rf"\bsub\s*-?\s*total\s*[:=]?\s*{_MONEY_PATTERN}", re.IGNORECASE)
    _TAX_RE = re.compile(rf"\b(?:sales\s*)?(?:tax|vat|gst)\b(?:\s*\([^)]*\))?\s*[:=]?\s*{_MONEY_PATTERN}", re.IGNORECASE)
    _TOTAL_RE = re.compile(
        rf"\b(?:grand\s+total|amount\s+due|balance\s+due|total\s+due|total)\s*[:=]?\s*{_MONEY_PATTERN}",
        re.IGNORECASE,
    )
    _QTY_LINE_RE = re.compile(
        r"^(?P<desc>.+?)\s+(?P<qty>\d+(?:\.\d+)?)\s+[xX*@]?\s*[$€£¥]?(?P<unit>\d[\d,]*\.\d{2})\s+[$€£¥]?(?P<amt>\d[\d,]*\.\d{2})$"
    )
    _SIMPLE_LINE_RE = re.compile(
        r"^(?P<desc>[A-Za-z0-9][A-Za-z0-9 .,'&()/+#-]{2,}?)\s{2,}[$€£¥]?(?P<amt>\d[\d,]*\.\d{2})$"
    )
    _SKIP_LINE_KEYWORDS = (
        "subtotal",
        "sub-total",
        "tax",
        "vat",
        "gst",
        "total",
        "amount due",
        "balance due",
        "discount",
    )

    def extract(self, text: str) -> ParsedInvoice:
        """Parse an invoice or receipt string into a `ParsedInvoice`."""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        invoice = ParsedInvoice()
        if not lines:
            invoice.warnings.append("empty_document")
            return invoice

        invoice.vendor = self._extract_vendor(lines)
        invoice.currency = self._detect_currency(text)
        invoice.invoice_number = self._extract_invoice_number(text)
        invoice.invoice_date, invoice.due_date = self._extract_dates(lines)

        invoice.subtotal = self._find_amount(self._SUBTOTAL_RE, text)
        invoice.tax = self._find_amount(self._TAX_RE, text)
        invoice.total = self._find_total(lines)
        invoice.line_items = self._extract_line_items(lines)

        self._validate(invoice)
        return invoice

    def _extract_vendor(self, lines: list[str]) -> str:
        for line in lines[:4]:
            low = line.lower()
            if any(tok in low for tok in ("invoice", "receipt", "bill to", "date:", "tax id")):
                continue
            if re.search(r"[A-Za-z]{2,}", line):
                return line
        return ""

    @staticmethod
    def _detect_currency(text: str) -> str:
        code_match = re.search(r"\b(USD|EUR|GBP|CAD|AUD|JPY)\b", text)
        if code_match:
            return code_match.group(1)
        for symbol, code in _CURRENCY_MAP.items():
            if symbol in text:
                return code
        return "USD"

    def _extract_invoice_number(self, text: str) -> str:
        match = self._INVOICE_NO_RE.search(text)
        return match.group(1).strip() if match else ""

    def _extract_dates(self, lines: list[str]) -> tuple[str, str]:
        inv_date = ""
        due_date = ""
        for line in lines:
            date_match = self._DATE_RE.search(line)
            if not date_match:
                continue
            low = line.lower()
            if "due" in low and not due_date:
                due_date = date_match.group(1)
            elif not inv_date:
                inv_date = date_match.group(1)
        return inv_date, due_date

    @staticmethod
    def _find_amount(pattern: re.Pattern[str], text: str) -> Decimal | None:
        matches = list(pattern.finditer(text))
        if not matches:
            return None
        return _to_decimal(matches[-1].group(1))

    def _find_total(self, lines: list[str]) -> Decimal | None:
        for line in reversed(lines):
            if "subtotal" in line.lower() or "sub-total" in line.lower():
                continue
            match = self._TOTAL_RE.search(line)
            if match:
                return _to_decimal(match.group(1))
        return None

    def _extract_line_items(self, lines: list[str]) -> list[LineItem]:
        items: list[LineItem] = []
        for raw in lines:
            low = raw.lower()
            if any(low.startswith(k) or f" {k}:" in low for k in self._SKIP_LINE_KEYWORDS):
                continue
            qty_match = self._QTY_LINE_RE.match(raw)
            if qty_match:
                qty = _to_decimal(qty_match.group("qty")) or Decimal("1")
                unit = _to_decimal(qty_match.group("unit")) or Decimal("0")
                amt = _to_decimal(qty_match.group("amt")) or (qty * unit)
                items.append(
                    LineItem(
                        description=qty_match.group("desc").strip(" -"),
                        quantity=qty,
                        unit_price=unit,
                        amount=amt,
                    )
                )
                continue
            simple_match = self._SIMPLE_LINE_RE.match(raw)
            if simple_match:
                amt = _to_decimal(simple_match.group("amt"))
                if amt is not None:
                    items.append(
                        LineItem(
                            description=simple_match.group("desc").strip(" -"),
                            quantity=Decimal("1"),
                            unit_price=amt,
                            amount=amt,
                        )
                    )
        return items

    @staticmethod
    def _validate(invoice: ParsedInvoice) -> None:
        if invoice.total is None:
            invoice.warnings.append("missing_total")
        if not invoice.line_items:
            invoice.warnings.append("no_line_items")
        if invoice.subtotal is not None and invoice.line_items:
            if abs(invoice.computed_subtotal - invoice.subtotal) > Decimal("0.02"):
                invoice.warnings.append("subtotal_mismatch")
        if invoice.total is not None and not invoice.is_balanced():
            invoice.warnings.append("total_mismatch")
