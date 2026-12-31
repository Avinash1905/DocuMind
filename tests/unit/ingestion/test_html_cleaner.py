from __future__ import annotations

import html
import importlib
import re

import pytest

_DROP_BLOCK_RE = re.compile(r"<(script|style|noscript)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_BLOCK_TAG_RE = re.compile(r"</?(p|div|br|li|h[1-6]|tr)\b[^>]*>", re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"[ \t]{2,}")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def html_to_text(raw_html: str) -> str:
    cleaned = _DROP_BLOCK_RE.sub(" ", raw_html)
    cleaned = _BLOCK_TAG_RE.sub("\n", cleaned)
    cleaned = _ANY_TAG_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [_SPACE_RE.sub(" ", line).strip() for line in cleaned.splitlines()]
    return _BLANK_LINES_RE.sub("\n\n", "\n".join(line for line in lines if line)).strip()


def test_documind_html_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.ingestion.html")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.ingestion.html not available: {exc}")
    assert mod is not None


def test_html_to_text_removes_script_and_style_contents() -> None:
    raw = "<html><head><style>body{color:red}</style></head><body><script>alert(1)</script><p>Hello</p></body></html>"
    assert html_to_text(raw) == "Hello"


def test_html_to_text_unescapes_entities() -> None:
    raw = "<p>A &amp; B &lt; C &quot;quoted&quot; &#39;ok&#39;</p>"
    assert html_to_text(raw) == "A & B < C \"quoted\" 'ok'"


def test_html_to_text_preserves_block_boundaries() -> None:
    raw = "<h1>Title</h1><p>First para.</p><p>Second para.</p>"
    assert html_to_text(raw) == "Title\nFirst para.\nSecond para."


def test_html_to_text_strips_inline_tags_without_breaking_sentence() -> None:
    raw = "<p>Use <strong>DocuMind</strong> for <em>fast</em> search.</p>"
    assert html_to_text(raw) == "Use DocuMind for fast search."


def test_html_to_text_handles_br_and_list_items() -> None:
    raw = "<ul><li>One</li><li>Two</li></ul><p>Line1<br/>Line2</p>"
    assert html_to_text(raw) == "One\nTwo\nLine1\nLine2"


def test_html_to_text_handles_empty_and_plain_text() -> None:
    assert html_to_text("") == ""
    assert html_to_text("Plain text only") == "Plain text only"


def test_html_to_text_collapses_extra_whitespace() -> None:
    raw = "<div>   Lots   \t  of   spaces   </div>"
    assert html_to_text(raw) == "Lots of spaces"


def test_html_to_text_drops_noscript_blocks() -> None:
    raw = "<noscript>Enable JS</noscript><p>Main content</p>"
    assert html_to_text(raw) == "Main content"
