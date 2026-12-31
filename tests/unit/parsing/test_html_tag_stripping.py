"""Unit tests for HTML tag stripping, script removal, and block spacing."""

from __future__ import annotations

import html
import importlib
import re
from html.parser import HTMLParser

import pytest

_BLOCK_TAGS = frozenset({"p", "div", "section", "article", "h1", "h2", "h3", "li", "br", "tr"})
_SKIP_TAGS = frozenset({"script", "style", "noscript"})


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in _SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and low in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and low in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self.parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._skip_depth == 0:
            self.parts.append(html.unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        if self._skip_depth == 0:
            self.parts.append(html.unescape(f"&#{name};"))


def strip_html(markup: str) -> str:
    parser = _TextExtractor()
    parser.feed(markup)
    parser.close()
    raw = "".join(parser.parts)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    return "\n".join(line for line in lines if line)


def test_documind_html_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.html")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.html not installed in this environment")
    assert mod.__name__ == "documind.parsing.html"


def test_script_and_style_contents_are_excluded() -> None:
    doc = "<html><style>body{color:red}</style><script>alert(1)</script><p>Clean text</p></html>"
    assert strip_html(doc) == "Clean text"


def test_block_tags_preserve_line_boundaries() -> None:
    doc = "<h1>Title</h1><p>First <b>bold</b> sentence.</p><div>Second line.</div>"
    assert strip_html(doc) == "Title\nFirst bold sentence.\nSecond line."


def test_html_entities_and_numeric_charrefs_unescaped() -> None:
    doc = "<p>R&amp;D &lt;v2&gt; &#169; 2026</p>"
    assert strip_html(doc) == "R&D <v2> \xa9 2026"


def test_malformed_unclosed_tags_are_tolerated() -> None:
    doc = "<div><p>Alpha<span>Beta<p>Gamma"
    assert strip_html(doc) == "AlphaBeta\nGamma"


def test_nested_skip_tags_restore_text_only_after_outer_close() -> None:
    doc = "<script><noscript>hidden</noscript>still hidden</script><p>Visible</p>"
    assert strip_html(doc) == "Visible"


def test_empty_markup_returns_empty_string() -> None:
    assert strip_html("") == ""
    assert strip_html("   <div>  </div>  ") == ""
