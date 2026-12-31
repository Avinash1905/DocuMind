"""Structured parser for HTML, XML, and Markdown documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
import re
from typing import Any
import xml.etree.ElementTree as ET


@dataclass(slots=True)
class MarkupNode:
    """Single element or block extracted from a markup document."""

    kind: str
    text: str = ""
    level: int = 0
    attributes: dict[str, str] = field(default_factory=dict)
    children: list[MarkupNode] = field(default_factory=list)


@dataclass(slots=True)
class ParsedMarkup:
    """Normalized representation of a parsed HTML, XML, or Markdown document."""

    source_format: str
    title: str
    plain_text: str
    headings: list[tuple[int, str]] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)
    code_blocks: list[tuple[str, str]] = field(default_factory=list)
    nodes: list[MarkupNode] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class _StructuredHTMLParser(HTMLParser):
    """Internal HTMLParser accumulating headings, links, blocks, and text."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript"})
    _BLOCK_TAGS = frozenset({"p", "div", "li", "blockquote", "pre", "tr", "section", "article"})
    _HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.in_title = False
        self.current_heading: int | None = None
        self.current_link: str | None = None
        self.in_pre = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.buf: list[str] = []
        self.link_buf: list[str] = []
        self.headings: list[tuple[int, str]] = []
        self.links: list[tuple[str, str]] = []
        self.code_blocks: list[tuple[str, str]] = []
        self.nodes: list[MarkupNode] = []
        self.metadata: dict[str, Any] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag in self._SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "title":
            self.in_title = True
        elif tag == "meta":
            name = attr_map.get("name") or attr_map.get("property")
            content = attr_map.get("content", "")
            if name and content:
                self.metadata[name] = content
        elif tag in self._HEADING_TAGS:
            self.current_heading = int(tag[1])
            self.buf.clear()
        elif tag == "a" and "href" in attr_map:
            self.current_link = attr_map["href"]
            self.link_buf.clear()
        elif tag == "pre":
            self.in_pre = True
            self.buf.clear()
        elif tag in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag == "title":
            self.in_title = False
        elif tag in self._HEADING_TAGS and self.current_heading is not None:
            text = _collapse_ws("".join(self.buf))
            if text:
                self.headings.append((self.current_heading, text))
                self.nodes.append(MarkupNode(kind="heading", text=text, level=self.current_heading))
            self.current_heading = None
            self.buf.clear()
            self.text_parts.append("\n")
        elif tag == "a" and self.current_link is not None:
            label = _collapse_ws("".join(self.link_buf))
            self.links.append((label, self.current_link))
            self.current_link = None
            self.link_buf.clear()
        elif tag == "pre" and self.in_pre:
            code = "".join(self.buf).strip("\n")
            if code:
                self.code_blocks.append(("", code))
                self.nodes.append(MarkupNode(kind="code", text=code))
            self.in_pre = False
            self.buf.clear()
            self.text_parts.append("\n")
        elif tag in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if self.in_title:
            self.title_parts.append(data)
        if self.current_heading is not None or self.in_pre:
            self.buf.append(data)
        if self.current_link is not None:
            self.link_buf.append(data)
        self.text_parts.append(data)


def _collapse_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _strip_namespace(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


class MarkupParser:
    """Parse HTML, XML, and Markdown strings into structured `ParsedMarkup` objects."""

    _MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")
    _MD_FENCE = re.compile(r"^```([a-zA-Z0-9_+-]*)\s*$")
    _MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
    _MD_LIST = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+(.*)$")
    _MD_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

    def detect_format(self, content: str, hint: str | None = None) -> str:
        """Infer document format from an optional extension/mime hint or content."""
        if hint:
            lowered = hint.lower().lstrip(".")
            if lowered in {"html", "htm", "text/html"}:
                return "html"
            if lowered in {"xml", "application/xml", "text/xml"}:
                return "xml"
            if lowered in {"md", "markdown", "text/markdown"}:
                return "markdown"
        stripped = content.lstrip()
        if stripped.startswith("<?xml"):
            return "xml"
        if re.match(r"^(?:<!doctype\s+html|<html\b|<head\b|<body\b)", stripped, re.IGNORECASE):
            return "html"
        if stripped.startswith("<") and stripped.endswith(">"):
            return "xml"
        return "markdown"

    def parse(self, content: str, source_format: str | None = None) -> ParsedMarkup:
        """Parse `content` according to its detected or explicit markup format."""
        fmt = self.detect_format(content, source_format)
        if fmt == "html":
            return self.parse_html(content)
        if fmt == "xml":
            return self.parse_xml(content)
        return self.parse_markdown(content)

    def parse_html(self, content: str) -> ParsedMarkup:
        """Extract headings, links, metadata, code blocks, and clean text from HTML."""
        parser = _StructuredHTMLParser()
        parser.feed(content)
        parser.close()
        raw_text = "".join(parser.text_parts)
        lines = [_collapse_ws(line) for line in raw_text.splitlines()]
        plain = "\n".join(line for line in lines if line)
        title = _collapse_ws("".join(parser.title_parts))
        if not title and parser.headings:
            title = parser.headings[0][1]
        return ParsedMarkup(
            source_format="html",
            title=title,
            plain_text=plain,
            headings=parser.headings,
            links=parser.links,
            code_blocks=parser.code_blocks,
            nodes=parser.nodes,
            metadata=parser.metadata,
        )

    def parse_xml(self, content: str) -> ParsedMarkup:
        """Convert an XML document into a `MarkupNode` tree with flattened text."""
        root = ET.fromstring(content)
        text_chunks: list[str] = []

        def build(elem: ET.Element, depth: int) -> MarkupNode:
            tag = _strip_namespace(elem.tag)
            text = _collapse_ws(elem.text or "")
            if text:
                text_chunks.append(text)
            children = [build(child, depth + 1) for child in elem]
            if elem.tail and elem.tail.strip():
                text_chunks.append(_collapse_ws(elem.tail))
            return MarkupNode(
                kind=tag,
                text=text,
                level=depth,
                attributes={_strip_namespace(k): v for k, v in elem.attrib.items()},
                children=children,
            )

        tree = build(root, 0)
        return ParsedMarkup(
            source_format="xml",
            title=tree.attributes.get("title", tree.kind),
            plain_text="\n".join(text_chunks),
            nodes=[tree],
            metadata={"root_tag": tree.kind, "attributes": dict(tree.attributes)},
        )

    def parse_markdown(self, content: str) -> ParsedMarkup:
        """Parse Markdown frontmatter, headings, fenced code blocks, lists, and links."""
        metadata: dict[str, Any] = {}
        body = content
        fm_match = self._MD_FRONTMATTER.match(content)
        if fm_match:
            for line in fm_match.group(1).splitlines():
                if ":" in line:
                    key, val = line.split(":", 1)
                    metadata[key.strip()] = val.strip().strip("\"'")
            body = content[fm_match.end():]

        headings: list[tuple[int, str]] = []
        links: list[tuple[str, str]] = []
        code_blocks: list[tuple[str, str]] = []
        nodes: list[MarkupNode] = []
        plain_lines: list[str] = []
        in_fence = False
        fence_lang = ""
        fence_lines: list[str] = []

        for raw_line in body.splitlines():
            fence_match = self._MD_FENCE.match(raw_line)
            if fence_match:
                if not in_fence:
                    in_fence = True
                    fence_lang = fence_match.group(1)
                    fence_lines = []
                else:
                    code = "\n".join(fence_lines)
                    code_blocks.append((fence_lang, code))
                    nodes.append(MarkupNode(kind="code", text=code, attributes={"lang": fence_lang}))
                    in_fence = False
                continue
            if in_fence:
                fence_lines.append(raw_line)
                continue

            for label, target in self._MD_LINK.findall(raw_line):
                links.append((label, target))
            cleaned_line = self._MD_LINK.sub(r"\1", raw_line)

            heading_match = self._MD_HEADING.match(cleaned_line)
            if heading_match:
                level = len(heading_match.group(1))
                text = heading_match.group(2).strip()
                headings.append((level, text))
                nodes.append(MarkupNode(kind="heading", text=text, level=level))
                plain_lines.append(text)
                continue

            list_match = self._MD_LIST.match(cleaned_line)
            if list_match:
                item = list_match.group(1).strip()
                nodes.append(MarkupNode(kind="list_item", text=item))
                plain_lines.append(item)
                continue

            stripped = cleaned_line.strip()
            if stripped:
                nodes.append(MarkupNode(kind="paragraph", text=stripped))
                plain_lines.append(stripped)

        title = str(metadata.get("title", "")) or (headings[0][1] if headings else "")
        return ParsedMarkup(
            source_format="markdown",
            title=title,
            plain_text="\n".join(plain_lines),
            headings=headings,
            links=links,
            code_blocks=code_blocks,
            nodes=nodes,
            metadata=metadata,
        )
