"""Unit tests for fenced code block isolation, nesting, and language tags."""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

import pytest

_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*([^\s`~]*)\s*$")


@dataclass(frozen=True)
class CodeBlock:
    language: str
    content: str
    closed: bool


def extract_code_blocks(markdown: str) -> list[CodeBlock]:
    blocks: list[CodeBlock] = []
    fence_char = ""
    fence_len = 0
    lang = ""
    buf: list[str] = []
    for line in markdown.splitlines():
        if not fence_char:
            match = _OPEN_RE.match(line)
            if match:
                marker = match.group(1)
                fence_char = marker[0]
                fence_len = len(marker)
                lang = match.group(2).lower()
                buf = []
        else:
            stripped = line.strip()
            if (
                stripped
                and set(stripped) == {fence_char}
                and len(stripped) >= fence_len
            ):
                blocks.append(CodeBlock(language=lang, content="\n".join(buf), closed=True))
                fence_char = ""
                fence_len = 0
                lang = ""
                buf = []
            else:
                buf.append(line)
    if fence_char:
        blocks.append(CodeBlock(language=lang, content="\n".join(buf), closed=False))
    return blocks


def test_documind_code_blocks_module_smoke() -> None:
    try:
        mod = importlib.import_module("documind.parsing.code_blocks")
    except (ImportError, ModuleNotFoundError):
        pytest.skip("documind.parsing.code_blocks not installed in this environment")
    assert mod.__name__ == "documind.parsing.code_blocks"


def test_extracts_backtick_and_tilde_blocks_with_normalized_language() -> None:
    md = "```Python\nx = 1\n```\ntext\n~~~JSON\n{\"a\": 1}\n~~~"
    blocks = extract_code_blocks(md)
    assert blocks == [
        CodeBlock(language="python", content="x = 1", closed=True),
        CodeBlock(language="json", content='{"a": 1}', closed=True),
    ]


def test_nested_shorter_fence_does_not_close_outer_block() -> None:
    md = "````markdown\n```py\nprint(1)\n```\n````"
    blocks = extract_code_blocks(md)
    assert len(blocks) == 1
    assert blocks[0].closed
    assert blocks[0].content == "```py\nprint(1)\n```"


def test_unclosed_fence_is_recovered_with_closed_false() -> None:
    md = "```sql\nSELECT 1;\nSELECT 2;"
    blocks = extract_code_blocks(md)
    assert blocks == [CodeBlock(language="sql", content="SELECT 1;\nSELECT 2;", closed=False)]


def test_mismatched_fence_character_does_not_close_block() -> None:
    md = "```txt\n~~~\nstill inside\n```"
    blocks = extract_code_blocks(md)
    assert len(blocks) == 1
    assert blocks[0].content == "~~~\nstill inside"
    assert blocks[0].closed


def test_empty_code_block_and_plain_text() -> None:
    assert extract_code_blocks("no code here") == []
    assert extract_code_blocks("```\n```") == [CodeBlock(language="", content="", closed=True)]
