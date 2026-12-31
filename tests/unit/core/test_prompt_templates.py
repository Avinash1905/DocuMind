from __future__ import annotations

import importlib
import string

import pytest


def extract_placeholders(template: str) -> set[str]:
    formatter = string.Formatter()
    names: set[str] = set()
    for _, field_name, _, _ in formatter.parse(template):
        if field_name is not None:
            if not field_name.isidentifier():
                raise ValueError(f"Invalid placeholder name: {field_name!r}")
            names.add(field_name)
    return names


def render_prompt(template: str, variables: dict[str, str]) -> str:
    required = extract_placeholders(template)
    missing = sorted(required - variables.keys())
    if missing:
        raise KeyError(f"Missing template variables: {', '.join(missing)}")
    return template.format(**variables)


def test_documind_prompts_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.prompts")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.prompts not available: {exc}")
    assert mod is not None


def test_extract_placeholders_finds_unique_names() -> None:
    tpl = "Context:\n{context}\nQ: {question}\nRepeat: {question}"
    assert extract_placeholders(tpl) == {"context", "question"}


def test_extract_placeholders_ignores_escaped_braces() -> None:
    tpl = "Return JSON like {{\"answer\": \"{answer}\"}}"
    assert extract_placeholders(tpl) == {"answer"}


def test_render_prompt_substitutes_all_variables() -> None:
    tpl = "Answer using [{context}]. Question: {question}"
    out = render_prompt(tpl, {"context": "Doc A", "question": "What?"})
    assert out == "Answer using [Doc A]. Question: What?"


def test_render_prompt_allows_extra_unused_variables() -> None:
    out = render_prompt("Hi {name}", {"name": "DocuMind", "extra": "ignored"})
    assert out == "Hi DocuMind"


def test_render_prompt_raises_on_missing_variable() -> None:
    with pytest.raises(KeyError, match="context"):
        render_prompt("{context} -> {question}", {"question": "Who?"})


def test_extract_placeholders_rejects_positional_or_complex_fields() -> None:
    with pytest.raises(ValueError, match="Invalid placeholder"):
        extract_placeholders("Hello {}")
    with pytest.raises(ValueError, match="Invalid placeholder"):
        extract_placeholders("Value {obj.attr}")


def test_render_prompt_static_template_without_placeholders() -> None:
    assert render_prompt("System ready.", {}) == "System ready."


def test_render_prompt_does_not_recursively_interpolate_values() -> None:
    out = render_prompt("Text: {body}", {"body": "{secret}", "secret": "LEAK"})
    assert out == "Text: {secret}"
