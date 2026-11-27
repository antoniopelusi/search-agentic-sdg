"""Unit tests for the LLM-output helpers."""

import pytest

from search.creator.utils import extract_json, message_text, strip_code_fences


def test_strip_code_fences():
    assert strip_code_fences("```python\nx = 1\n```") == "x = 1"
    assert strip_code_fences("```\nx = 1\n```\n") == "x = 1"
    assert strip_code_fences("x = 1") == "x = 1"
    assert strip_code_fences("```python\nx = 1") == "x = 1"  # unterminated


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Here you go:\n```json\n[1, 2]\n```\nbye') == [1, 2]
    assert extract_json('prefix {"a": {"b": 2}} suffix') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_message_text_flattens_blocks():
    class M:
        def __init__(self):
            self.content = [{"type": "text", "text": "a"}, {"type": "tool_use"}, "b"]

    assert message_text(M()) == "ab"
