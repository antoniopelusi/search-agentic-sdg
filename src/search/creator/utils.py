import json
import re
from typing import Any


def merge_string(a: str, b: str) -> str:
    return a + "\n\n" + b


def merge_dict(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    return {**a, **b}


def merge_list(a: list[Any], b: list[Any]) -> list[Any]:
    return a + b


_FENCE_RE = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", re.DOTALL)


def strip_code_fences(text: str) -> str:
    """
    Remove markdown code fences that LLMs add despite being told not to.

    If the text *starts* with a fence the first fenced block is returned;
    otherwise the text is returned unchanged (stripped).
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        match = _FENCE_RE.match(stripped)
        if match:
            return match.group(1).strip()
        # Unterminated fence: drop the opening line only.
        return stripped.split("\n", 1)[1].strip() if "\n" in stripped else ""
    return stripped


def extract_json(text: str) -> Any:
    """
    Extract the first parsable JSON object or array from an LLM response.

    Tries fenced blocks first, then the whole text, then the outermost
    ``{...}`` / ``[...]`` span.  Raises ``ValueError`` if nothing parses.
    """
    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)]
    candidates.append(text)
    for candidate in candidates:
        candidate = candidate.strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        for opener, closer in (("{", "}"), ("[", "]")):
            start, end = candidate.find(opener), candidate.rfind(closer)
            if start != -1 and end > start:
                try:
                    return json.loads(candidate[start : end + 1])
                except json.JSONDecodeError:
                    continue
    raise ValueError("No JSON found in text")


def message_text(message: Any) -> str:
    """Return the plain text of a LangChain message, flattening content blocks."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)
