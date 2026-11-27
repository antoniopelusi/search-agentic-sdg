"""
Answer providers that replace the human in the Explorer's question loop.

Levels used in E4: *none* (skip every question), *scripted* (keyword -> answer table) and *oracle* (an LLM that may
read the dataset's documentation).  A real expert is the same callable with ``input()``.  The question *budget* is
enforced by ``ExplorerConfig.max_questions``, which bounds auto- and human-answered questions together.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from search.creator.utils import message_text

logger = logging.getLogger(__name__)

Provider = Callable[[dict[str, Any]], str | None]


def none_provider(payload: dict[str, Any]) -> str | None:
    """Skip every question (the 'no human feedback' condition)."""
    return None


def scripted_provider(path: Path) -> Provider:
    """
    Answer from a JSON list ``[{"keywords": ["icd", "code"], "answer": "..."}]``.

    The first entry whose keywords **all** occur in the (lower-cased) question wins; otherwise the question is skipped.
    """
    entries = json.loads(path.read_text(encoding="utf-8"))

    def provide(payload: dict[str, Any]) -> str | None:
        text = str(payload.get("text", "")).lower()
        for entry in entries:
            if all(str(k).lower() in text for k in entry.get("keywords", [])):
                return str(entry["answer"])
        return None

    return provide


def oracle_provider(llm: Any, documentation: str, max_chars: int = 12000) -> Provider:
    """
    LLM oracle answering from ``documentation`` only (a reproducible proxy for a domain expert).

    The oracle is told to say ``UNKNOWN`` rather than guess, which is mapped to a skipped question.
    """
    system = SystemMessage(
        content=(
            "You are a domain expert answering questions about a dataset. Answer concisely (at most 5 sentences) using ONLY the "
            "documentation below. If the documentation does not contain the answer, reply exactly UNKNOWN.\n\nDOCUMENTATION:\n" + documentation[:max_chars]
        )
    )

    def provide(payload: dict[str, Any]) -> str | None:
        reply = message_text(llm.invoke([system, HumanMessage(content=str(payload.get("text", "")))])).strip()
        return None if not reply or reply.upper().startswith("UNKNOWN") else reply

    return provide


def build_provider(mode: str, *, dataset_id: str, notes: str, oracle_llm: Any | None, answers_dir: Path) -> Provider:
    """Resolve ``none|scripted|oracle`` for a dataset; falls back to ``none`` (with a warning) if the inputs are missing."""
    if mode == "scripted":
        path = answers_dir / f"{dataset_id}.json"
        if path.exists():
            return scripted_provider(path)
        logger.warning("No scripted answers for %s (%s); questions will be skipped", dataset_id, path)
    elif mode == "oracle":
        if notes.strip() and oracle_llm is not None:
            return oracle_provider(oracle_llm, notes)
        logger.warning("No documentation for %s; oracle unavailable, questions will be skipped", dataset_id)
    return none_provider
