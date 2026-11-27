"""
Lightweight run instrumentation used by the experiment harness.

``RunRecorder`` collects, for one pipeline run:

* LLM calls, token usage and wall time per call (via LangChain callbacks),
* every tool call with its arguments (and in particular every ``search_web`` query),
* coarse per-node wall times.

It is deliberately dependency-free and JSON-serialisable so it can be stored
next to every experiment result and later audited (experiment E6).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class RunRecorder(BaseCallbackHandler):
    """Callback handler that records LLM usage and tool calls."""

    raise_error = False

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._llm_start: dict[UUID, float] = {}
        self.llm_calls: list[dict[str, Any]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.node_times: dict[str, float] = {}
        self.started = time.perf_counter()
        self._current_node = "?"

    # ------------------------------------------------------------------ nodes
    @contextmanager
    def node(self, name: str) -> Iterator[None]:
        """Context manager attributing LLM/tool activity and wall time to ``name``."""
        previous, self._current_node = self._current_node, name
        t0 = time.perf_counter()
        try:
            yield
        finally:
            with self._lock:
                self.node_times[name] = self.node_times.get(name, 0.0) + time.perf_counter() - t0
            self._current_node = previous

    # -------------------------------------------------------------- callbacks
    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[Any]], *, run_id: UUID, **kwargs: Any) -> None:
        self._llm_start[run_id] = time.perf_counter()

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *, run_id: UUID, **kwargs: Any) -> None:
        self._llm_start[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        elapsed = time.perf_counter() - self._llm_start.pop(run_id, time.perf_counter())
        prompt_tokens = completion_tokens = 0
        usage = (response.llm_output or {}).get("token_usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        if not (prompt_tokens or completion_tokens):
            for generations in response.generations:
                for generation in generations:
                    meta = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                    prompt_tokens += int(meta.get("input_tokens", 0) or 0)
                    completion_tokens += int(meta.get("output_tokens", 0) or 0)
        with self._lock:
            self.llm_calls.append({"node": self._current_node, "seconds": elapsed, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens})

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._llm_start.pop(run_id, None)

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, inputs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        with self._lock:
            self.tool_calls.append({"node": self._current_node, "tool": serialized.get("name", "?"), "input": inputs if inputs is not None else input_str})

    # ---------------------------------------------------------------- summary
    @property
    def search_queries(self) -> list[str]:
        """All queries sent to ``search_web``."""
        out = []
        for call in self.tool_calls:
            if call["tool"] == "search_web":
                payload = call["input"]
                out.append(str(payload.get("query", "")) if isinstance(payload, dict) else str(payload))
        return out

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary."""
        return {
            "wall_seconds": time.perf_counter() - self.started,
            "llm_calls": len(self.llm_calls),
            "prompt_tokens": sum(c["prompt_tokens"] for c in self.llm_calls),
            "completion_tokens": sum(c["completion_tokens"] for c in self.llm_calls),
            "llm_seconds": sum(c["seconds"] for c in self.llm_calls),
            "node_times": dict(self.node_times),
            "tool_calls": [{"node": c["node"], "tool": c["tool"], "input": _jsonable(c["input"])} for c in self.tool_calls],
            "search_queries": self.search_queries,
            "calls_by_node": _group_calls(self.llm_calls),
        }


def _group_calls(calls: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, float]] = {}
    for call in calls:
        bucket = grouped.setdefault(call["node"], {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0})
        bucket["calls"] += 1
        bucket["prompt_tokens"] += call["prompt_tokens"]
        bucket["completion_tokens"] += call["completion_tokens"]
        bucket["seconds"] += call["seconds"]
    return grouped


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)
