"""A scripted chat model for exercising the agents without a network or an API key."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

Responder = Callable[[list[BaseMessage], bool], AIMessage | str]
"""``(messages, tools_bound) -> reply``.  Plain strings are wrapped in an ``AIMessage``."""


class ScriptedChat(BaseChatModel):
    """
    Chat model whose replies come from a ``responder`` callable.

    ``bind_tools`` returns a sibling that reports ``tools_bound=True`` to the responder, so a
    script can distinguish the tool-enabled call from the plain one.  All siblings share one
    ``calls`` log (list of ``(first_system_text, tools_bound)``).
    """

    responder: Any
    tools_bound: bool = False
    calls: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChat:
        return ScriptedChat(responder=self.responder, tools_bound=True, calls=self.calls)

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.calls.append((str(messages[0].content) if messages else "", self.tools_bound))
        reply = self.responder(messages, self.tools_bound)
        if isinstance(reply, str):
            reply = AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])


def tool_call(name: str, args: dict[str, Any], call_id: str = "c1") -> AIMessage:
    """An ``AIMessage`` requesting a single tool call."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def system_text(messages: list[BaseMessage]) -> str:
    """Text of the most recent system message (identifies the node that issued the call)."""
    for message in reversed(messages):
        if isinstance(message, SystemMessage):
            return str(message.content)
    return ""
