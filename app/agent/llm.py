"""LLM interface for the agent, plus a scripted fake for deterministic tests.

The graph only needs `invoke(messages) -> AIMessage`, with the tools already
bound. That is exactly what a LangChain chat model returns from `bind_tools`,
so the real model (Ollama, see make_ollama_llm) and the fake are interchangeable.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from typing import Protocol

from langchain_core.messages import AIMessage, BaseMessage


class ChatModel(Protocol):
    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage: ...


# A script step is either a ready AIMessage or a function of the conversation so
# far, so a fake can react to tool results the way a real model would.
Step = AIMessage | Callable[[Sequence[BaseMessage]], AIMessage]


class ScriptedLLM:
    """Plays back a fixed list of responses. Raises if the graph asks for more."""

    model_name = "scripted"

    def __init__(self, steps: Sequence[Step]):
        self.steps = list(steps)
        self.seen: list[list[BaseMessage]] = []  # the messages passed on every call

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        self.seen.append(list(messages))
        if not self.steps:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        step = self.steps.pop(0)
        return step(messages) if callable(step) else step


def say(text: str) -> AIMessage:
    return AIMessage(content=text)


def call(name: str, args: dict | None = None, **more_calls: dict) -> AIMessage:
    """An AIMessage with one tool call (or several via keyword args)."""
    calls = [{"name": name, "args": args or {}, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}]
    calls += [
        {"name": n, "args": a, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"} for n, a in more_calls.items()
    ]
    return AIMessage(content="", tool_calls=calls)


def broken_call(name: str, raw_args: str) -> AIMessage:
    """A tool call whose arguments were not valid JSON (what LangChain reports as invalid_tool_calls)."""
    return AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": name,
                "args": raw_args,
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "error": "JSON decode error",
                "type": "invalid_tool_call",
            }
        ],
    )


def make_ollama_llm(model: str, base_url: str, temperature: float = 0.0, num_ctx: int = 8192) -> ChatModel:
    """Local model via Ollama, with the agent's tools bound. No account or API key."""
    from langchain_ollama import ChatOllama

    from app.agent.tools import tool_specs

    llm = ChatOllama(model=model, base_url=base_url, temperature=temperature, num_ctx=num_ctx)
    return llm.bind_tools(tool_specs())
