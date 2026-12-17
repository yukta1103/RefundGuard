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


def make_ollama_llm(
    model: str,
    base_url: str,
    temperature: float = 0.0,
    num_ctx: int = 8192,
    reasoning: bool | None = None,
    seed: int | None = None,
) -> ChatModel:
    """Local model via Ollama, with the agent's tools bound. No account or API key.

    seed: fixed sampling seed (the eval harness sets one, together with temperature 0, for repeatable runs).
    """
    from langchain_ollama import ChatOllama

    from app.agent.tools import tool_specs

    llm = ChatOllama(
        model=model,
        base_url=base_url,
        temperature=temperature,
        num_ctx=num_ctx,
        reasoning=reasoning,
        seed=seed,
        keep_alive="10m",  # keep the model in VRAM between turns
    )
    return llm.bind_tools(tool_specs())


def llm_from_settings() -> ChatModel:
    from app.config import settings

    return make_ollama_llm(
        settings.llm_model,
        settings.ollama_url,
        settings.llm_temperature,
        settings.llm_num_ctx,
        settings.llm_reasoning,
    )


def check_ollama(base_url: str, model: str) -> str | None:
    """Return None if Ollama is reachable and has `model` pulled, else a fix-it message."""
    import httpx

    try:
        tags = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=3).json()
    except Exception:
        return f"Can't reach Ollama at {base_url}. Start it (open the Ollama app, or run: ollama serve)."
    names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        return f"Model {model!r} is not pulled. Run: ollama pull {model}"
    return None
