"""Build a RefundAgent from settings (used by the CLI and the /chat endpoint)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from sqlalchemy.orm import sessionmaker

from app.agent.graph import AgentConfig
from app.agent.llm import ChatModel, llm_from_settings
from app.agent.runner import RefundAgent
from app.agent.tools import AgentTools
from app.agent.tracing import JsonlTracer
from app.config import settings


def build_agent(
    session_factory: sessionmaker,
    clock: Callable[[], datetime],
    llm: ChatModel | None = None,
    model_name: str | None = None,
    traces_dir: str | None = None,
) -> RefundAgent:
    llm = llm if llm is not None else llm_from_settings()
    config = AgentConfig(
        max_steps_per_turn=settings.agent_max_steps_per_turn,
        max_tool_errors_per_turn=settings.agent_max_tool_errors_per_turn,
        max_turns_per_conversation=settings.agent_max_turns_per_conversation,
    )
    tracer = JsonlTracer(traces_dir or settings.traces_dir, model=model_name or settings.llm_model)
    return RefundAgent(llm, AgentTools(session_factory, clock), config, clock=clock, on_turn=tracer)
