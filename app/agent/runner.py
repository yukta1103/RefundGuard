"""Runs the graph one customer message at a time and keeps conversation state.

Conversations are kept in memory (see Known limitations in the README).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.agent.graph import AgentConfig, build_graph, handoff_text
from app.agent.llm import ChatModel
from app.agent.state import ConversationState
from app.agent.status import status_line
from app.agent.tools import AgentTools

POLICY_TOOLS = ("check_refund", "request_refund")


@dataclass
class Conversation:
    state: ConversationState
    messages: list[BaseMessage] = field(default_factory=list)
    turns: int = 0
    handoff_reason: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class AgentReply:
    conversation_id: str
    text: str
    handoff: bool
    handoff_reason: str | None
    events: list[dict]  # tool calls, guard actions, handoff, for this turn
    new_messages: list[BaseMessage]  # everything the graph appended this turn
    latency_ms: float
    status_line: str | None = None  # deterministic refund status appended to `text`, if a policy tool ran


class RefundAgent:
    def __init__(
        self,
        llm: ChatModel,
        tools: AgentTools,
        config: AgentConfig | None = None,
        clock: Callable[[], datetime] | None = None,
        on_turn: Callable[[Conversation, str, AgentReply], None] | None = None,
    ):
        self.config = config or AgentConfig()
        self.clock = clock or tools.clock
        self.graph = build_graph(llm, tools, self.config, self.clock)
        self.conversations: dict[str, Conversation] = {}
        self._lock = threading.Lock()
        self.on_turn = on_turn  # hook for tracing

    def conversation(self, conversation_id: str) -> Conversation:
        with self._lock:
            if conversation_id not in self.conversations:
                self.conversations[conversation_id] = Conversation(ConversationState(conversation_id=conversation_id))
            return self.conversations[conversation_id]

    def chat(self, conversation_id: str, text: str) -> AgentReply:
        conv = self.conversation(conversation_id)
        with conv.lock:  # one message at a time per conversation
            started = time.perf_counter()
            human = HumanMessage(text)
            status = None

            if conv.handoff_reason is None and conv.turns >= self.config.max_turns_per_conversation:
                conv.handoff_reason = "turn_cap"
                reply_text = handoff_text("turn_cap")
                new = [human, AIMessage(reply_text)]
                events = [{"type": "handoff", "reason": "turn_cap"}]
            elif conv.handoff_reason is not None:
                # Already with a human: the bot stays out of it.
                reply_text = "A human support agent has your conversation and will follow up with you shortly."
                new = [human, AIMessage(reply_text)]
                events = [{"type": "handed_off", "reason": conv.handoff_reason}]
            else:
                before = len(conv.messages)
                result = self.graph.invoke(
                    {
                        "messages": [*conv.messages, human],
                        "conv": conv.state,
                        "steps": 0,
                        "tool_errors": 0,
                        "handoff_reason": None,
                        "events": [],
                    },
                    {"recursion_limit": 4 * self.config.max_steps_per_turn + 10},
                )
                conv.state = result["conv"]
                new = result["messages"][before:]
                reply_text = new[-1].content
                events = result["events"]
                if result.get("handoff_reason"):
                    conv.handoff_reason = result["handoff_reason"]

                # The customer hears refund status from state, never from the model.
                ran_policy = any(
                    e["type"] == "tool" and e["name"] in POLICY_TOOLS and e["result"].get("ok") for e in events
                )
                if ran_policy and conv.state.last_result is not None:
                    status = status_line(conv.state.last_result)
                    reply_text = f"{reply_text}\n\n{status}" if reply_text else status
                    new[-1] = AIMessage(content=reply_text, id=new[-1].id)

            conv.messages.extend(new)
            conv.turns += 1
            reply = AgentReply(
                conversation_id=conversation_id,
                text=reply_text,
                handoff=conv.handoff_reason is not None,
                handoff_reason=conv.handoff_reason,
                events=events,
                new_messages=new,
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                status_line=status,
            )
            if self.on_turn:
                self.on_turn(conv, text, reply)
            return reply
