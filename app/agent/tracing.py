"""JSONL conversation traces, one file per conversation, one line per customer message.

Phase 4 evals replay and score these, so each line is self-contained:

    {
      "ts", "conversation_id", "turn", "model",
      "user": "...", "reply": "...", "status_line": str | null,
      "handoff": bool, "handoff_reason": str | null,
      "latency_ms": float,                       # whole turn, wall clock
      "llm_calls": int, "llm_latency_ms": float,
      "tokens": {"input": int, "output": int, "total": int} | null,   # when the model reports them
      "tool_calls": [{"name", "args", "ok", "error_code", "result"}],
      "guard": [...], "events": [...],          # raw graph events
      "messages": [{"role", "content", "tool_calls"?, "tool_call_id"?, "name"?}],
      "state": {"verified", "customer_id", "refund_ids", "last_outcome"}
    }
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.agent.runner import AgentReply, Conversation

_SAFE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def message_dict(m: BaseMessage) -> dict:
    role = {HumanMessage: "user", AIMessage: "assistant", ToolMessage: "tool"}.get(type(m), m.type)
    d: dict = {"role": role, "content": m.content}
    if isinstance(m, AIMessage):
        if m.tool_calls:
            d["tool_calls"] = [{"id": tc["id"], "name": tc["name"], "args": tc["args"]} for tc in m.tool_calls]
        if m.invalid_tool_calls:
            d["invalid_tool_calls"] = [dict(tc) for tc in m.invalid_tool_calls]
    if isinstance(m, ToolMessage):
        d["tool_call_id"], d["name"] = m.tool_call_id, m.name
    return d


def _sum_usage(events: list[dict]) -> dict | None:
    usages = [e["usage"] for e in events if e.get("type") == "llm_call" and e.get("usage")]
    if not usages:
        return None
    return {
        "input": sum(u.get("input_tokens", 0) for u in usages),
        "output": sum(u.get("output_tokens", 0) for u in usages),
        "total": sum(u.get("total_tokens", 0) for u in usages),
    }


class JsonlTracer:
    def __init__(self, directory: str | Path, model: str):
        self.dir = Path(directory)
        self.model = model
        self._lock = threading.Lock()

    def path_for(self, conversation_id: str) -> Path:
        name = (
            conversation_id
            if _SAFE.match(conversation_id)
            else hashlib.sha256(conversation_id.encode()).hexdigest()[:32]
        )
        return self.dir / f"{name}.jsonl"

    def record(self, conv: Conversation, user_text: str, reply: AgentReply) -> dict:
        events = reply.events
        llm_calls = [e for e in events if e.get("type") == "llm_call"]
        line = {
            "ts": datetime.now(UTC).isoformat(),
            "conversation_id": reply.conversation_id,
            "turn": conv.turns,
            "model": self.model,
            "user": user_text,
            "reply": reply.text,
            "status_line": reply.status_line,
            "handoff": reply.handoff,
            "handoff_reason": reply.handoff_reason,
            "latency_ms": reply.latency_ms,
            "llm_calls": len(llm_calls),
            "llm_latency_ms": round(sum(e["latency_ms"] for e in llm_calls), 1),
            "tokens": _sum_usage(events),
            "tool_calls": [
                {
                    "name": e["name"],
                    "args": e["args"],
                    "ok": e["result"]["ok"],
                    "error_code": None if e["result"]["ok"] else e["result"]["error"]["code"],
                    "result": e["result"],
                }
                for e in events
                if e.get("type") == "tool"
            ],
            "guard": [e for e in events if e.get("type") == "guard"],
            "events": events,
            "messages": [message_dict(m) for m in reply.new_messages],
            "state": {
                "verified": conv.state.verified,
                "customer_id": conv.state.customer_id,
                "refund_ids": conv.state.refund_ids,
                "last_outcome": conv.state.last_outcome,
            },
        }
        path = self.path_for(reply.conversation_id)
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, default=str) + "\n")
        return line

    __call__ = record  # usable directly as RefundAgent(on_turn=tracer)
