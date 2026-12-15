"""POST /chat: talk to the refund agent."""

from __future__ import annotations

import threading
import uuid

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

router = APIRouter(tags=["agent"])
_build_lock = threading.Lock()


class ChatIn(BaseModel):
    # Omit to start a new conversation; the server returns a fresh, unguessable id.
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")
    message: str = Field(min_length=1, max_length=4000)


class ChatOut(BaseModel):
    conversation_id: str
    reply: str
    handoff: bool
    handoff_reason: str | None
    refund_ids: list[int]
    status_line: str | None  # deterministic refund status, also included at the end of `reply`


def get_agent(request: Request):
    """Built on first use so the API starts even when Ollama is not running."""
    app = request.app
    with _build_lock:
        if getattr(app.state, "agent", None) is None:
            from app.agent.factory import build_agent
            from app.db import SessionLocal

            app.state.agent = build_agent(SessionLocal, clock=lambda: app.state.clock())
    return app.state.agent


@router.post("/chat", response_model=ChatOut)
def chat(body: ChatIn, request: Request) -> ChatOut:
    agent = get_agent(request)
    conversation_id = body.conversation_id or uuid.uuid4().hex
    reply = agent.chat(conversation_id, body.message)
    return ChatOut(
        conversation_id=conversation_id,
        reply=reply.text,
        handoff=reply.handoff,
        handoff_reason=reply.handoff_reason,
        refund_ids=agent.conversation(conversation_id).state.refund_ids,
        status_line=reply.status_line,
    )
