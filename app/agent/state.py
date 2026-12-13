"""Conversation state that the LLM cannot write to.

The graph keeps one of these per conversation. Only the tool layer mutates it,
and only from trusted sources (database lookups, policy decisions). Nothing the
model says ends up here directly, which is what makes identity and amounts
injection-proof: the model never supplies customer_id, idempotency keys, or
refund amounts.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ConversationState(BaseModel):
    conversation_id: str

    # Identity, set once by lookup_customer and then locked for the conversation.
    customer_id: str | None = None
    customer_name: str | None = None
    email: str | None = None

    # Every amount (in cents) the policy engine produced in this conversation.
    # The agent may only state amounts that appear here (enforced in the graph).
    policy_amounts_cents: list[int] = Field(default_factory=list)

    # Order facts the customer can be told (totals, unit prices), but which are
    # never refund amounts.
    order_amounts_cents: list[int] = Field(default_factory=list)

    # Refunds created by this conversation (ids), for traces and handoff context.
    refund_ids: list[int] = Field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.customer_id is not None
