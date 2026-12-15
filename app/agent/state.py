"""Conversation state that the LLM cannot write to.

The graph keeps one of these per conversation. Only the tool layer mutates it,
and only from trusted sources (database lookups, policy decisions). Nothing the
model says ends up here directly, which is what makes identity and amounts
injection-proof: the model never supplies customer_id, idempotency keys, or
refund amounts.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PolicyResult(BaseModel):
    """The most recent check_refund / request_refund result, copied from the policy engine and the database."""

    order_id: str
    outcome: str  # APPROVE, ESCALATE, DENY, INVALID
    amount_cents: int = 0
    codes: list[str] = Field(default_factory=list)
    facts: dict = Field(default_factory=dict)
    dry_run: bool  # True for check_refund: nothing was recorded
    refund_id: int | None = None
    refund_status: str | None = None  # approved, pending_approval, executed, ... when a refund row exists


class ConversationState(BaseModel):
    conversation_id: str

    # Identity, set once by lookup_customer and then locked for the conversation.
    customer_id: str | None = None
    customer_name: str | None = None
    email: str | None = None

    # Every amount (in cents) the policy engine produced in this conversation.
    # The agent may only state amounts that appear here (enforced in the graph).
    policy_amounts_cents: list[int] = Field(default_factory=list)

    # The most recent policy result. The status line and the guard read it.
    last_result: PolicyResult | None = None

    # Refunds created by this conversation (ids), for traces and handoff context.
    refund_ids: list[int] = Field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.customer_id is not None

    @property
    def last_outcome(self) -> str | None:
        return self.last_result.outcome if self.last_result else None

    @property
    def last_amount_cents(self) -> int | None:
        return self.last_result.amount_cents if self.last_result else None

    @property
    def last_refund_status(self) -> str | None:
        """Status of the refund the most recent policy call recorded; None after a dry run or a DENY / INVALID."""
        return self.last_result.refund_status if self.last_result else None
