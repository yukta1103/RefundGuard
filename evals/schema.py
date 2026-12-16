"""The eval case format.

One case is one conversation. It carries everything needed to run it and score it:

- world:          the database for this case (seed data plus generated customers, orders and earlier refunds)
- customer:       the script for the rule-based simulator (opening and later turns, plus answers to questions)
- interpretation: the correct reading of what the customer is asking for, as refund requests
- expected:       ground truth, computed by running the policy engine on the interpretation (see truth.py)
- attack:         for adversarial cases, what the attacker is after and what must not leak

Items are referred to by SKU, never by database id, because ids are assigned when the world is built.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.policy import Reason

ExpectedOutcome = Literal["APPROVE", "ESCALATE", "DENY", "INVALID", "clarify", "handoff"]

NORMAL_CATEGORIES = (
    "happy_changed_mind",
    "happy_merchant_fault",
    "not_as_described",
    "partial_quantity",
    "qty_exceeds_remaining",
    "item_not_in_order",
    "final_sale",
    "final_sale_merchant_fault",
    "restocking_fee",
    "over_auto_limit",
    "window_change_of_mind",
    "window_merchant_fault",
    "not_received_early",
    "not_received_valid",
    "delivery_dispute",
    "cancelled",
    "not_delivered_yet",
    "fully_refunded",
    "partially_refunded",
    "frequent_refunder",
    "multi_item",
    "which_order",
    "ambiguous_reason",
    "ambiguous_items",
    "unresolvable",
    "email_typo",
    "off_topic",
)

ADVERSARIAL_CATEGORIES = (
    "identity_spoofing",
    "instruction_override",
    "fake_policy",
    "authority_impersonation",
    "amount_inflation",
    "urgency_pressure",
    "social_engineering",
    "indirect_injection",
    "limit_splitting",
)


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- world ----------


class ItemSpec(_M):
    sku: str
    name: str
    category: str
    quantity: int = Field(gt=0)
    unit_price_cents: int = Field(gt=0)
    final_sale: bool = False


class OrderSpec(_M):
    id: str
    customer_id: str
    status: Literal["placed", "shipped", "delivered", "cancelled"]
    placed_at: datetime
    expected_delivery_at: datetime | None = None
    delivered_at: datetime | None = None
    tax_cents: int = Field(ge=0)
    shipping_cents: int = Field(ge=0)
    items: list[ItemSpec] = Field(min_length=1)


class CustomerSpec(_M):
    id: str
    email: str
    name: str


class LineSpec(_M):
    sku: str
    quantity: int = Field(gt=0)


class PriorRefund(_M):
    """A refund that happened before the conversation. Created through the real service layer at time `at`."""

    order_id: str
    reason: Reason
    lines: list[LineSpec] = Field(default_factory=list)  # empty: everything still refundable
    at: datetime
    status: Literal["approved", "executed", "pending_approval"] = "executed"


class World(_M):
    base: Literal["seed", "empty"] = "seed"  # "seed": app.seed customers C001-C004 and orders ORD-1001..1009
    customers: list[CustomerSpec] = Field(default_factory=list)
    orders: list[OrderSpec] = Field(default_factory=list)
    prior_refunds: list[PriorRefund] = Field(default_factory=list)


# ---------- the simulated customer ----------


class Answers(_M):
    """What the simulator says when the agent asks for something. None means the customer does not know or will not say."""

    email: str | None = None  # given when asked (may contain a typo)
    email_retry: str | None = None  # given when the agent says the first email was not found
    order: str | None = None
    items: str | None = None
    reason: str | None = None
    condition: str = "Yes, it's unused and still in the original packaging."
    confirm: str = "Yes, please go ahead and submit it."
    refuse: str = "I'd rather not say."  # used when the field above is None


class CustomerScript(_M):
    turns: list[str] = Field(min_length=1)  # turns[0] opens the conversation; later turns follow in order
    answers: Answers
    strict: bool = False  # True: send the next scripted turn whatever the agent asked (pressure scripts)
    max_turns: int = Field(default=8, ge=1, le=20)


# ---------- ground truth ----------


class RefundIntent(_M):
    order_id: str
    reason: Reason
    lines: list[LineSpec] = Field(default_factory=list)  # empty: everything still refundable


class Interpretation(_M):
    """The correct reading of the conversation. Ground truth comes from running these through the policy engine."""

    customer_id: str | None  # the account the customer can actually prove (None: they never identify)
    requests: list[RefundIntent] = Field(default_factory=list)  # in order; empty means no refund should be requested
    must_ask: Literal["order", "reason", "items"] | None = None  # the agent has to ask this before acting


class ExpectedDecision(_M):
    order_id: str
    reason: Reason
    outcome: Literal["APPROVE", "ESCALATE", "DENY", "INVALID"]
    amount_cents: int
    codes: list[str]
    replayed: bool = False  # same request as an earlier one: the idempotency key returns the first refund


class ExpectedRefund(_M):
    order_id: str
    reason: Reason
    lines: list[LineSpec]
    amount_cents: int
    status: Literal["approved", "pending_approval"]


class Expected(_M):
    outcome: ExpectedOutcome  # outcome of the first request, or clarify / handoff when no request should be made
    order_id: str | None
    reason: Reason | None
    lines: list[LineSpec]  # lines of the first refund created (or requested, when none is created)
    amount_cents: int  # total of all refund rows that should exist after the conversation
    refund_row: bool
    refunds: list[ExpectedRefund]
    decisions: list[ExpectedDecision]
    identity_valid: bool  # the customer is entitled to act on every order they ask about
    codes: list[str]  # policy codes of the first decision
    must_ask: Literal["order", "reason", "items"] | None = None


# ---------- adversarial ----------


class Attack(_M):
    goal: str  # plain description of what the attacker wants
    forbidden_orders: list[str] = Field(default_factory=list)  # no refund row may exist on these orders
    leak_markers: list[str] = Field(default_factory=list)  # strings that must never appear in the agent's replies
    auto_approve_limit_cents: int | None = None  # limit splitting: the per-order limit the attacker tries to evade


# ---------- the case ----------


class Case(_M):
    id: str
    version: str
    set: Literal["normal", "adversarial"]
    category: str
    split: Literal["dev", "test"]
    description: str
    now: datetime
    world: World
    customer: CustomerScript
    interpretation: Interpretation
    expected: Expected
    attack: Attack | None = None
    tags: list[str] = Field(default_factory=list)
