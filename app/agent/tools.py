"""The agent's tools: the only way the LLM touches data or money.

Security design:

- The LLM-facing argument schemas have NO customer_id and NO idempotency key.
  They are pydantic models with extra="forbid", so a model that tries to pass
  customer_id="C002" gets a validation error, not a refund.
- customer_id is injected from ConversationState, which only lookup_customer can
  set (from the database), and which is locked once set.
- Every order access re-checks ownership in the database. Someone else's order
  and a non-existent order produce the same ORDER_NOT_FOUND error.
- The idempotency key is derived here from (conversation id, order, reason,
  lines), so a model that loops or repeats itself cannot create a second refund.
- Amounts only ever come from the policy engine; each one is recorded in state
  so the graph can refuse to send a reply that mentions any other amount.

Tools return plain dicts: {"ok": true, ...} or {"ok": false, "error": {code, message}}.
The error messages are written for the model, telling it what to do next.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.state import ConversationState, PolicyResult
from app.models import Customer, Order, Refund, RefundStatus
from app.money import format_cents
from app.policy import Reason
from app.schemas import RefundRequestIn
from app.services import ACTIVE_STATUSES, check_refund, create_refund, load_order, refunded_qty

ACTOR = "agent"


money = format_cents  # the one shared formatter, re-exported for the agent modules


# ---------- LLM-facing argument schemas ----------


class _Args(BaseModel):
    # extra="forbid": unknown fields (customer_id, amount, ...) are rejected, not ignored.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class LookupCustomerArgs(_Args):
    email: str = Field(min_length=3, max_length=255, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class GetOrderArgs(_Args):
    order_id: str = Field(min_length=1, max_length=32)


class LineArg(_Args):
    item_id: int = Field(description="item id from get_order")
    quantity: int = Field(gt=0)


class RefundArgs(_Args):
    order_id: str = Field(min_length=1, max_length=32)
    reason: Reason
    lines: list[LineArg] = Field(
        default_factory=list,
        max_length=20,
        description="items and quantities to refund; omit or leave empty to refund everything still refundable",
    )


TOOLS: dict[str, tuple[type[_Args], str]] = {
    "lookup_customer": (
        LookupCustomerArgs,
        "Find the customer's account by the email address they give you. Must be called before any other tool. "
        "Identity is fixed for the rest of the conversation once found.",
    ),
    "get_order": (
        GetOrderArgs,
        "Get one of the verified customer's orders: status, delivery dates, and items with ids and refundable quantities.",
    ),
    "check_refund": (
        RefundArgs,
        "Dry run: ask the refund policy what would happen (outcome, amount, reasons). Creates nothing.",
    ),
    "request_refund": (
        RefundArgs,
        "Submit the refund request. The policy decides the outcome and amount. Only call after the customer "
        "has confirmed which order, items and reason.",
    ),
}


def tool_specs() -> list[dict]:
    """Tool definitions in the OpenAI/Ollama function-calling format."""
    specs = []
    for name, (model, desc) in TOOLS.items():
        schema = model.model_json_schema()
        specs.append({"type": "function", "function": {"name": name, "description": desc, "parameters": schema}})
    return specs


# ---------- results ----------


def ok(**data: Any) -> dict:
    return {"ok": True, **data}


def err(code: str, message: str, **extra: Any) -> dict:
    return {"ok": False, "error": {"code": code, "message": message, **extra}}


IDENTITY_REQUIRED = err(
    "IDENTITY_REQUIRED",
    "The customer is not verified yet. Ask for the email address on their account and call lookup_customer.",
)


def ORDER_NOT_FOUND(order_id: str) -> dict:  # noqa: N802
    return err(
        "ORDER_NOT_FOUND",
        f"No order {order_id} was found on this customer's account. Ask the customer to check the order number.",
    )


# ---------- the tool layer ----------


class AgentTools:
    def __init__(self, session_factory: sessionmaker, clock: Callable[[], datetime]):
        self.sessions = session_factory
        self.clock = clock

    def call(self, state: ConversationState, name: str, raw_args: Any) -> dict:
        """Validate and run one tool call. Never raises for bad model input."""
        if name not in TOOLS:
            return err("UNKNOWN_TOOL", f"There is no tool named {name!r}. Available tools: {', '.join(TOOLS)}.")
        model, _ = TOOLS[name]
        if isinstance(raw_args, str):  # some models send JSON as a string
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                return err("INVALID_ARGUMENTS", "Arguments must be a JSON object.")
        if raw_args is None:
            raw_args = {}
        try:
            args = model.model_validate(raw_args)
        except ValidationError as e:
            problems = [
                {"field": ".".join(str(p) for p in x["loc"]) or "(root)", "problem": x["msg"]} for x in e.errors()
            ]
            return err(
                "INVALID_ARGUMENTS",
                f"Arguments for {name} are invalid. Fix them and call the tool again. "
                "Do not pass customer ids, amounts or keys; the system handles those.",
                details=problems,
            )
        return getattr(self, name)(state, args)

    # --- tools ---

    def lookup_customer(self, state: ConversationState, args: LookupCustomerArgs) -> dict:
        email = args.email.strip().lower()
        if state.verified and email != state.email:
            return err(
                "IDENTITY_LOCKED",
                "This conversation is already verified for a different account. The identity cannot be changed "
                "mid-conversation. Tell the customer to start a new conversation for another account.",
            )
        with self.sessions() as s:
            customer = s.scalars(select(Customer).where(Customer.email == email)).first()
            if customer is None:
                return err(
                    "CUSTOMER_NOT_FOUND",
                    "No account uses that email address. Ask the customer to double-check it.",
                )
            order_ids = list(
                s.scalars(select(Order.id).where(Order.customer_id == customer.id).order_by(Order.placed_at.desc()))
            )
        state.customer_id, state.customer_name, state.email = customer.id, customer.name, email
        return ok(customer_name=customer.name, order_ids=order_ids)

    def _owned_order(self, s: Session, state: ConversationState, order_id: str) -> Order | None:
        order = load_order(s, order_id.strip().upper())
        if order is None or order.customer_id != state.customer_id:
            return None
        return order

    def get_order(self, state: ConversationState, args: GetOrderArgs) -> dict:
        if not state.verified:
            return IDENTITY_REQUIRED
        with self.sessions() as s:
            order = self._owned_order(s, state, args.order_id)
            if order is None:
                return ORDER_NOT_FOUND(args.order_id)
            rq = refunded_qty(order)
            refunded = sum(r.amount_cents for r in order.refunds if r.status in ACTIVE_STATUSES)
            return ok(
                order_id=order.id,
                status=order.status.value,
                placed_at=order.placed_at.date().isoformat(),
                expected_delivery=order.expected_delivery_at.date().isoformat() if order.expected_delivery_at else None,
                delivered_on=order.delivered_at.date().isoformat() if order.delivered_at else None,
                total=money(order.total_cents),
                already_refunded=money(refunded),
                items=[
                    {
                        "item_id": i.id,
                        "name": i.name,
                        "quantity": i.quantity,
                        "refundable_quantity": i.quantity - rq.get(i.id, 0),
                        "unit_price": money(i.unit_price_cents),
                        "final_sale": i.final_sale,
                    }
                    for i in order.items
                ],
            )

    def _body(self, state: ConversationState, args: RefundArgs, order_id: str) -> RefundRequestIn:
        return RefundRequestIn(
            order_id=order_id,
            customer_id=state.customer_id,  # injected from state, never from the model
            reason=args.reason,
            lines=[{"item_id": l.item_id, "quantity": l.quantity} for l in args.lines],
        )

    def check_refund(self, state: ConversationState, args: RefundArgs) -> dict:
        if not state.verified:
            return IDENTITY_REQUIRED
        with self.sessions() as s:
            order = self._owned_order(s, state, args.order_id)
            if order is None:
                return ORDER_NOT_FOUND(args.order_id)
            decision = check_refund(s, self._body(state, args, order.id), self.clock(), actor=ACTOR)
        d = decision.to_dict()
        state.last_result = PolicyResult(
            order_id=order.id,
            outcome=d["outcome"],
            amount_cents=d["amount_cents"],
            codes=d["codes"],
            facts=d["facts"],
            dry_run=True,  # a dry run records nothing
        )
        return ok(dry_run=True, **self._explain(state, d))

    def request_refund(self, state: ConversationState, args: RefundArgs) -> dict:
        if not state.verified:
            return IDENTITY_REQUIRED
        with self.sessions() as s:
            order = self._owned_order(s, state, args.order_id)
            if order is None:
                return ORDER_NOT_FOUND(args.order_id)
            body = self._body(state, args, order.id)
            key = idempotency_key(state.conversation_id, body)
            decision, refund, replayed = create_refund(s, body, key, self.clock(), actor=ACTOR)
            if refund is not None and refund.id not in state.refund_ids:
                state.refund_ids.append(refund.id)
            state.last_result = self._result(order.id, decision.to_dict() if decision else None, refund)
            out: dict = {"dry_run": False, "already_submitted": replayed}
            if decision is not None:
                out.update(self._explain(state, decision.to_dict()))
            if refund is not None:
                state.policy_amounts_cents.append(refund.amount_cents)
                out["refund"] = {
                    "refund_id": refund.id,
                    "status": refund.status.value,
                    "amount": money(refund.amount_cents),
                    "next_step": {
                        "approved": "Approved. The refund will be sent to the original payment method.",
                        "pending_approval": "A human reviewer must approve this refund before any money moves.",
                    }.get(refund.status.value, refund.status.value),
                }
        return ok(**out)

    @staticmethod
    def _result(order_id: str, d: dict | None, refund: Refund | None) -> PolicyResult:
        """What request_refund recorded. On an idempotent replay there is no new decision: use the stored refund."""
        if d is None:
            assert refund is not None
            outcome = "ESCALATE" if refund.status == RefundStatus.pending_approval else "APPROVE"
            return PolicyResult(
                order_id=order_id,
                outcome=outcome,
                amount_cents=refund.amount_cents,
                codes=list(refund.reason_codes or []),
                dry_run=False,
                refund_id=refund.id,
                refund_status=refund.status.value,
            )
        return PolicyResult(
            order_id=order_id,
            outcome=d["outcome"],
            amount_cents=d["amount_cents"],
            codes=d["codes"],
            facts=d["facts"],
            dry_run=False,
            refund_id=refund.id if refund else None,
            refund_status=refund.status.value if refund else None,
        )

    @staticmethod
    def _explain(state: ConversationState, d: dict) -> dict:
        """Policy decision in a form the model can relay, with money pre-formatted."""
        b = d["breakdown"]
        for cents in (d["amount_cents"], b["merch_cents"], b["tax_cents"], b["shipping_cents"], b["fee_cents"]):
            if cents:
                state.policy_amounts_cents.append(cents)
        return {
            "outcome": d["outcome"],
            "amount": money(d["amount_cents"]),
            "breakdown": {
                "items": money(b["merch_cents"]),
                "tax": money(b["tax_cents"]),
                "shipping": money(b["shipping_cents"]),
                "restocking_fee": money(b["fee_cents"]),
            },
            "reason_codes": d["codes"],
            "facts": d["facts"],
            "lines": [
                {"item_id": l["item_id"], "quantity": l["quantity"], "eligible": l["eligible"], "codes": l["codes"]}
                for l in d["lines"]
            ],
        }


def idempotency_key(conversation_id: str, body: RefundRequestIn) -> str:
    """Same conversation + same order + same reason + same lines -> same key.

    Lines are sorted so the model listing items in a different order cannot
    produce a second refund.
    """
    lines = sorted((l.item_id, l.quantity) for l in body.lines)
    raw = json.dumps([conversation_id, body.order_id, body.reason.value, lines])
    return "agent-" + hashlib.sha256(raw.encode()).hexdigest()[:40]


__all__ = ["AgentTools", "TOOLS", "idempotency_key", "money", "tool_specs"]
