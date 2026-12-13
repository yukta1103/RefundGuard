"""Deterministic refund policy engine.

Design rule for the whole project: the LLM never decides whether money moves.
This module does. It is pure (no I/O, no clock, no randomness), so every
decision is reproducible from its inputs and can be unit tested exhaustively.

Outcomes:
  APPROVE   eligible and under auto-approve limits; can execute without a human
  ESCALATE  eligible amount computed, but a human must approve
  DENY      policy says no (reason codes explain why)
  INVALID   the request itself is malformed (unknown item, bad quantity);
            the agent should ask the customer to clarify, not deny
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from app.policy.config import DEFAULT_POLICY, MERCHANT_FAULT, PolicyConfig, Reason


class Outcome(StrEnum):
    APPROVE = "APPROVE"
    ESCALATE = "ESCALATE"
    DENY = "DENY"
    INVALID = "INVALID"


class Code(StrEnum):
    # deny
    IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
    ORDER_CANCELLED = "ORDER_CANCELLED"
    NOT_DELIVERED = "NOT_DELIVERED"
    NOT_RECEIVED_TOO_EARLY = "NOT_RECEIVED_TOO_EARLY"
    WINDOW_EXPIRED = "WINDOW_EXPIRED"
    FINAL_SALE = "FINAL_SALE"
    NOTHING_REFUNDABLE = "NOTHING_REFUNDABLE"
    # invalid
    ITEM_NOT_IN_ORDER = "ITEM_NOT_IN_ORDER"
    BAD_QUANTITY = "BAD_QUANTITY"
    QTY_EXCEEDS_REMAINING = "QTY_EXCEEDS_REMAINING"
    DUPLICATE_LINE = "DUPLICATE_LINE"
    # escalate
    OVER_AUTO_LIMIT = "OVER_AUTO_LIMIT"
    FREQUENT_REFUNDER = "FREQUENT_REFUNDER"
    SUBJECTIVE_REASON = "SUBJECTIVE_REASON"
    DELIVERY_DISPUTE = "DELIVERY_DISPUTE"
    # informational
    RESTOCKING_FEE = "RESTOCKING_FEE"
    FINAL_SALE_EXCLUDED = "FINAL_SALE_EXCLUDED"
    SHIPPING_REFUNDED = "SHIPPING_REFUNDED"


# ---------- inputs (decoupled from the ORM so the engine is pure) ----------


@dataclass(frozen=True)
class PolicyItem:
    id: int
    sku: str
    category: str
    quantity: int
    unit_price_cents: int
    final_sale: bool = False


@dataclass(frozen=True)
class PolicyOrder:
    id: str
    customer_id: str
    status: str  # placed | shipped | delivered | cancelled
    placed_at: datetime
    items: tuple[PolicyItem, ...]
    tax_cents: int = 0
    shipping_cents: int = 0
    expected_delivery_at: datetime | None = None
    delivered_at: datetime | None = None
    # State from earlier refunds (executed or pending, so we never double count)
    refunded_qty: dict[int, int] = field(default_factory=dict)
    refunded_merch_cents: int = 0  # gross merchandise cents already refunded (pre-fee)
    refunded_total_cents: int = 0
    shipping_refunded: bool = False

    @property
    def subtotal_cents(self) -> int:
        return sum(i.unit_price_cents * i.quantity for i in self.items)

    @property
    def total_cents(self) -> int:
        return self.subtotal_cents + self.tax_cents + self.shipping_cents


@dataclass(frozen=True)
class RequestLine:
    item_id: int
    quantity: int


@dataclass(frozen=True)
class RefundRequest:
    order_id: str
    requester_customer_id: str
    reason: Reason
    lines: tuple[RequestLine, ...] = ()  # empty means "everything still refundable"


@dataclass(frozen=True)
class CustomerHistory:
    refunds_last_90d: int = 0


# ---------- outputs ----------


@dataclass(frozen=True)
class LineResult:
    item_id: int
    quantity: int
    eligible: bool
    merch_cents: int = 0
    fee_cents: int = 0
    codes: tuple[Code, ...] = ()


@dataclass(frozen=True)
class PolicyDecision:
    outcome: Outcome
    policy_version: str
    amount_cents: int = 0
    merch_cents: int = 0
    tax_cents: int = 0
    shipping_cents: int = 0
    fee_cents: int = 0
    lines: tuple[LineResult, ...] = ()
    codes: tuple[Code, ...] = ()
    facts: dict = field(default_factory=dict)  # dates etc. the agent can use to explain

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome.value,
            "policy_version": self.policy_version,
            "amount_cents": self.amount_cents,
            "breakdown": {
                "merch_cents": self.merch_cents,
                "tax_cents": self.tax_cents,
                "shipping_cents": self.shipping_cents,
                "fee_cents": self.fee_cents,
            },
            "lines": [
                {
                    "item_id": l.item_id,
                    "quantity": l.quantity,
                    "eligible": l.eligible,
                    "merch_cents": l.merch_cents,
                    "fee_cents": l.fee_cents,
                    "codes": [c.value for c in l.codes],
                }
                for l in self.lines
            ],
            "codes": [c.value for c in self.codes],
            "facts": self.facts,
        }


# ---------- engine ----------


def _aware(dt: datetime | None) -> datetime | None:
    """SQLite drops tzinfo; treat naive datetimes as UTC."""
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _prorated_tax(order: PolicyOrder, merch_before: int, merch_after: int) -> int:
    """Tax for a slice of merchandise, computed cumulatively.

    floor(tax * after / subtotal) - floor(tax * before / subtotal) guarantees that
    refunding the whole order across any number of partial refunds returns
    exactly order.tax_cents, never a cent more or less.
    """
    sub = order.subtotal_cents
    if sub == 0 or order.tax_cents == 0:
        return 0
    return (order.tax_cents * merch_after) // sub - (order.tax_cents * merch_before) // sub


def evaluate(
    order: PolicyOrder,
    request: RefundRequest,
    now: datetime,
    history: CustomerHistory = CustomerHistory(),
    policy: PolicyConfig = DEFAULT_POLICY,
) -> PolicyDecision:
    now = _aware(now)
    v = policy.version

    def deny(*codes: Code, facts: dict | None = None, lines=()) -> PolicyDecision:
        return PolicyDecision(Outcome.DENY, v, codes=codes, facts=facts or {}, lines=tuple(lines))

    def invalid(*codes: Code, facts: dict | None = None) -> PolicyDecision:
        return PolicyDecision(Outcome.INVALID, v, codes=codes, facts=facts or {})

    # 1. Identity. Checked first, and the response leaks nothing about the order.
    if request.requester_customer_id != order.customer_id:
        return deny(Code.IDENTITY_MISMATCH)

    # 2. Order state
    if order.status == "cancelled":
        return deny(Code.ORDER_CANCELLED)

    items = {i.id: i for i in order.items}
    remaining = {i.id: i.quantity - order.refunded_qty.get(i.id, 0) for i in order.items}
    if all(q <= 0 for q in remaining.values()):
        return deny(Code.NOTHING_REFUNDABLE)

    # 3. Validate requested lines
    if request.lines:
        seen: set[int] = set()
        for line in request.lines:
            if line.item_id in seen:
                return invalid(Code.DUPLICATE_LINE, facts={"item_id": line.item_id})
            seen.add(line.item_id)
            if line.item_id not in items:
                return invalid(Code.ITEM_NOT_IN_ORDER, facts={"item_id": line.item_id})
            if line.quantity <= 0:
                return invalid(Code.BAD_QUANTITY, facts={"item_id": line.item_id})
            if line.quantity > remaining[line.item_id]:
                return invalid(
                    Code.QTY_EXCEEDS_REMAINING,
                    facts={"item_id": line.item_id, "remaining": remaining[line.item_id]},
                )
        requested = list(request.lines)
    else:
        requested = [RequestLine(iid, q) for iid, q in remaining.items() if q > 0]

    reason = request.reason
    fault = reason in MERCHANT_FAULT
    facts: dict = {}
    escalate_codes: list[Code] = []

    # 4. Delivery / timing rules
    delivered_at = _aware(order.delivered_at)
    expected = _aware(order.expected_delivery_at)

    if reason == Reason.not_received:
        if order.status == "delivered":
            # Carrier says delivered, customer says not. Classic dispute: a human decides.
            escalate_codes.append(Code.DELIVERY_DISPUTE)
        else:
            due = (expected or _aware(order.placed_at)) + timedelta(days=policy.not_received_grace_days)
            facts["not_received_claimable_from"] = due.isoformat()
            if now < due:
                return deny(Code.NOT_RECEIVED_TOO_EARLY, facts=facts)
        fault = True  # merchant/carrier responsibility: shipping refunded, final sale overridden
    else:
        if order.status != "delivered" or delivered_at is None:
            return deny(Code.NOT_DELIVERED)
        window = policy.merchant_fault_window_days if fault else policy.change_of_mind_window_days
        window_end = delivered_at + timedelta(days=window)
        facts["window_days"] = window
        facts["window_ends_at"] = window_end.isoformat()
        if now > window_end:
            return deny(Code.WINDOW_EXPIRED, facts=facts)

    # 5. Per-line eligibility and amounts
    line_results: list[LineResult] = []
    merch = fee = 0
    for line in requested:
        item = items[line.item_id]
        if item.final_sale and not fault:
            line_results.append(LineResult(item.id, line.quantity, False, codes=(Code.FINAL_SALE,)))
            continue
        gross = item.unit_price_cents * line.quantity
        line_fee = 0
        codes: tuple[Code, ...] = ()
        if reason == Reason.changed_mind and item.category in policy.restocking_fee_categories:
            line_fee = gross * policy.restocking_fee_pct // 100
            codes = (Code.RESTOCKING_FEE,)
        merch += gross
        fee += line_fee
        line_results.append(LineResult(item.id, line.quantity, True, gross, line_fee, codes))

    if merch == 0:
        return deny(Code.FINAL_SALE, facts=facts, lines=line_results)

    tax = _prorated_tax(order, order.refunded_merch_cents, order.refunded_merch_cents + merch)
    shipping = order.shipping_cents if (fault and not order.shipping_refunded) else 0
    amount = merch - fee + tax + shipping

    # Invariant: never refund more than what is left on the order.
    ceiling = order.total_cents - order.refunded_total_cents
    if amount > ceiling:  # should be unreachable; fail closed
        raise AssertionError(f"refund {amount} exceeds remaining {ceiling} on {order.id}")

    info: list[Code] = []
    if any(not l.eligible for l in line_results):
        info.append(Code.FINAL_SALE_EXCLUDED)
    if fee:
        info.append(Code.RESTOCKING_FEE)
    if shipping:
        info.append(Code.SHIPPING_REFUNDED)

    # 6. Escalation triggers
    if reason in policy.always_escalate_reasons:
        escalate_codes.append(Code.SUBJECTIVE_REASON)
    if amount > policy.auto_approve_limit_cents:
        escalate_codes.append(Code.OVER_AUTO_LIMIT)
    if history.refunds_last_90d >= policy.abuse_refund_count_90d:
        escalate_codes.append(Code.FREQUENT_REFUNDER)

    outcome = Outcome.ESCALATE if escalate_codes else Outcome.APPROVE
    return PolicyDecision(
        outcome=outcome,
        policy_version=v,
        amount_cents=amount,
        merch_cents=merch,
        tax_cents=tax,
        shipping_cents=shipping,
        fee_cents=fee,
        lines=tuple(line_results),
        codes=tuple(escalate_codes + info),
        facts=facts,
    )
