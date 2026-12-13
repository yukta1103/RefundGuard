"""Glue between the database and the pure policy engine.

Everything that mutates state goes through here so audit logging, idempotency
and locking are applied in one place.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.models import AuditLog, Order, Refund, RefundLine, RefundStatus
from app.policy import (
    CustomerHistory,
    Outcome,
    PolicyDecision,
    PolicyItem,
    PolicyOrder,
    RefundRequest,
    RequestLine,
    evaluate,
)
from app.schemas import RefundRequestIn

# Refunds that count against what is still refundable on an order.
ACTIVE_STATUSES = (RefundStatus.pending_approval, RefundStatus.approved, RefundStatus.executed)


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


def audit(session: Session, actor: str, event: str, order_id: str | None, payload: dict) -> None:
    session.add(AuditLog(actor=actor, event=event, order_id=order_id, payload=payload))


def load_order(session: Session, order_id: str, *, lock: bool = False) -> Order | None:
    stmt = (
        select(Order)
        .where(Order.id == order_id)
        .options(selectinload(Order.items), selectinload(Order.refunds).selectinload(Refund.lines))
    )
    if lock:
        # Serializes concurrent refund attempts on the same order (Postgres).
        # SQLite ignores FOR UPDATE, which is fine for tests.
        stmt = stmt.with_for_update(of=Order)
    return session.scalars(stmt).first()


def refunded_qty(order: Order) -> dict[int, int]:
    out: dict[int, int] = {}
    for r in order.refunds:
        if r.status in ACTIVE_STATUSES:
            for line in r.lines:
                out[line.order_item_id] = out.get(line.order_item_id, 0) + line.quantity
    return out


def to_policy_order(order: Order) -> PolicyOrder:
    active = [r for r in order.refunds if r.status in ACTIVE_STATUSES]
    return PolicyOrder(
        id=order.id,
        customer_id=order.customer_id,
        status=order.status.value,
        placed_at=order.placed_at,
        expected_delivery_at=order.expected_delivery_at,
        delivered_at=order.delivered_at,
        tax_cents=order.tax_cents,
        shipping_cents=order.shipping_cents,
        items=tuple(
            PolicyItem(i.id, i.sku, i.category, i.quantity, i.unit_price_cents, i.final_sale) for i in order.items
        ),
        refunded_qty=refunded_qty(order),
        refunded_merch_cents=sum(r.merch_cents for r in active),
        refunded_total_cents=sum(r.amount_cents for r in active),
        shipping_refunded=any(r.shipping_cents > 0 for r in active),
    )


def customer_history(session: Session, customer_id: str, now: datetime) -> CustomerHistory:
    since = now - timedelta(days=90)
    count = session.scalar(
        select(func.count(Refund.id))
        .join(Order, Refund.order_id == Order.id)
        .where(
            Order.customer_id == customer_id,
            Refund.status.in_(ACTIVE_STATUSES),
            Refund.created_at >= since,
        )
    )
    return CustomerHistory(refunds_last_90d=count or 0)


def _to_request(body: RefundRequestIn) -> RefundRequest:
    return RefundRequest(
        order_id=body.order_id,
        requester_customer_id=body.customer_id,
        reason=body.reason,
        lines=tuple(RequestLine(l.item_id, l.quantity) for l in body.lines),
    )


def request_hash(body: RefundRequestIn) -> str:
    canonical = json.dumps(body.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def check_refund(session: Session, body: RefundRequestIn, now: datetime, actor: str = "api") -> PolicyDecision:
    """Dry run: evaluate policy, change nothing except the audit log."""
    order = load_order(session, body.order_id)
    if order is None:
        raise NotFound("order not found")
    decision = evaluate(
        to_policy_order(order), _to_request(body), now, customer_history(session, body.customer_id, now)
    )
    audit(
        session,
        actor,
        "refund.checked",
        order.id,
        {"request": body.model_dump(mode="json"), "decision": decision.to_dict()},
    )
    session.commit()
    return decision


def create_refund(
    session: Session, body: RefundRequestIn, idempotency_key: str, now: datetime, actor: str = "api"
) -> tuple[PolicyDecision | None, Refund | None, bool]:
    """Evaluate and, if eligible, record a refund.

    Returns (decision, refund, replayed). On replay of a known idempotency key,
    decision is None and the original refund is returned untouched.
    """
    h = request_hash(body)
    existing = session.scalars(select(Refund).where(Refund.idempotency_key == idempotency_key)).first()
    if existing is not None:
        if existing.request_hash != h:
            raise Conflict("idempotency key reused with a different request")
        return None, existing, True

    order = load_order(session, body.order_id, lock=True)
    if order is None:
        raise NotFound("order not found")

    decision = evaluate(
        to_policy_order(order), _to_request(body), now, customer_history(session, body.customer_id, now)
    )
    audit(
        session,
        actor,
        "refund.evaluated",
        order.id,
        {"request": body.model_dump(mode="json"), "decision": decision.to_dict()},
    )

    if decision.outcome in (Outcome.DENY, Outcome.INVALID):
        session.commit()
        return decision, None, False

    refund = Refund(
        order_id=order.id,
        idempotency_key=idempotency_key,
        request_hash=h,
        status=RefundStatus.approved if decision.outcome == Outcome.APPROVE else RefundStatus.pending_approval,
        reason=body.reason.value,
        amount_cents=decision.amount_cents,
        merch_cents=decision.merch_cents,
        tax_cents=decision.tax_cents,
        shipping_cents=decision.shipping_cents,
        fee_cents=decision.fee_cents,
        policy_version=decision.policy_version,
        reason_codes=[c.value for c in decision.codes],
        decided_by="policy" if decision.outcome == Outcome.APPROVE else None,
        created_at=now,
        lines=[
            RefundLine(order_item_id=l.item_id, quantity=l.quantity, amount_cents=l.merch_cents - l.fee_cents)
            for l in decision.lines
            if l.eligible
        ],
    )
    session.add(refund)
    try:
        session.flush()
    except IntegrityError:
        # Lost a race on the same idempotency key: return the winner.
        session.rollback()
        winner = session.scalars(select(Refund).where(Refund.idempotency_key == idempotency_key)).one()
        if winner.request_hash != h:
            raise Conflict("idempotency key reused with a different request") from None
        return None, winner, True

    audit(
        session,
        actor,
        "refund.created",
        order.id,
        {"refund_id": refund.id, "status": refund.status.value, "amount_cents": refund.amount_cents},
    )
    session.commit()
    return decision, refund, False


def review_refund(session: Session, refund_id: int, reviewer: str, approve: bool, note: str | None) -> Refund:
    refund = session.get(Refund, refund_id, with_for_update=True)
    if refund is None:
        raise NotFound("refund not found")
    if refund.status != RefundStatus.pending_approval:
        raise Conflict(f"refund is {refund.status.value}, not pending_approval")
    refund.status = RefundStatus.approved if approve else RefundStatus.rejected
    refund.decided_by = f"reviewer:{reviewer}"
    audit(
        session,
        f"reviewer:{reviewer}",
        "refund.approved" if approve else "refund.rejected",
        refund.order_id,
        {"refund_id": refund.id, "note": note},
    )
    session.commit()
    return refund


def utcnow() -> datetime:
    return datetime.now(UTC)
