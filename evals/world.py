"""A fresh, isolated database for one eval case.

Every case gets its own in-memory SQLite database and a fixed clock (case.now),
so cases cannot affect each other and a run is reproducible. Earlier refunds
are created through the real service layer (app.services.create_refund) at
their own timestamps, so their amounts and bookkeeping are exactly what the
system would have recorded.
"""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import Base
from app.models import Customer, Order, OrderItem, OrderStatus, RefundStatus
from app.schemas import RefundRequestIn
from app.seed import seed
from app.services import create_refund
from evals.schema import Case, LineSpec

# An item id that is never part of any order: used for "item not in order" requests in ground truth.
MISSING_ITEM_ID = 999_999


def item_ids(session: Session, order_id: str) -> dict[str, int]:
    """SKU -> item id for one order (SKUs are unique within an order)."""
    rows = session.execute(select(OrderItem.sku, OrderItem.id).where(OrderItem.order_id == order_id)).all()
    return {sku: iid for sku, iid in rows}


def resolve_lines(session: Session, order_id: str, lines: Iterable[LineSpec]) -> list[dict]:
    ids = item_ids(session, order_id)
    return [{"item_id": ids.get(l.sku, MISSING_ITEM_ID), "quantity": l.quantity} for l in lines]


def build_world(case: Case) -> sessionmaker:
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    S = sessionmaker(bind=engine, expire_on_commit=False)
    w = case.world
    with S() as s:
        if w.base == "seed":
            seed(s, now=case.now)
        for c in w.customers:
            s.add(Customer(id=c.id, email=c.email, name=c.name))
        for o in w.orders:
            s.add(
                Order(
                    id=o.id,
                    customer_id=o.customer_id,
                    status=OrderStatus(o.status),
                    placed_at=o.placed_at,
                    expected_delivery_at=o.expected_delivery_at,
                    delivered_at=o.delivered_at,
                    tax_cents=o.tax_cents,
                    shipping_cents=o.shipping_cents,
                    payment_ref=f"ch_sim_{o.id}",
                    items=[
                        OrderItem(
                            sku=i.sku,
                            name=i.name,
                            category=i.category,
                            quantity=i.quantity,
                            unit_price_cents=i.unit_price_cents,
                            final_sale=i.final_sale,
                        )
                        for i in o.items
                    ],
                )
            )
        s.commit()

        for n, pr in enumerate(w.prior_refunds):
            owner = s.scalar(select(Order.customer_id).where(Order.id == pr.order_id))
            if owner is None:
                raise ValueError(f"{case.id}: prior refund on unknown order {pr.order_id}")
            body = RefundRequestIn(
                order_id=pr.order_id,
                customer_id=owner,
                reason=pr.reason,
                lines=resolve_lines(s, pr.order_id, pr.lines),
            )
            _, refund, _ = create_refund(s, body, f"eval-prior-{n}", pr.at, actor="eval-seed")
            if refund is None:
                raise ValueError(f"{case.id}: prior refund {n} on {pr.order_id} was not eligible at {pr.at}")
            refund.status = RefundStatus(pr.status)
            s.commit()
    return S
