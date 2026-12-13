from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_session
from app.models import Customer, Order
from app.schemas import CustomerLookupOut, OrderItemOut, OrderOut
from app.services import ACTIVE_STATUSES, load_order, refunded_qty

router = APIRouter(tags=["orders"])


@router.get("/customers/lookup", response_model=CustomerLookupOut)
def lookup_customer(email: str = Query(min_length=3, max_length=255), session: Session = Depends(get_session)):
    customer = session.scalars(select(Customer).where(Customer.email == email.strip().lower())).first()
    if customer is None:
        raise HTTPException(404, "customer not found")
    order_ids = session.scalars(
        select(Order.id).where(Order.customer_id == customer.id).order_by(Order.placed_at.desc())
    ).all()
    return CustomerLookupOut(customer_id=customer.id, name=customer.name, order_ids=list(order_ids))


@router.get("/orders/{order_id}", response_model=OrderOut)
def get_order(order_id: str, customer_id: str = Query(), session: Session = Depends(get_session)):
    order = load_order(session, order_id)
    # Same 404 for "missing" and "not yours" so order ids can't be enumerated.
    if order is None or order.customer_id != customer_id:
        raise HTTPException(404, "order not found")
    rq = refunded_qty(order)
    return OrderOut(
        id=order.id,
        customer_id=order.customer_id,
        status=order.status.value,
        currency=order.currency,
        placed_at=order.placed_at,
        expected_delivery_at=order.expected_delivery_at,
        delivered_at=order.delivered_at,
        subtotal_cents=order.subtotal_cents,
        tax_cents=order.tax_cents,
        shipping_cents=order.shipping_cents,
        total_cents=order.total_cents,
        refunded_cents=sum(r.amount_cents for r in order.refunds if r.status in ACTIVE_STATUSES),
        items=[
            OrderItemOut(
                id=i.id,
                sku=i.sku,
                name=i.name,
                category=i.category,
                quantity=i.quantity,
                unit_price_cents=i.unit_price_cents,
                final_sale=i.final_sale,
                refundable_quantity=i.quantity - rq.get(i.id, 0),
            )
            for i in order.items
        ],
    )
