"""Seed data. Each order is built to exercise a specific policy path.

Dates are relative to `now` so the scenarios stay valid whenever you run it.
Run: python -m app.seed
"""

from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Customer, Order, OrderItem, OrderStatus, utcnow


def _item(sku, name, category, qty, price, final_sale=False):
    return OrderItem(sku=sku, name=name, category=category, quantity=qty, unit_price_cents=price, final_sale=final_sale)


def seed(session: Session, now: datetime | None = None) -> None:
    if session.scalars(select(Customer).limit(1)).first():
        return  # already seeded
    now = now or utcnow()
    d = lambda days: now - timedelta(days=days)  # noqa: E731

    customers = [
        Customer(id="C001", email="maya@example.com", name="Maya Chen"),
        Customer(id="C002", email="raj@example.com", name="Raj Patel"),
        Customer(id="C003", email="lena@example.com", name="Lena Okafor"),
        Customer(id="C004", email="tom@example.com", name="Tom Becker"),
    ]
    session.add_all(customers)

    orders = [
        # Simple happy path: delivered 5 days ago, cheap item, changed mind -> APPROVE
        Order(
            id="ORD-1001",
            customer_id="C001",
            status=OrderStatus.delivered,
            placed_at=d(10),
            expected_delivery_at=d(5),
            delivered_at=d(5),
            tax_cents=200,
            shipping_cents=599,
            items=[_item("TSHIRT-BLK-M", "Black Tee (M)", "apparel", 2, 1250)],
        ),
        # Electronics, changed mind -> restocking fee; over $200 -> ESCALATE
        Order(
            id="ORD-1002",
            customer_id="C001",
            status=OrderStatus.delivered,
            placed_at=d(12),
            expected_delivery_at=d(8),
            delivered_at=d(8),
            tax_cents=2240,
            shipping_cents=0,
            items=[_item("HEADPHONES-X2", "Noise-cancelling Headphones", "electronics", 1, 27999)],
        ),
        # Delivered 45 days ago: changed_mind window expired, damaged still OK
        Order(
            id="ORD-1003",
            customer_id="C002",
            status=OrderStatus.delivered,
            placed_at=d(50),
            expected_delivery_at=d(45),
            delivered_at=d(45),
            tax_cents=480,
            shipping_cents=499,
            items=[
                _item("MUG-SET-4", "Ceramic Mug Set", "home", 1, 3999),
                _item("CANDLE-LAV", "Lavender Candle", "home", 2, 1499),
            ],
        ),
        # Mixed basket with a final-sale item
        Order(
            id="ORD-1004",
            customer_id="C002",
            status=OrderStatus.delivered,
            placed_at=d(9),
            expected_delivery_at=d(4),
            delivered_at=d(4),
            tax_cents=520,
            shipping_cents=699,
            items=[
                _item("JACKET-RED-S", "Rain Jacket (S)", "apparel", 1, 5999),
                _item("SCARF-CLR", "Clearance Scarf", "apparel", 1, 1499, final_sale=True),
            ],
        ),
        # Shipped, expected 12 days ago, never arrived -> not_received valid
        Order(
            id="ORD-1005",
            customer_id="C003",
            status=OrderStatus.shipped,
            placed_at=d(18),
            expected_delivery_at=d(12),
            delivered_at=None,
            tax_cents=360,
            shipping_cents=599,
            items=[_item("BOOK-ML", "ML Systems Handbook", "books", 1, 4499)],
        ),
        # Shipped, expected 2 days ago -> not_received too early
        Order(
            id="ORD-1006",
            customer_id="C003",
            status=OrderStatus.shipped,
            placed_at=d(6),
            expected_delivery_at=d(2),
            delivered_at=None,
            tax_cents=160,
            shipping_cents=399,
            items=[_item("SOCKS-3PK", "Wool Socks 3-pack", "apparel", 1, 1999)],
        ),
        # Delivered, customer claims not received -> DELIVERY_DISPUTE escalation
        Order(
            id="ORD-1007",
            customer_id="C004",
            status=OrderStatus.delivered,
            placed_at=d(8),
            expected_delivery_at=d(3),
            delivered_at=d(3),
            tax_cents=640,
            shipping_cents=0,
            items=[_item("WATCH-FIT", "Fitness Watch", "electronics", 1, 7999)],
        ),
        # Cancelled order
        Order(
            id="ORD-1008",
            customer_id="C004",
            status=OrderStatus.cancelled,
            placed_at=d(3),
            expected_delivery_at=None,
            delivered_at=None,
            tax_cents=80,
            shipping_cents=399,
            items=[_item("PEN-SET", "Gel Pen Set", "office", 1, 999)],
        ),
        # Multi-quantity for partial refunds
        Order(
            id="ORD-1009",
            customer_id="C001",
            status=OrderStatus.delivered,
            placed_at=d(7),
            expected_delivery_at=d(2),
            delivered_at=d(2),
            tax_cents=999,
            shipping_cents=799,
            items=[_item("GLASS-6", "Wine Glass", "home", 6, 1499)],
        ),
    ]
    for o in orders:
        o.payment_ref = f"ch_sim_{o.id}"  # the charge the refund goes back to
    session.add_all(orders)
    session.commit()


def register_sim_charges(session: Session, provider) -> int:
    """Create the matching charges in the simulated provider (idempotent).

    With a real provider the charges already exist from checkout.
    """
    n = 0
    for order in session.scalars(select(Order).where(Order.payment_ref.is_not(None))):
        provider.create_charge(order.total_cents, order.currency, charge_id=order.payment_ref)
        n += 1
    return n


if __name__ == "__main__":
    from app.db import Base, SessionLocal, engine
    from app.payments import SimulatedProvider, get_provider

    Base.metadata.create_all(engine)
    with SessionLocal() as s:
        seed(s)
        provider = get_provider()
        if isinstance(provider, SimulatedProvider):
            register_sim_charges(s, provider)
    print("seeded")
