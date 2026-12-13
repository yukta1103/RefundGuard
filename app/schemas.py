from datetime import datetime

from pydantic import BaseModel, Field

from app.policy import Reason


class OrderItemOut(BaseModel):
    id: int
    sku: str
    name: str
    category: str
    quantity: int
    unit_price_cents: int
    final_sale: bool
    refundable_quantity: int


class OrderOut(BaseModel):
    id: str
    customer_id: str
    status: str
    currency: str
    placed_at: datetime
    expected_delivery_at: datetime | None
    delivered_at: datetime | None
    subtotal_cents: int
    tax_cents: int
    shipping_cents: int
    total_cents: int
    refunded_cents: int
    items: list[OrderItemOut]


class CustomerLookupOut(BaseModel):
    customer_id: str
    name: str
    order_ids: list[str]


class RefundLineIn(BaseModel):
    item_id: int
    quantity: int = Field(gt=0)


class RefundRequestIn(BaseModel):
    order_id: str = Field(min_length=1, max_length=32)
    customer_id: str = Field(min_length=1, max_length=32)
    reason: Reason
    lines: list[RefundLineIn] = Field(default_factory=list, max_length=100)


class ReviewIn(BaseModel):
    reviewer: str = Field(min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=1000)


class RefundOut(BaseModel):
    id: int
    order_id: str
    status: str
    reason: str
    amount_cents: int
    merch_cents: int
    tax_cents: int
    shipping_cents: int
    fee_cents: int
    policy_version: str
    reason_codes: list[str]
    decided_by: str | None
    created_at: datetime
    provider_refund_id: str | None = None
    attempts: int = 0
    last_error: str | None = None
    executed_at: datetime | None = None


class RefundCreateOut(BaseModel):
    decision: dict
    refund: RefundOut | None
    replayed: bool = False  # true when the Idempotency-Key was already used
