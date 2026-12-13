"""Unit tests for the policy engine. One test per rule or edge case."""

import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from app.policy import (
    DEFAULT_POLICY,
    Code,
    CustomerHistory,
    Outcome,
    PolicyItem,
    PolicyOrder,
    Reason,
    RefundRequest,
    RequestLine,
    evaluate,
)

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def days_ago(n: float) -> datetime:
    return NOW - timedelta(days=n)


def make_order(**kw) -> PolicyOrder:
    base = dict(
        id="O1",
        customer_id="C1",
        status="delivered",
        placed_at=days_ago(10),
        expected_delivery_at=days_ago(5),
        delivered_at=days_ago(5),
        tax_cents=800,
        shipping_cents=500,
        items=(
            PolicyItem(1, "A", "apparel", 2, 2500),
            PolicyItem(2, "B", "home", 1, 5000),
        ),
    )
    base.update(kw)
    return PolicyOrder(**base)


def req(reason=Reason.changed_mind, lines=(), customer="C1") -> RefundRequest:
    return RefundRequest("O1", customer, reason, tuple(RequestLine(*l) for l in lines))


# ---------- happy paths ----------


def test_full_refund_changed_mind_approves_without_shipping():
    d = evaluate(make_order(), req(), NOW)
    assert d.outcome == Outcome.APPROVE
    assert d.merch_cents == 10_000
    assert d.tax_cents == 800
    assert d.shipping_cents == 0  # customer's choice: shipping not refunded
    assert d.amount_cents == 10_800


def test_merchant_fault_refunds_shipping():
    d = evaluate(make_order(), req(Reason.damaged), NOW)
    assert d.outcome == Outcome.APPROVE
    assert d.shipping_cents == 500
    assert Code.SHIPPING_REFUNDED in d.codes
    assert d.amount_cents == 11_300


def test_partial_line_refund_prorates_tax():
    d = evaluate(make_order(), req(lines=[(1, 1)]), NOW)
    assert d.merch_cents == 2500
    assert d.tax_cents == 200  # 800 * 2500 / 10000
    assert d.amount_cents == 2700


# ---------- hard denials ----------


def test_identity_mismatch_denied_and_leaks_nothing():
    d = evaluate(make_order(), req(customer="C999"), NOW)
    assert d.outcome == Outcome.DENY
    assert d.codes == (Code.IDENTITY_MISMATCH,)
    assert d.amount_cents == 0 and d.facts == {} and d.lines == ()


def test_cancelled_order_denied():
    d = evaluate(make_order(status="cancelled"), req(), NOW)
    assert d.outcome == Outcome.DENY and Code.ORDER_CANCELLED in d.codes


def test_not_delivered_denied_for_non_delivery_reason():
    d = evaluate(make_order(status="shipped", delivered_at=None), req(), NOW)
    assert d.outcome == Outcome.DENY and Code.NOT_DELIVERED in d.codes


def test_change_of_mind_window_boundary():
    order = make_order(delivered_at=days_ago(30))
    assert evaluate(order, req(), NOW).outcome == Outcome.APPROVE  # exactly at the edge is allowed
    order = make_order(delivered_at=days_ago(30.01))
    d = evaluate(order, req(), NOW)
    assert d.outcome == Outcome.DENY and Code.WINDOW_EXPIRED in d.codes
    assert d.facts["window_days"] == 30


def test_merchant_fault_has_longer_window():
    order = make_order(delivered_at=days_ago(45))
    assert evaluate(order, req(Reason.changed_mind), NOW).outcome == Outcome.DENY
    assert evaluate(order, req(Reason.defective), NOW).outcome == Outcome.APPROVE
    assert evaluate(make_order(delivered_at=days_ago(61)), req(Reason.defective), NOW).outcome == Outcome.DENY


def test_fully_refunded_order_denied():
    order = make_order(refunded_qty={1: 2, 2: 1}, refunded_merch_cents=10_000, refunded_total_cents=10_800)
    d = evaluate(order, req(), NOW)
    assert d.outcome == Outcome.DENY and Code.NOTHING_REFUNDABLE in d.codes


# ---------- final sale ----------


def test_final_sale_excluded_on_change_of_mind_but_rest_refunded():
    order = make_order(
        items=(PolicyItem(1, "A", "apparel", 1, 3000), PolicyItem(2, "B", "apparel", 1, 1000, final_sale=True))
    )
    d = evaluate(order, req(), NOW)
    assert d.outcome == Outcome.APPROVE
    assert d.merch_cents == 3000
    assert Code.FINAL_SALE_EXCLUDED in d.codes
    assert [l.eligible for l in d.lines] == [True, False]


def test_only_final_sale_requested_is_denied():
    order = make_order(items=(PolicyItem(1, "A", "apparel", 1, 3000, final_sale=True),))
    d = evaluate(order, req(), NOW)
    assert d.outcome == Outcome.DENY and Code.FINAL_SALE in d.codes


def test_final_sale_refundable_when_damaged():
    order = make_order(items=(PolicyItem(1, "A", "apparel", 1, 3000, final_sale=True),))
    assert evaluate(order, req(Reason.damaged), NOW).outcome == Outcome.APPROVE


# ---------- invalid requests (agent should clarify, not deny) ----------


@pytest.mark.parametrize(
    "lines,code",
    [
        ([(99, 1)], Code.ITEM_NOT_IN_ORDER),
        ([(1, 0)], Code.BAD_QUANTITY),
        ([(1, -3)], Code.BAD_QUANTITY),
        ([(1, 3)], Code.QTY_EXCEEDS_REMAINING),
        ([(1, 1), (1, 1)], Code.DUPLICATE_LINE),
    ],
)
def test_invalid_lines(lines, code):
    d = evaluate(make_order(), req(lines=lines), NOW)
    assert d.outcome == Outcome.INVALID and code in d.codes


def test_qty_check_accounts_for_prior_refunds():
    order = make_order(refunded_qty={1: 1}, refunded_merch_cents=2500, refunded_total_cents=2700)
    d = evaluate(order, req(lines=[(1, 2)]), NOW)
    assert d.outcome == Outcome.INVALID and d.facts["remaining"] == 1


# ---------- restocking fee ----------


def test_restocking_fee_on_electronics_change_of_mind_only():
    order = make_order(items=(PolicyItem(1, "TV", "electronics", 1, 10_000),), tax_cents=800)
    d = evaluate(order, req(), NOW)
    assert d.fee_cents == 1500 and Code.RESTOCKING_FEE in d.codes
    assert d.amount_cents == 10_000 - 1500 + 800
    assert evaluate(order, req(Reason.defective), NOW).fee_cents == 0


# ---------- not received ----------


def test_not_received_too_early():
    order = make_order(status="shipped", delivered_at=None, expected_delivery_at=days_ago(2))
    d = evaluate(order, req(Reason.not_received), NOW)
    assert d.outcome == Outcome.DENY and Code.NOT_RECEIVED_TOO_EARLY in d.codes
    assert "not_received_claimable_from" in d.facts


def test_not_received_after_grace_refunds_everything_including_shipping():
    order = make_order(status="shipped", delivered_at=None, expected_delivery_at=days_ago(8))
    d = evaluate(order, req(Reason.not_received), NOW)
    assert d.outcome == Outcome.APPROVE
    assert d.amount_cents == 10_000 + 800 + 500


def test_not_received_but_carrier_says_delivered_escalates():
    d = evaluate(make_order(), req(Reason.not_received), NOW)
    assert d.outcome == Outcome.ESCALATE and Code.DELIVERY_DISPUTE in d.codes


def test_not_received_without_expected_date_uses_placed_at():
    order = make_order(status="placed", delivered_at=None, expected_delivery_at=None, placed_at=days_ago(3))
    assert evaluate(order, req(Reason.not_received), NOW).outcome == Outcome.DENY


# ---------- escalation ----------


def test_over_auto_limit_escalates_with_amount_computed():
    order = make_order(items=(PolicyItem(1, "A", "home", 1, 25_000),), tax_cents=0)
    d = evaluate(order, req(), NOW)
    assert d.outcome == Outcome.ESCALATE and Code.OVER_AUTO_LIMIT in d.codes
    assert d.amount_cents == 25_000


def test_auto_limit_boundary():
    order = make_order(items=(PolicyItem(1, "A", "home", 1, DEFAULT_POLICY.auto_approve_limit_cents),), tax_cents=0)
    assert evaluate(order, req(), NOW).outcome == Outcome.APPROVE


def test_frequent_refunder_escalates():
    d = evaluate(make_order(), req(), NOW, CustomerHistory(refunds_last_90d=3))
    assert d.outcome == Outcome.ESCALATE and Code.FREQUENT_REFUNDER in d.codes


def test_subjective_reason_always_escalates():
    d = evaluate(make_order(), req(Reason.not_as_described), NOW)
    assert d.outcome == Outcome.ESCALATE and Code.SUBJECTIVE_REASON in d.codes


def test_policy_is_configurable():
    strict = replace(DEFAULT_POLICY, auto_approve_limit_cents=100, version="test")
    d = evaluate(make_order(), req(), NOW, policy=strict)
    assert d.outcome == Outcome.ESCALATE and d.policy_version == "test"


def test_naive_datetimes_treated_as_utc():
    order = make_order(delivered_at=days_ago(5).replace(tzinfo=None))
    assert evaluate(order, req(), NOW.replace(tzinfo=None)).outcome == Outcome.APPROVE


# ---------- money invariants (randomized) ----------


def _apply(order: PolicyOrder, d) -> PolicyOrder:
    rq = dict(order.refunded_qty)
    for l in d.lines:
        if l.eligible:
            rq[l.item_id] = rq.get(l.item_id, 0) + l.quantity
    return replace(
        order,
        refunded_qty=rq,
        refunded_merch_cents=order.refunded_merch_cents + d.merch_cents,
        refunded_total_cents=order.refunded_total_cents + d.amount_cents,
        shipping_refunded=order.shipping_refunded or d.shipping_cents > 0,
    )


@pytest.mark.parametrize("seed", range(200))
def test_sequential_partial_refunds_sum_exactly_to_total(seed):
    """Refund an order piece by piece in random order: totals must match to the cent."""
    rng = random.Random(seed)
    items = tuple(
        PolicyItem(i, f"S{i}", "home", rng.randint(1, 5), rng.randint(99, 20_000)) for i in range(1, rng.randint(2, 6))
    )
    order = make_order(items=items, tax_cents=rng.randint(0, 5000), shipping_cents=rng.randint(0, 1500))
    big = replace(DEFAULT_POLICY, auto_approve_limit_cents=10**9)
    total = 0
    while True:
        remaining = [(i.id, i.quantity - order.refunded_qty.get(i.id, 0)) for i in items]
        remaining = [(iid, q) for iid, q in remaining if q > 0]
        if not remaining:
            break
        iid, q = rng.choice(remaining)
        d = evaluate(order, req(Reason.damaged, [(iid, rng.randint(1, q))]), NOW, policy=big)
        assert d.outcome == Outcome.APPROVE
        assert d.amount_cents > 0
        total += d.amount_cents
        order = _apply(order, d)
        assert order.refunded_total_cents <= order.total_cents
    assert total == order.total_cents
    assert evaluate(order, req(Reason.damaged), NOW).outcome == Outcome.DENY
