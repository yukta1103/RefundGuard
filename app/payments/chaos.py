# ruff: noqa: E402
"""Chaos harness: many refunds, injected provider failures, exact money accounting.

Builds N synthetic orders (one customer each, so no frequent-refunder escalation),
asks the real policy engine for a refund on each (via services.create_refund, so
amounts come from policy, never from here), runs the executor against a
SimulatedProvider with failure injection, and reconciles three ledgers:

  approved   sum of refund amounts the policy approved
  executed   sum of refunds our database marked executed
  paid       sum of money the provider actually moved

Run: python -m app.payments.chaos --refunds 100 --failure-rate 0.3 --seed 42
"""

from __future__ import annotations

import os

# Self-contained: everything runs on in-memory SQLite. Set before app imports so
# the global engine in app.db does not try to reach Postgres.
os.environ.setdefault("RG_DATABASE_URL", "sqlite://")

import argparse
import random
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import Base
from app.models import AuditLog, Customer, Order, OrderItem, OrderStatus, Refund, RefundStatus
from app.money import format_cents
from app.payments.executor import Executor, ExecutorConfig, idempotency_key_for
from app.payments.simulated import FailureConfig, SimulatedProvider
from app.schemas import RefundRequestIn
from app.seed import register_sim_charges
from app.services import create_refund

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
REASONS = ("changed_mind", "damaged", "defective", "wrong_item")
CATEGORIES = ("apparel", "home", "books", "office")


@dataclass
class ChaosResult:
    refunds: int
    approved_cents: int
    executed_cents: int
    paid_cents: int
    executed: int
    failed: int
    pending: int
    provider_calls: int
    provider_refunds: int
    attempt_outcomes: dict[str, int]
    executed_via_reconcile: int  # paid, every response lost; caught by find_refund before marking failed
    double_paid: list[int]  # refund ids the provider paid more than once
    mismatched: list[int]  # refund ids whose DB status disagrees with what the provider paid

    @property
    def injected_failures(self) -> int:
        return sum(v for k, v in self.attempt_outcomes.items() if k != "succeeded")

    def report(self) -> str:
        d = format_cents
        return "\n".join(
            [
                f"refunds approved by policy : {self.refunds}",
                f"total approved             : {d(self.approved_cents)}",
                f"total executed (our DB)    : {d(self.executed_cents)}",
                f"total paid (provider)      : {d(self.paid_cents)}",
                f"executed / failed / pending: {self.executed} / {self.failed} / {self.pending}",
                f"provider calls             : {self.provider_calls} for {self.provider_refunds} refunds",
                f"attempt outcomes           : {dict(sorted(self.attempt_outcomes.items()))}",
                f"injected failures          : {self.injected_failures}",
                f"executed via reconciliation: {self.executed_via_reconcile}",
                f"double payments            : {len(self.double_paid)}",
                f"DB vs provider mismatches  : {len(self.mismatched)}",
            ]
        )


def _build_orders(session, n: int, rng: random.Random) -> list[str]:
    ids = []
    for i in range(n):
        cid = f"CX{i:04d}"
        session.add(Customer(id=cid, email=f"chaos{i}@example.com", name=f"Chaos {i}"))
        items = [
            OrderItem(
                sku=f"SKU-{i}-{j}",
                name=f"Item {j}",
                category=rng.choice(CATEGORIES),
                quantity=rng.randint(1, 3),
                unit_price_cents=rng.randint(299, 2_999),
            )
            for j in range(rng.randint(1, 3))
        ]
        subtotal = sum(it.quantity * it.unit_price_cents for it in items)
        delivered = NOW - timedelta(days=rng.randint(1, 25))
        oid = f"CH-{i:04d}"
        session.add(
            Order(
                id=oid,
                customer_id=cid,
                status=OrderStatus.delivered,
                placed_at=delivered - timedelta(days=4),
                expected_delivery_at=delivered,
                delivered_at=delivered,
                tax_cents=subtotal * rng.choice((0, 625, 825, 1_000)) // 10_000,
                shipping_cents=rng.choice((0, 499, 799)),
                payment_ref=f"ch_sim_{oid}",
                items=items,
            )
        )
        ids.append(oid)
    session.commit()
    return ids


def run_chaos(
    n_refunds: int = 100,
    seed: int = 42,
    failure_rate: float = 0.3,
    decline_share: float = 0.0,
    max_attempts: int = 6,
) -> ChaosResult:
    """Run the scenario. `failure_rate` is split across timeout-before, timeout-after-commit
    and 5xx; `decline_share` of it (0..1) becomes permanent declines instead."""
    rng = random.Random(seed)
    transient = failure_rate * (1 - decline_share)
    failures = FailureConfig(
        timeout_rate=transient / 3,
        timeout_after_commit_rate=transient / 3,
        server_error_rate=transient / 3,
        decline_rate=failure_rate * decline_share,
        seed=seed,
    )

    def mem():
        return create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    Session = sessionmaker(bind=mem(), expire_on_commit=False)
    Base.metadata.create_all(Session.kw["bind"])
    provider = SimulatedProvider(mem(), failures)  # its own database; create_charge is never failure-injected

    refund_ids: list[int] = []
    with Session() as s:
        # Build orders until the policy has approved n refunds (a few may escalate on amount).
        order_ids = _build_orders(s, int(n_refunds * 1.5) + 10, rng)
        register_sim_charges(s, provider)
        for oid in order_ids:
            if len(refund_ids) == n_refunds:
                break
            order = s.get(Order, oid)
            lines = []
            if rng.random() < 0.4:  # some partial refunds
                it = rng.choice(order.items)
                lines = [{"item_id": it.id, "quantity": rng.randint(1, it.quantity)}]
            body = RefundRequestIn(order_id=oid, customer_id=order.customer_id, reason=rng.choice(REASONS), lines=lines)
            _, refund, _ = create_refund(s, body, f"chaos-{oid}", NOW)
            if refund is not None and refund.status == RefundStatus.approved:
                refund_ids.append(refund.id)
    if len(refund_ids) < n_refunds:
        raise RuntimeError(f"only {len(refund_ids)} refunds approved; build more orders")

    executor = Executor(
        Session,
        provider,
        ExecutorConfig(max_attempts=max_attempts, jitter=True),
        clock=lambda: NOW,
        sleep=lambda _: None,  # backoff is computed, not waited on
        rng=random.Random(seed),
    )
    executor.run_once()
    executor.run_once()  # a second pass must change nothing

    with Session() as s:
        refunds = list(s.scalars(select(Refund).where(Refund.id.in_(refund_ids))))
        outcomes = Counter(
            a.payload.get("outcome") for a in s.scalars(select(AuditLog).where(AuditLog.event == "payment.attempt"))
        )
        via_reconcile = sum(
            a.payload.get("via") == "reconcile"
            for a in s.scalars(select(AuditLog).where(AuditLog.event == "refund.executed"))
        )

    double_paid, mismatched = [], []
    for r in refunds:
        found = provider.find_refund(idempotency_key_for(r.id))
        paid_for_this = provider.refunded_cents(f"ch_sim_{r.order_id}")
        if paid_for_this > r.amount_cents:
            double_paid.append(r.id)
        expected = r.amount_cents if r.status == RefundStatus.executed else 0
        if paid_for_this != expected or (r.status == RefundStatus.executed) != (found is not None):
            mismatched.append(r.id)

    return ChaosResult(
        refunds=len(refunds),
        approved_cents=sum(r.amount_cents for r in refunds),
        executed_cents=sum(r.amount_cents for r in refunds if r.status == RefundStatus.executed),
        paid_cents=provider.refunded_cents(),
        executed=sum(r.status == RefundStatus.executed for r in refunds),
        failed=sum(r.status == RefundStatus.failed for r in refunds),
        pending=sum(r.status == RefundStatus.approved for r in refunds),
        provider_calls=provider.calls,
        provider_refunds=provider.refund_count(),
        attempt_outcomes=dict(outcomes),
        executed_via_reconcile=via_reconcile,
        double_paid=double_paid,
        mismatched=mismatched,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--refunds", type=int, default=100)
    p.add_argument("--failure-rate", type=float, default=0.3)
    p.add_argument("--decline-share", type=float, default=0.0, help="fraction of failures that are permanent")
    p.add_argument("--max-attempts", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    print(run_chaos(a.refunds, a.seed, a.failure_rate, a.decline_share, a.max_attempts).report())


if __name__ == "__main__":
    main()
