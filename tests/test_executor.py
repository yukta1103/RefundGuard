"""Executor: retries, permanent failures, reconciliation, and never paying twice."""

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import Base
from app.models import AuditLog, Order, Refund, RefundStatus
from app.payments import ProviderUnavailable, SimulatedProvider
from app.payments.executor import Executor, ExecutorConfig, idempotency_key_for
from app.schemas import RefundRequestIn
from app.seed import register_sim_charges, seed
from app.services import create_refund, review_refund
from tests.conftest import FIXED_NOW


def mem_engine():
    return create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)


class Env:
    def __init__(self, max_attempts=4):
        self.Session = sessionmaker(bind=mem_engine(), expire_on_commit=False)
        Base.metadata.create_all(self.Session.kw["bind"])
        self.provider = SimulatedProvider(mem_engine())  # the provider's own database
        with self.Session() as s:
            seed(s, now=FIXED_NOW)
            register_sim_charges(s, self.provider)
        self.sleeps: list[float] = []
        self.executor = Executor(
            self.Session,
            self.provider,
            ExecutorConfig(max_attempts=max_attempts, base_delay_s=0.5, jitter=False),
            clock=lambda: FIXED_NOW,
            sleep=self.sleeps.append,
        )

    def refund(self, order_id="ORD-1001", reason="changed_mind", lines=(), key=None) -> Refund:
        body = RefundRequestIn(
            order_id=order_id, customer_id=self.owner(order_id), reason=reason, lines=[dict(l) for l in lines]
        )
        with self.Session() as s:
            _, r, _ = create_refund(s, body, key or f"test-{order_id}-{len(lines)}-{reason}", FIXED_NOW)
            return r

    def owner(self, order_id) -> str:
        with self.Session() as s:
            return s.get(Order, order_id).customer_id

    def get(self, refund_id) -> Refund:
        with self.Session() as s:
            return s.get(Refund, refund_id)

    def events(self, refund_id) -> list[tuple[str, str | None]]:
        with self.Session() as s:
            rows = s.scalars(select(AuditLog).where(AuditLog.actor == "executor").order_by(AuditLog.id))
            return [(a.event, a.payload.get("outcome")) for a in rows if a.payload.get("refund_id") == refund_id]


@pytest.fixture
def env():
    return Env()


def test_happy_path_executes_once(env):
    r = env.refund()
    assert r.status == RefundStatus.approved and r.amount_cents == 2_700

    summary = env.executor.run_once()
    assert summary.executed == [r.id]
    done = env.get(r.id)
    assert done.status == RefundStatus.executed
    assert done.provider_refund_id.startswith("re_sim_")
    assert done.attempts == 1 and done.executed_at is not None and done.last_error is None
    assert env.provider.refunded_cents("ch_sim_ORD-1001") == 2_700
    assert env.events(r.id) == [("payment.attempt", "succeeded"), ("refund.executed", None)]


def test_timeout_then_success(env):
    r = env.refund()
    env.provider.failures.script = ["timeout"]
    assert env.executor.run_once().executed == [r.id]
    done = env.get(r.id)
    assert done.attempts == 2 and done.status == RefundStatus.executed
    assert env.sleeps == [0.5]
    assert env.provider.refunded_cents() == 2_700
    assert env.events(r.id) == [
        ("payment.attempt", "timeout"),
        ("payment.attempt", "succeeded"),
        ("refund.executed", None),
    ]


def test_backoff_is_exponential_on_5xx(env):
    r = env.refund()
    env.provider.failures.script = ["server_error", "server_error", "timeout"]
    env.executor.run_once()
    assert env.get(r.id).status == RefundStatus.executed
    assert env.sleeps == [0.5, 1.0, 2.0]


def test_backoff_is_capped_and_jittered():
    ex = Executor(None, None, ExecutorConfig(base_delay_s=1, max_delay_s=4, jitter=True))
    for attempt, cap in [(1, 1), (2, 2), (3, 4), (10, 4)]:
        d = ex._delay(attempt)
        assert cap / 2 <= d <= cap


def test_permanent_decline_fails_without_retry(env):
    r = env.refund()
    env.provider.failures.script = ["decline"]
    assert env.executor.run_once().failed == [r.id]
    f = env.get(r.id)
    assert f.status == RefundStatus.failed and f.attempts == 1
    assert f.last_error.startswith("refund_declined")
    assert env.sleeps == []
    assert env.provider.refunded_cents() == 0
    assert env.events(r.id) == [
        ("payment.attempt", "refund_declined"),
        ("payment.reconciled", None),
        ("refund.failed", None),
    ]


def test_retries_exhausted_marks_failed(env):
    r = env.refund()
    env.provider.failures.script = ["server_error"] * 4
    assert env.executor.run_once().failed == [r.id]
    f = env.get(r.id)
    assert f.status == RefundStatus.failed and f.attempts == 4
    assert env.sleeps == [0.5, 1.0, 2.0]
    assert env.provider.refunded_cents() == 0


def test_failed_refund_releases_balance(env):
    r = env.refund()
    env.provider.failures.script = ["decline"]
    env.executor.run_once()
    again = env.refund(key="second-attempt")  # items are refundable again
    assert again.status == RefundStatus.approved and again.id != r.id


def test_hidden_success_then_timeouts_reconciles_to_executed(env):
    """Money moved on attempt 1 but every response was lost. Must end executed, paid once."""
    r = env.refund()
    env.provider.failures.script = ["timeout_after_commit", "timeout", "timeout", "timeout"]
    assert env.executor.run_once().executed == [r.id]
    done = env.get(r.id)
    assert done.status == RefundStatus.executed and done.attempts == 4
    assert done.provider_refund_id == env.provider.find_refund(idempotency_key_for(r.id)).provider_refund_id
    assert env.provider.refunded_cents() == 2_700
    assert env.provider.refund_count() == 1
    assert env.events(r.id)[-2:] == [("payment.reconciled", None), ("refund.executed", None)]


def test_reconcile_error_leaves_refund_approved_for_next_run(env, monkeypatch):
    r = env.refund()
    env.provider.failures.script = ["server_error"] * 4

    def boom(key):
        raise ProviderUnavailable("lookup down", code="server_error")

    monkeypatch.setattr(env.provider, "find_refund", boom)
    assert env.executor.run_once().pending == [r.id]
    assert env.get(r.id).status == RefundStatus.approved

    monkeypatch.undo()  # lookup works again: next run reconciles without new attempts
    assert env.executor.run_once().failed == [r.id]
    assert env.provider.calls == 4


def test_running_executor_twice_does_not_double_pay(env):
    r = env.refund()
    first = env.executor.run_once()
    second = env.executor.run_once()
    assert first.executed == [r.id]
    assert second.as_dict() == {"executed": 0, "failed": 0, "pending": 0, "skipped": 0}
    assert env.executor.execute(r.id) == "skipped"  # even when forced
    assert env.provider.calls == 1
    assert env.provider.refunded_cents() == 2_700


def test_crash_after_provider_success_is_recovered_without_double_pay(env):
    """Simulates a worker that got paid by the provider, then died before saving."""
    r = env.refund()
    env.provider.refund(
        charge_id="ch_sim_ORD-1001", amount_cents=2_700, currency="usd", idempotency_key=idempotency_key_for(r.id)
    )
    assert env.get(r.id).status == RefundStatus.approved  # our DB never heard about it

    env.executor.run_once()
    done = env.get(r.id)
    assert done.status == RefundStatus.executed
    assert env.provider.refunded_cents() == 2_700
    assert env.provider.refund_count() == 1


def test_pending_approval_is_not_executed_until_approved(env):
    r = env.refund(order_id="ORD-1002")  # $280 headphones -> ESCALATE
    assert r.status == RefundStatus.pending_approval
    assert env.executor.run_once().as_dict()["executed"] == 0
    assert env.provider.calls == 0

    with env.Session() as s:
        review_refund(s, r.id, "yukta", approve=True, note=None)
    assert env.executor.run_once().executed == [r.id]
    assert env.provider.refunded_cents("ch_sim_ORD-1002") == r.amount_cents


def test_order_without_charge_fails_without_calling_provider(env):
    r = env.refund()
    with env.Session() as s:
        s.get(Order, "ORD-1001").payment_ref = None
        s.commit()
    assert env.executor.run_once().failed == [r.id]
    assert env.get(r.id).last_error.startswith("no_payment_ref")
    assert env.provider.calls == 0


def test_partial_refunds_on_one_order_each_paid_once(env):
    with env.Session() as s:
        item_id = s.get(Order, "ORD-1009").items[0].id
    refunds = [
        env.refund(order_id="ORD-1009", lines=[{"item_id": item_id, "quantity": 2}], key=f"glass-{i}") for i in range(3)
    ]
    assert all(r.status == RefundStatus.approved for r in refunds)
    env.executor.run_once()
    total = sum(r.amount_cents for r in refunds)
    with env.Session() as s:
        order = s.get(Order, "ORD-1009")
        assert total == order.total_cents - order.shipping_cents  # whole order minus shipping (not merchant fault)
    assert env.provider.refunded_cents("ch_sim_ORD-1009") == total
    assert env.provider.refund_count() == 3


def test_refund_api_exposes_execution_fields(client):
    r = client.post(
        "/refunds",
        headers={"Idempotency-Key": "api-exec-fields"},
        json={"order_id": "ORD-1001", "customer_id": "C001", "reason": "changed_mind"},
    ).json()["refund"]
    assert r["attempts"] == 0 and r["provider_refund_id"] is None and r["executed_at"] is None
