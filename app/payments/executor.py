"""Refund executor: moves `approved` refunds to `executed` or `failed`.

Money safety rests on three rules:

1. One idempotency key per refund, forever: f"refund-{refund.id}". Every retry,
   every executor run, every concurrent worker sends the same key, so the
   provider can never pay the same refund twice.
2. Only `approved` refunds are sent, and the status is re-checked under a row
   lock before every attempt. Running the executor twice is a no-op.
3. A refund is only marked `failed` once we KNOW no money moved. A timeout
   means "outcome unknown", so after the last attempt the executor asks the
   provider (find_refund) before giving up. This matters because `failed`
   releases the order's refundable balance; marking a refund failed when the
   provider actually paid it would let the same items be refunded again.

State machine (per refund):

    approved --attempt ok--------------------------> executed
    approved --timeout / 5xx, attempts left--------> approved (backoff, retry)
    approved --declined----------------------------> reconcile
    approved --timeout / 5xx, attempts exhausted---> reconcile
    reconcile --provider has a refund for the key--> executed
    reconcile --provider has none------------------> failed
    reconcile --lookup itself errors---------------> approved (next run reconciles again)

Every attempt and every transition writes an audit_log row.

Run: python -m app.payments.executor            (one pass)
     python -m app.payments.executor --loop     (poll every few seconds)
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.models import Order, Refund, RefundStatus, utcnow
from app.payments.base import PaymentProvider, ProviderDeclined, ProviderError, ProviderRefundResult
from app.services import audit

ACTOR = "executor"


def idempotency_key_for(refund_id: int) -> str:
    return f"refund-{refund_id}"


@dataclass
class ExecutorConfig:
    max_attempts: int = 5
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0
    jitter: bool = True  # randomize each delay in [delay/2, delay] so workers don't retry in lockstep


@dataclass
class RunSummary:
    executed: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)
    pending: list[int] = field(default_factory=list)  # still approved (reconciliation could not complete)
    skipped: list[int] = field(default_factory=list)  # no longer approved, or locked by another worker

    def as_dict(self) -> dict:
        return {k: len(v) for k, v in self.__dict__.items()}


class Executor:
    def __init__(
        self,
        session_factory: sessionmaker,
        provider: PaymentProvider,
        config: ExecutorConfig | None = None,
        clock: Callable[[], datetime] = utcnow,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ):
        self.sessions = session_factory
        self.provider = provider
        self.config = config or ExecutorConfig()
        self.clock = clock
        self.sleep = sleep
        self.rng = rng or random.Random()

    # ---------- public ----------

    def run_once(self, limit: int | None = None) -> RunSummary:
        """Process every refund currently in `approved`."""
        with self.sessions() as s:
            stmt = select(Refund.id).where(Refund.status == RefundStatus.approved).order_by(Refund.id)
            if limit:
                stmt = stmt.limit(limit)
            ids = list(s.scalars(stmt))
        summary = RunSummary()
        for refund_id in ids:
            result = self.execute(refund_id)
            getattr(summary, result).append(refund_id)
        return summary

    def execute(self, refund_id: int) -> str:
        """Drive one refund as far as it can go. Returns executed | failed | pending | skipped."""
        cfg = self.config
        key = idempotency_key_for(refund_id)
        while True:
            with self.sessions() as s:
                refund = self._lock(s, refund_id)
                if refund is None or refund.status != RefundStatus.approved:
                    return "skipped"
                if (refund.attempts or 0) >= cfg.max_attempts:
                    return self._reconcile(s, refund, key)

                order = s.get(Order, refund.order_id)
                if not order.payment_ref:
                    audit(
                        s,
                        ACTOR,
                        "payment.attempt",
                        refund.order_id,
                        {"refund_id": refund.id, "outcome": "no_payment_ref"},
                    )
                    return self._finish_failed(s, refund, "no_payment_ref: order has no charge to refund")

                refund.attempts = (refund.attempts or 0) + 1
                attempt = refund.attempts
                started = time.perf_counter()
                try:
                    result = self.provider.refund(
                        charge_id=order.payment_ref,
                        amount_cents=refund.amount_cents,
                        currency=order.currency,
                        idempotency_key=key,
                        metadata={"refund_id": str(refund.id), "order_id": refund.order_id},
                    )
                except ProviderError as e:
                    latency_ms = round((time.perf_counter() - started) * 1000, 1)
                    refund.last_error = f"{e.code}: {e}"[:255]
                    audit(
                        s,
                        ACTOR,
                        "payment.attempt",
                        refund.order_id,
                        {
                            "refund_id": refund.id,
                            "attempt": attempt,
                            "idempotency_key": key,
                            "outcome": e.code,
                            "retryable": e.retryable,
                            "error": str(e),
                            "latency_ms": latency_ms,
                        },
                    )
                    if isinstance(e, ProviderDeclined) or attempt >= cfg.max_attempts:
                        # A decline is normally final, but reconcile anyway: a decline on a
                        # retry (e.g. after an unseen success) must not hide a real payment.
                        return self._reconcile(s, refund, key)
                    s.commit()
                    delay = self._delay(attempt)
                else:
                    latency_ms = round((time.perf_counter() - started) * 1000, 1)
                    audit(
                        s,
                        ACTOR,
                        "payment.attempt",
                        refund.order_id,
                        {
                            "refund_id": refund.id,
                            "attempt": attempt,
                            "idempotency_key": key,
                            "outcome": "succeeded",
                            "provider_refund_id": result.provider_refund_id,
                            "replayed": result.replayed,
                            "latency_ms": latency_ms,
                        },
                    )
                    return self._finish_executed(s, refund, result, via="attempt")
            self.sleep(delay)

    # ---------- internals ----------

    @staticmethod
    def _lock(s: Session, refund_id: int) -> Refund | None:
        # skip_locked: another worker already holds this refund, so leave it alone.
        # SQLite ignores FOR UPDATE; tests run single-worker.
        stmt = select(Refund).where(Refund.id == refund_id).with_for_update(skip_locked=True)
        return s.scalars(stmt).first()

    def _delay(self, attempt: int) -> float:
        d = min(self.config.max_delay_s, self.config.base_delay_s * 2 ** (attempt - 1))
        return self.rng.uniform(d / 2, d) if self.config.jitter else d

    def _reconcile(self, s: Session, refund: Refund, key: str) -> str:
        try:
            found = self.provider.find_refund(key)
        except ProviderError as e:
            audit(
                s,
                ACTOR,
                "payment.reconcile_error",
                refund.order_id,
                {"refund_id": refund.id, "idempotency_key": key, "error": f"{e.code}: {e}"},
            )
            s.commit()
            return "pending"  # stays approved; the next run reconciles again
        audit(
            s,
            ACTOR,
            "payment.reconciled",
            refund.order_id,
            {
                "refund_id": refund.id,
                "idempotency_key": key,
                "found": found is not None,
                "provider_refund_id": found.provider_refund_id if found else None,
            },
        )
        if found is not None:
            if found.amount_cents != refund.amount_cents:
                # Should be impossible (the provider fingerprints the key), so fail loudly.
                raise AssertionError(f"provider paid {found.amount_cents}, refund {refund.id} is {refund.amount_cents}")
            return self._finish_executed(s, refund, found, via="reconcile")
        return self._finish_failed(s, refund, refund.last_error or "failed")

    def _finish_executed(self, s: Session, refund: Refund, result: ProviderRefundResult, via: str) -> str:
        refund.status = RefundStatus.executed
        refund.provider_refund_id = result.provider_refund_id
        refund.executed_at = self.clock()
        refund.last_error = None
        audit(
            s,
            ACTOR,
            "refund.executed",
            refund.order_id,
            {
                "refund_id": refund.id,
                "provider_refund_id": result.provider_refund_id,
                "amount_cents": result.amount_cents,
                "attempts": refund.attempts,
                "via": via,
            },
        )
        s.commit()
        return "executed"

    def _finish_failed(self, s: Session, refund: Refund, error: str) -> str:
        refund.status = RefundStatus.failed
        refund.last_error = error[:255]
        audit(
            s,
            ACTOR,
            "refund.failed",
            refund.order_id,
            {"refund_id": refund.id, "attempts": refund.attempts, "error": refund.last_error},
        )
        s.commit()
        return "failed"


def main() -> None:
    from app.db import SessionLocal
    from app.payments import get_provider

    parser = argparse.ArgumentParser(description="Execute approved refunds against the payment provider.")
    parser.add_argument("--loop", action="store_true", help="keep polling for approved refunds")
    parser.add_argument("--interval", type=float, default=5.0, help="seconds between polls with --loop")
    parser.add_argument("--max-attempts", type=int, default=ExecutorConfig.max_attempts)
    args = parser.parse_args()

    executor = Executor(SessionLocal, get_provider(), ExecutorConfig(max_attempts=args.max_attempts))
    while True:
        summary = executor.run_once()
        print(f"{utcnow().isoformat()} {summary.as_dict()}", flush=True)
        if not args.loop:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
