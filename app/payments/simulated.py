"""A simulated payment provider that behaves like a real refund API.

It stands in for Stripe so the project runs with no account and no API keys,
while keeping every property the executor has to cope with in production:

- Returns a provider refund id ("re_sim_...").
- Enforces idempotency keys itself: same key + same parameters returns the
  original refund; same key + different parameters is declined.
- Rejects refunds that would take a charge past its original amount.
- Failure injection: timeouts before processing, timeouts AFTER processing
  (the refund happened but the response was lost, the dangerous case),
  5xx errors, permanent declines, and random latency.

State lives in its own tables with its own SQLAlchemy metadata, as if it were
the provider's database. Pass it any engine: the app's database (default) or a
separate one. Because it is persisted, idempotency survives restarts.
"""

from __future__ import annotations

import hashlib
import random
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from app.payments.base import (
    PaymentProvider,
    ProviderDeclined,
    ProviderRefundResult,
    ProviderTimeout,
    ProviderUnavailable,
)


def _now() -> datetime:
    return datetime.now(UTC)


class SimBase(DeclarativeBase):
    """Separate metadata: these tables belong to the 'provider', not the app."""


class SimCharge(SimBase):
    __tablename__ = "sim_provider_charges"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    amount_cents: Mapped[int] = mapped_column(Integer)
    currency: Mapped[str] = mapped_column(String(3))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class SimRefund(SimBase):
    __tablename__ = "sim_provider_refunds"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(255), unique=True)
    fingerprint: Mapped[str] = mapped_column(String(64))  # hash of the request parameters
    charge_id: Mapped[str] = mapped_column(ForeignKey("sim_provider_charges.id"), index=True)
    amount_cents: Mapped[int] = mapped_column(Integer)
    currency: Mapped[str] = mapped_column(String(3))
    status: Mapped[str] = mapped_column(String(16), default="succeeded")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


# Outcomes the failure injector can force on a call.
OK = "ok"
TIMEOUT = "timeout"  # request lost before the provider processed it
TIMEOUT_AFTER_COMMIT = "timeout_after_commit"  # processed, response lost
SERVER_ERROR = "server_error"  # 5xx, not processed
DECLINE = "decline"  # permanent decline of a new refund
OUTCOMES = (OK, TIMEOUT, TIMEOUT_AFTER_COMMIT, SERVER_ERROR, DECLINE)


@dataclass
class FailureConfig:
    """Failure injection. Rates are probabilities per call and must sum to <= 1.

    `script` forces outcomes in order (one per call) before falling back to the
    random rates, which makes "timeout, then success" tests deterministic.
    """

    timeout_rate: float = 0.0
    timeout_after_commit_rate: float = 0.0
    server_error_rate: float = 0.0
    decline_rate: float = 0.0
    latency_ms: tuple[int, int] = (0, 0)
    seed: int | None = None
    script: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        rates = (self.timeout_rate, self.timeout_after_commit_rate, self.server_error_rate, self.decline_rate)
        if any(r < 0 for r in rates) or sum(rates) > 1:
            raise ValueError("failure rates must be >= 0 and sum to <= 1")
        bad = [s for s in self.script if s not in OUTCOMES]
        if bad:
            raise ValueError(f"unknown scripted outcomes: {bad}")


class SimulatedProvider(PaymentProvider):
    name = "simulated"

    def __init__(
        self,
        engine: Engine,
        failures: FailureConfig | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        SimBase.metadata.create_all(engine)  # idempotent
        self._sessions = sessionmaker(bind=engine, expire_on_commit=False)
        self.failures = failures or FailureConfig()
        self._rng = random.Random(self.failures.seed)
        self._sleep = sleep
        self.calls = 0  # number of refund() calls, for tests and reports

    # ---------- setup helpers (a real provider creates charges at checkout) ----------

    def create_charge(self, amount_cents: int, currency: str = "usd", charge_id: str | None = None) -> str:
        """Register a charge. Idempotent on charge_id so seeding can be re-run."""
        if amount_cents <= 0:
            raise ValueError("charge amount must be positive")
        charge_id = charge_id or f"ch_sim_{secrets.token_hex(8)}"
        with self._sessions() as s:
            if s.get(SimCharge, charge_id) is None:
                s.add(SimCharge(id=charge_id, amount_cents=amount_cents, currency=currency.lower()))
                s.commit()
        return charge_id

    def refunded_cents(self, charge_id: str | None = None) -> int:
        """Total money this provider has actually paid out (optionally for one charge)."""
        with self._sessions() as s:
            stmt = select(func.coalesce(func.sum(SimRefund.amount_cents), 0))
            if charge_id is not None:
                stmt = stmt.where(SimRefund.charge_id == charge_id)
            return int(s.scalar(stmt))

    def refund_count(self) -> int:
        with self._sessions() as s:
            return int(s.scalar(select(func.count(SimRefund.id))))

    # ---------- the API ----------

    def _next_outcome(self) -> str:
        f = self.failures
        if f.script:
            return f.script.pop(0)
        r = self._rng.random()
        for outcome, rate in (
            (TIMEOUT, f.timeout_rate),
            (TIMEOUT_AFTER_COMMIT, f.timeout_after_commit_rate),
            (SERVER_ERROR, f.server_error_rate),
            (DECLINE, f.decline_rate),
        ):
            if r < rate:
                return outcome
            r -= rate
        return OK

    @staticmethod
    def _fingerprint(charge_id: str, amount_cents: int, currency: str) -> str:
        return hashlib.sha256(f"{charge_id}|{amount_cents}|{currency.lower()}".encode()).hexdigest()

    @staticmethod
    def _result(row: SimRefund, replayed: bool) -> ProviderRefundResult:
        return ProviderRefundResult(
            provider_refund_id=row.id,
            charge_id=row.charge_id,
            amount_cents=row.amount_cents,
            currency=row.currency,
            status=row.status,
            replayed=replayed,
        )

    def refund(
        self,
        *,
        charge_id: str,
        amount_cents: int,
        currency: str,
        idempotency_key: str,
        metadata: dict | None = None,
    ) -> ProviderRefundResult:
        self.calls += 1
        lo, hi = self.failures.latency_ms
        if hi > 0:
            self._sleep(self._rng.uniform(lo, hi) / 1000)

        outcome = self._next_outcome()
        # Network and server failures happen before the request is processed.
        if outcome == TIMEOUT:
            raise ProviderTimeout("simulated timeout before processing", code="timeout")
        if outcome == SERVER_ERROR:
            raise ProviderUnavailable("simulated 503 from provider", code="server_error")

        result = self._process(charge_id, amount_cents, currency, idempotency_key, inject_decline=outcome == DECLINE)

        if outcome == TIMEOUT_AFTER_COMMIT:
            # The refund is committed, but the caller never hears about it.
            raise ProviderTimeout("simulated timeout after processing", code="timeout")
        return result

    def find_refund(self, idempotency_key: str) -> ProviderRefundResult | None:
        with self._sessions() as s:
            row = s.scalars(select(SimRefund).where(SimRefund.idempotency_key == idempotency_key)).first()
            return self._result(row, replayed=True) if row else None

    def _process(
        self, charge_id: str, amount_cents: int, currency: str, idempotency_key: str, inject_decline: bool
    ) -> ProviderRefundResult:
        if not idempotency_key:
            raise ProviderDeclined("idempotency key is required", code="missing_idempotency_key")
        fp = self._fingerprint(charge_id, amount_cents, currency)

        with self._sessions() as s:
            # 1. Idempotency first: a known key never moves money again.
            existing = s.scalars(select(SimRefund).where(SimRefund.idempotency_key == idempotency_key)).first()
            if existing is not None:
                return self._replay(existing, fp)

            if inject_decline:
                raise ProviderDeclined("simulated permanent decline", code="refund_declined")

            # 2. Validate against the original charge (row lock on Postgres).
            if amount_cents <= 0:
                raise ProviderDeclined("refund amount must be positive", code="invalid_amount")
            charge = s.get(SimCharge, charge_id, with_for_update=True)
            if charge is None:
                raise ProviderDeclined(f"no such charge: {charge_id}", code="charge_not_found")
            if currency.lower() != charge.currency:
                raise ProviderDeclined("currency does not match charge", code="currency_mismatch")
            already = s.scalar(
                select(func.coalesce(func.sum(SimRefund.amount_cents), 0)).where(SimRefund.charge_id == charge_id)
            )
            if already + amount_cents > charge.amount_cents:
                raise ProviderDeclined(
                    f"refund of {amount_cents} exceeds remaining {charge.amount_cents - already} on {charge_id}",
                    code="amount_exceeds_charge",
                )

            # 3. Record it.
            row = SimRefund(
                id=f"re_sim_{secrets.token_hex(10)}",
                idempotency_key=idempotency_key,
                fingerprint=fp,
                charge_id=charge_id,
                amount_cents=amount_cents,
                currency=charge.currency,
            )
            s.add(row)
            try:
                s.commit()
            except IntegrityError:
                # A concurrent call with the same key won; behave as a replay.
                s.rollback()
                winner = s.scalars(select(SimRefund).where(SimRefund.idempotency_key == idempotency_key)).one()
                return self._replay(winner, fp)
            return self._result(row, replayed=False)

    def _replay(self, row: SimRefund, fingerprint: str) -> ProviderRefundResult:
        if row.fingerprint != fingerprint:
            raise ProviderDeclined(
                "idempotency key was already used with different parameters", code="idempotency_key_reused"
            )
        return self._result(row, replayed=True)
