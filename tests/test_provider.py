"""SimulatedProvider behaves like a real refund API: ids, idempotency, charge caps, failures."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.payments import (
    FailureConfig,
    ProviderDeclined,
    ProviderTimeout,
    ProviderUnavailable,
    SimulatedProvider,
)
from app.payments.stripe import StripeProvider


def mem_engine():
    return create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)


@pytest.fixture
def provider():
    p = SimulatedProvider(mem_engine())
    p.create_charge(10_000, charge_id="ch_1")
    return p


def refund(p, key="k1", amount=2_500, charge="ch_1"):
    return p.refund(charge_id=charge, amount_cents=amount, currency="usd", idempotency_key=key)


def test_refund_returns_provider_id(provider):
    r = refund(provider)
    assert r.provider_refund_id.startswith("re_sim_")
    assert (r.amount_cents, r.charge_id, r.status, r.replayed) == (2_500, "ch_1", "succeeded", False)
    assert provider.refunded_cents() == 2_500


def test_same_key_returns_original_and_moves_no_money(provider):
    first = refund(provider)
    second = refund(provider)
    assert second.provider_refund_id == first.provider_refund_id
    assert second.replayed is True
    assert provider.refunded_cents() == 2_500
    assert provider.refund_count() == 1


def test_same_key_different_params_is_declined(provider):
    refund(provider, amount=2_500)
    with pytest.raises(ProviderDeclined) as e:
        refund(provider, amount=3_000)
    assert e.value.code == "idempotency_key_reused"
    assert provider.refunded_cents() == 2_500


def test_rejects_refund_exceeding_charge(provider):
    with pytest.raises(ProviderDeclined) as e:
        refund(provider, amount=10_001)
    assert e.value.code == "amount_exceeds_charge"
    assert provider.refunded_cents() == 0


def test_rejects_cumulative_refunds_exceeding_charge(provider):
    refund(provider, key="a", amount=6_000)
    refund(provider, key="b", amount=4_000)  # exactly the charge: fine
    with pytest.raises(ProviderDeclined) as e:
        refund(provider, key="c", amount=1)
    assert e.value.code == "amount_exceeds_charge"
    assert provider.refunded_cents("ch_1") == 10_000


@pytest.mark.parametrize(
    ("charge", "amount", "code"),
    [("ch_missing", 100, "charge_not_found"), ("ch_1", 0, "invalid_amount"), ("ch_1", -5, "invalid_amount")],
)
def test_invalid_requests_are_declined(provider, charge, amount, code):
    with pytest.raises(ProviderDeclined) as e:
        refund(provider, charge=charge, amount=amount)
    assert e.value.code == code


def test_currency_mismatch_is_declined(provider):
    with pytest.raises(ProviderDeclined) as e:
        provider.refund(charge_id="ch_1", amount_cents=100, currency="eur", idempotency_key="k")
    assert e.value.code == "currency_mismatch"


def test_idempotency_survives_restart(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'provider.db'}")
    p1 = SimulatedProvider(engine)
    p1.create_charge(5_000, charge_id="ch_1")
    first = refund(p1, amount=1_000)

    p2 = SimulatedProvider(engine)  # "restart": fresh object, same database
    second = refund(p2, amount=1_000)
    assert second.provider_refund_id == first.provider_refund_id
    assert second.replayed is True
    assert p2.refunded_cents() == 1_000
    engine.dispose()


def test_create_charge_is_idempotent(provider):
    provider.create_charge(99_999, charge_id="ch_1")  # does not overwrite
    with pytest.raises(ProviderDeclined):
        refund(provider, amount=10_001)


# ---------- failure injection ----------


def test_timeout_before_processing_moves_no_money(provider):
    provider.failures.script = ["timeout"]
    with pytest.raises(ProviderTimeout):
        refund(provider)
    assert provider.refunded_cents() == 0
    r = refund(provider)  # retry with the same key succeeds
    assert r.replayed is False
    assert provider.refunded_cents() == 2_500


def test_timeout_after_commit_then_retry_is_a_replay(provider):
    """The dangerous case: money moved but the caller saw a timeout."""
    provider.failures.script = ["timeout_after_commit"]
    with pytest.raises(ProviderTimeout):
        refund(provider)
    assert provider.refunded_cents() == 2_500  # it did happen
    r = refund(provider)  # retry with the same key must not pay again
    assert r.replayed is True
    assert provider.refunded_cents() == 2_500


def test_server_error_is_retryable_and_moves_no_money(provider):
    provider.failures.script = ["server_error"]
    with pytest.raises(ProviderUnavailable) as e:
        refund(provider)
    assert e.value.retryable
    assert provider.refunded_cents() == 0


def test_injected_decline_is_permanent_and_moves_no_money(provider):
    provider.failures.script = ["decline"]
    with pytest.raises(ProviderDeclined) as e:
        refund(provider)
    assert not e.value.retryable
    assert provider.refunded_cents() == 0


def test_injected_decline_does_not_break_replay(provider):
    first = refund(provider)
    provider.failures.script = ["decline"]
    assert refund(provider).provider_refund_id == first.provider_refund_id


def test_random_failures_are_seeded_and_roughly_match_rates():
    def run(seed):
        p = SimulatedProvider(mem_engine(), FailureConfig(timeout_rate=0.2, server_error_rate=0.1, seed=seed))
        p.create_charge(10**9, charge_id="ch")
        out = []
        for i in range(1_000):
            try:
                refund(p, key=f"k{i}", amount=1, charge="ch")
                out.append("ok")
            except ProviderTimeout:
                out.append("timeout")
            except ProviderUnavailable:
                out.append("5xx")
        return out

    a, b = run(7), run(7)
    assert a == b  # deterministic for a given seed
    assert 150 < a.count("timeout") < 250
    assert 60 < a.count("5xx") < 140


def test_latency_uses_injected_sleep():
    slept = []
    p = SimulatedProvider(mem_engine(), FailureConfig(latency_ms=(50, 100), seed=1), sleep=slept.append)
    p.create_charge(1_000, charge_id="ch")
    refund(p, amount=10, charge="ch")
    assert len(slept) == 1 and 0.05 <= slept[0] <= 0.1


@pytest.mark.parametrize(
    "cfg",
    [
        {"timeout_rate": 0.6, "server_error_rate": 0.5},
        {"decline_rate": -0.1},
        {"script": ["explode"]},
    ],
)
def test_bad_failure_config_rejected(cfg):
    with pytest.raises(ValueError):
        FailureConfig(**cfg)


def test_stripe_stub_is_explicitly_unimplemented():
    with pytest.raises(NotImplementedError):
        StripeProvider("sk_test_x").refund(charge_id="pi", amount_cents=1, currency="usd", idempotency_key="k")
