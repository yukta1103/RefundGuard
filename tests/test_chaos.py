"""Chaos: 100 refunds, 30% injected provider failures, money must reconcile to the cent."""

import pytest

from app.payments.chaos import run_chaos


def assert_books_balance(r):
    assert r.double_paid == []
    assert r.mismatched == []
    assert r.paid_cents == r.executed_cents  # provider ledger == our ledger, to the cent
    assert r.provider_refunds == r.executed  # one provider refund per executed refund, never two
    assert r.executed + r.failed + r.pending == r.refunds


def test_chaos_100_refunds_30pct_transient_failures_pays_exactly_approved():
    r = run_chaos(n_refunds=100, seed=42, failure_rate=0.3)
    print("\n" + r.report())
    assert r.refunds == 100
    assert r.injected_failures >= 20  # the chaos actually happened
    assert_books_balance(r)
    assert r.executed == 100 and r.failed == 0
    assert r.paid_cents == r.approved_cents  # the headline number


@pytest.mark.parametrize("seed", range(5))
def test_chaos_with_permanent_declines_never_pays_failed_refunds(seed):
    r = run_chaos(n_refunds=100, seed=seed, failure_rate=0.3, decline_share=0.33)
    assert_books_balance(r)
    assert r.failed > 0  # declines happened, and those refunds moved no money


@pytest.mark.parametrize("seed", range(5))
def test_chaos_with_too_few_retries_still_never_double_pays(seed):
    """With 2 attempts, some refunds exhaust retries on timeouts that secretly succeeded.
    Reconciliation must still mark those executed, not failed."""
    r = run_chaos(n_refunds=100, seed=seed, failure_rate=0.3, max_attempts=2)
    assert_books_balance(r)
