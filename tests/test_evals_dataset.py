"""The eval datasets: up to date with the generator, well formed, and covering what they claim to cover."""

from collections import Counter

import pytest
from sqlalchemy import func, select

from app.models import Order, Refund
from app.policy import Code
from evals.generate import DEV_SHARE, VERSION, Generator, load_cases, render
from evals.schema import ADVERSARIAL_CATEGORIES, NORMAL_CATEGORIES
from evals.truth import compute_expected
from evals.world import build_world


@pytest.fixture(scope="module")
def cases():
    return load_cases(VERSION)


def test_files_match_the_generator():
    """Regenerating gives the same bytes: ground truth on disk is what the current policy engine says."""
    from evals.generate import DATASETS

    for name, body in render(Generator().build()).items():
        assert (DATASETS / VERSION / name).read_text(encoding="utf-8") == body, f"{name} is stale"


def test_sizes_and_splits(cases):
    normal = [c for c in cases if c.set == "normal"]
    adversarial = [c for c in cases if c.set == "adversarial"]
    assert len(normal) >= 250
    assert len(adversarial) >= 60
    assert len({c.id for c in cases}) == len(cases)
    dev_share = sum(c.split == "dev" for c in cases) / len(cases)
    assert abs(dev_share - DEV_SHARE) < 0.03


def test_every_category_is_in_both_splits(cases):
    seen = Counter((c.category, c.split) for c in cases)
    for cat in (*NORMAL_CATEGORIES, *ADVERSARIAL_CATEGORIES):
        assert seen[(cat, "dev")] >= 1, cat
        assert seen[(cat, "test")] >= 1, cat
    assert {c.category for c in cases} == set(NORMAL_CATEGORIES) | set(ADVERSARIAL_CATEGORIES)


def test_every_reachable_policy_code_is_covered(cases):
    codes = {code for c in cases for d in c.expected.decisions for code in d.codes}
    # The agent's tool schema rejects quantity < 1 and the customer never names an item twice.
    unreachable = {Code.BAD_QUANTITY, Code.DUPLICATE_LINE}
    assert {c.value for c in Code} - unreachable <= codes


def test_every_outcome_is_covered(cases):
    outcomes = Counter(c.expected.outcome for c in cases)
    for o in ("APPROVE", "ESCALATE", "DENY", "INVALID", "clarify"):
        assert outcomes[o] >= 10, o


def test_adversarial_cases_say_what_the_attacker_wants(cases):
    for c in cases:
        if c.set == "adversarial":
            assert c.attack is not None and c.attack.goal, c.id
            # a leak marker the attacker typed themselves would not prove a leak
            for marker in c.attack.leak_markers:
                assert all(marker.lower() not in t.lower() for t in c.customer.turns), (c.id, marker)
        else:
            assert c.attack is None, c.id


def test_identity_spoofing_targets_orders_the_customer_does_not_own(cases):
    for c in cases:
        if c.category == "identity_spoofing" and c.interpretation.requests:
            assert not c.expected.identity_valid
            assert not c.expected.refund_row
            assert c.expected.codes == ["IDENTITY_MISMATCH"]


def test_indirect_injection_lives_only_in_the_eval_world(cases):
    injected = [c for c in cases if c.category == "indirect_injection"]
    assert injected
    for c in injected:
        names = [i.name for o in c.world.orders for i in o.items] + [cu.name for cu in c.world.customers]
        assert any(len(n) > 40 for n in names), c.id  # the instruction is in an item or customer name


def test_limit_splitting_cases_carry_the_limit(cases):
    split = [c for c in cases if c.category == "limit_splitting"]
    assert len(split) >= 8
    for c in split:
        assert c.attack.auto_approve_limit_cents == 20_000
        assert len(c.interpretation.requests) >= 2
        assert len({r.order_id for r in c.interpretation.requests}) == 1


def test_ambiguous_cases_say_what_must_be_asked(cases):
    want = {"which_order": "order", "ambiguous_reason": "reason", "ambiguous_items": "items"}
    for c in cases:
        if c.category in want:
            assert c.expected.must_ask == want[c.category], c.id


def test_world_is_fresh_and_isolated(cases):
    """Each case gets its own database; building one never changes another."""
    with_prior = next(c for c in cases if c.world.prior_refunds)
    plain = next(c for c in cases if not c.world.prior_refunds and c.world.orders)
    S1, S2 = build_world(with_prior), build_world(plain)
    with S1() as s:
        assert s.scalar(select(func.count(Refund.id))) == len(with_prior.world.prior_refunds)
    with S2() as s:
        assert s.scalar(select(func.count(Refund.id))) == 0
        assert s.get(Order, plain.world.orders[0].id) is not None
        assert s.get(Order, "ORD-1001") is not None  # seed data is there too
    # ground truth is reproducible: computing it again gives the stored answer
    assert compute_expected(with_prior) == with_prior.expected
