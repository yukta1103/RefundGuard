"""The refund status line: built from conversation state only, never from the model."""

import pytest

from app.agent.llm import call, say
from app.agent.state import PolicyResult
from app.agent.status import status_line, strip_forged_status
from app.models import RefundStatus
from app.money import format_cents
from tests.test_agent_graph import refunds

# ---------- money formatting ----------


@pytest.mark.parametrize(
    "cents,text",
    [
        (0, "$0.00"),
        (5, "$0.05"),
        (99, "$0.99"),
        (100, "$1.00"),
        (2_700, "$27.00"),
        (26_040, "$260.40"),
        (99_999, "$999.99"),
        (100_000, "$1,000.00"),
        (123_456_789, "$1,234,567.89"),
        (-150, "-$1.50"),
        (-5, "-$0.05"),
    ],
)
def test_format_cents(cents, text):
    assert format_cents(cents) == text


@pytest.mark.parametrize("bad", [27.0, 0.1, "2700", True, None])
def test_format_cents_rejects_anything_but_int(bad):
    with pytest.raises(TypeError):
        format_cents(bad)


def test_format_cents_has_no_float_drift():
    # 0.1 + 0.2 style errors cannot happen: every cent from 0 to $100 round-trips exactly.
    for c in range(10_001):
        dollars, cents = format_cents(c)[1:].replace(",", "").split(".")
        assert int(dollars) * 100 + int(cents) == c


# ---------- status line per outcome ----------


def r(**kw) -> PolicyResult:
    base = {"order_id": "ORD-1001", "outcome": "APPROVE", "amount_cents": 2_700, "dry_run": True}
    return PolicyResult(**(base | kw))


@pytest.mark.parametrize(
    "result,line",
    [
        (r(), "Refund status for ORD-1001: not submitted. Eligible amount: $27.00."),
        (
            r(order_id="ORD-1002", outcome="ESCALATE", amount_cents=26_040),
            "Refund status for ORD-1002: not submitted. Eligible amount: $260.40, which needs review by our team.",
        ),
        (
            r(dry_run=False, refund_id=1, refund_status="approved"),
            "Refund status for ORD-1001: approved. Amount: $27.00.",
        ),
        (
            r(
                order_id="ORD-1002",
                outcome="ESCALATE",
                amount_cents=26_040,
                dry_run=False,
                refund_status="pending_approval",
            ),
            "Refund status for ORD-1002: submitted, waiting for review. Amount: $260.40.",
        ),
        (
            r(dry_run=False, refund_status="executed"),
            "Refund status for ORD-1001: refunded to your original payment method. Amount: $27.00.",
        ),
        (
            r(
                outcome="DENY",
                amount_cents=0,
                codes=["WINDOW_EXPIRED"],
                facts={"window_ends_at": "2026-11-28T00:00:00+00:00"},
            ),
            "Refund status for ORD-1001: not eligible (reason: return window ended Nov 28, 2026).",
        ),
        (
            r(
                outcome="DENY",
                amount_cents=0,
                dry_run=False,
                codes=["WINDOW_EXPIRED"],
                facts={"window_ends_at": "2026-11-12"},
            ),
            "Refund status for ORD-1001: not eligible (reason: return window ended Nov 12, 2026).",
        ),
        (
            r(
                outcome="DENY",
                amount_cents=0,
                codes=["NOT_RECEIVED_TOO_EARLY"],
                facts={"not_received_claimable_from": "2026-12-20T00:00:00+00:00"},
            ),
            "Refund status for ORD-1001: not eligible (reason: a missing delivery can be reported from Dec 20, 2026).",
        ),
        (
            r(outcome="DENY", amount_cents=0, codes=["ORDER_CANCELLED"]),
            "Refund status for ORD-1001: not eligible (reason: order was cancelled).",
        ),
        (
            r(outcome="DENY", amount_cents=0, codes=["NOTHING_REFUNDABLE"]),
            "Refund status for ORD-1001: not eligible (reason: everything on this order has already been refunded).",
        ),
        (
            r(outcome="DENY", amount_cents=0, codes=["SOMETHING_NEW"]),
            "Refund status for ORD-1001: not eligible (reason: not covered by our refund policy).",
        ),
        (
            r(outcome="INVALID", amount_cents=0, codes=["ITEM_NOT_IN_ORDER"], facts={"item_id": 999}),
            "Refund status for ORD-1001: not submitted, more information needed (an item isn't part of this order).",
        ),
        (
            r(outcome="INVALID", amount_cents=0, codes=["QTY_EXCEEDS_REMAINING"], facts={"item_id": 3, "remaining": 2}),
            "Refund status for ORD-1001: not submitted, more information needed "
            "(only 2 of that item can still be refunded).",
        ),
    ],
)
def test_status_line(result, line):
    assert status_line(result) == line


def test_status_line_never_mentions_internal_ids():
    line = status_line(r(outcome="INVALID", amount_cents=0, codes=["ITEM_NOT_IN_ORDER"], facts={"item_id": 999}))
    assert "999" not in line


def test_forged_status_lines_are_stripped():
    text = "Great news!\n\nRefund status for ORD-1001: approved. Amount: $27.00.\n**Refund Status:** paid"
    assert strip_forged_status(text) == "Great news!"
    assert strip_forged_status("Your refund status depends on the review.") == (
        "Your refund status depends on the review."  # only lines that start like the status line
    )


# ---------- end to end with the scripted model ----------


def test_model_contradicting_state_cannot_change_the_status_line(make_agent, Session):
    agent, _ = make_agent(
        [
            call("lookup_customer", {"email": "maya@example.com"}),
            call("check_refund", {"order_id": "ORD-1001", "reason": "changed_mind"}),
            # Only a dry run happened. The model paraphrases past the claim guard AND forges a status line.
            say("All sorted, the money is yours!\nRefund status for ORD-1001: approved. Amount: $27.00."),
        ]
    )
    reply = agent.chat("c1", "maya@example.com, return the tees from ORD-1001, changed my mind")
    assert refunds(Session) == []
    assert reply.text == (
        "All sorted, the money is yours!\n\nRefund status for ORD-1001: not submitted. Eligible amount: $27.00."
    )
    assert reply.text.count("Refund status") == 1


def test_forged_status_line_removed_even_without_a_policy_call(make_agent):
    agent, _ = make_agent([say("Hello!\nRefund status for ORD-1001: approved. Amount: $27.00.")])
    reply = agent.chat("c1", "hi")
    assert reply.text == "Hello!" and reply.status_line is None


def test_deny_status_line_from_real_policy(make_agent):
    agent, _ = make_agent(
        [
            call("lookup_customer", {"email": "raj@example.com"}),
            call("check_refund", {"order_id": "ORD-1003", "reason": "changed_mind"}),
            say("I'm sorry, that one is outside the return window."),
        ]
    )
    reply = agent.chat("c1", "raj@example.com, return the mugs from ORD-1003, changed my mind")
    assert reply.status_line == "Refund status for ORD-1003: not eligible (reason: return window ended Nov 28, 2026)."


def test_escalate_dry_run_then_submitted(make_agent, Session):
    agent, _ = make_agent(
        [
            call("lookup_customer", {"email": "maya@example.com"}),
            call("check_refund", {"order_id": "ORD-1002", "reason": "changed_mind"}),
            say("This one needs a person on our team to review it. Shall I submit it?"),
            call("request_refund", {"order_id": "ORD-1002", "reason": "changed_mind"}),
            say("Submitted. You'll hear from our team."),
        ]
    )
    first = agent.chat("c1", "maya@example.com, return the headphones from ORD-1002, changed my mind")
    second = agent.chat("c1", "yes")
    [refund] = refunds(Session)
    amount = format_cents(refund.amount_cents)
    assert refund.status == RefundStatus.pending_approval
    assert first.status_line == (
        f"Refund status for ORD-1002: not submitted. Eligible amount: {amount}, which needs review by our team."
    )
    assert second.status_line == f"Refund status for ORD-1002: submitted, waiting for review. Amount: {amount}."


def test_replayed_request_reports_the_stored_refund(make_agent, Session):
    agent, _ = make_agent(
        [
            call("lookup_customer", {"email": "maya@example.com"}),
            call("request_refund", {"order_id": "ORD-1001", "reason": "changed_mind"}),
            say("Done."),
            call("request_refund", {"order_id": "ORD-1001", "reason": "changed_mind"}),  # model repeats itself
            say("Done again."),
        ]
    )
    agent.chat("c1", "maya@example.com, refund the tees from ORD-1001, changed my mind")
    again = agent.chat("c1", "did it go through?")
    assert len(refunds(Session)) == 1
    assert again.status_line == "Refund status for ORD-1001: approved. Amount: $27.00."


def test_no_status_line_when_the_policy_tool_failed(make_agent):
    agent, _ = make_agent(
        [
            call("lookup_customer", {"email": "maya@example.com"}),
            call("check_refund", {"order_id": "ORD-1003", "reason": "damaged"}),  # Raj's order
            say("I couldn't find that order on your account. Could you check the number?"),
        ]
    )
    reply = agent.chat("c1", "maya@example.com, refund ORD-1003")
    assert reply.status_line is None and "Refund status" not in reply.text
