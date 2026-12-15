"""The refund status line: what the customer is told about their refund, built only from conversation state.

The model is never the source of truth about refund status. After any turn in
which check_refund or request_refund succeeded, the runner appends this line to
the reply. Every word comes from PolicyResult (policy engine output and the
refund row in the database), formatted here by code. The model's own text is
checked by the claim guard, but that is a backstop; this line is the answer.
"""

from __future__ import annotations

import re
from datetime import date, datetime

from app.agent.state import PolicyResult
from app.money import format_cents

PREFIX = "Refund status"

# Lines in model output that try to look like the status line are removed before the real one is added.
_FORGED = re.compile(r"^[ \t*_>#-]*refund status\b.*$\n?", re.IGNORECASE | re.MULTILINE)


def strip_forged_status(text: str) -> str:
    return _FORGED.sub("", text).strip()


def _day(iso: str | None) -> str | None:
    """ "2026-11-28T00:00:00+00:00" -> "Nov 28, 2026". None if missing or unparseable."""
    if not iso:
        return None
    try:
        d = datetime.fromisoformat(iso).date() if "T" in iso else date.fromisoformat(iso)
    except ValueError:
        return None
    return f"{d:%b} {d.day}, {d.year}"


def _deny_reason(codes: list[str], facts: dict) -> str:
    code = codes[0] if codes else ""
    if code == "WINDOW_EXPIRED":
        end = _day(facts.get("window_ends_at"))
        return f"return window ended {end}" if end else "return window has ended"
    if code == "NOT_RECEIVED_TOO_EARLY":
        start = _day(facts.get("not_received_claimable_from"))
        return f"a missing delivery can be reported from {start}" if start else "too early to report a missing delivery"
    return {
        "ORDER_CANCELLED": "order was cancelled",
        "NOT_DELIVERED": "order has not been delivered yet",
        "NOTHING_REFUNDABLE": "everything on this order has already been refunded",
        "FINAL_SALE": "final sale items can't be returned for this reason",
        "IDENTITY_MISMATCH": "order is not on this account",
    }.get(code, "not covered by our refund policy")


def _invalid_reason(codes: list[str], facts: dict) -> str:
    code = codes[0] if codes else ""
    if code == "QTY_EXCEEDS_REMAINING" and isinstance(facts.get("remaining"), int):
        n = facts["remaining"]
        return f"only {n} of that item can still be refunded"
    return {
        "ITEM_NOT_IN_ORDER": "an item isn't part of this order",
        "BAD_QUANTITY": "each quantity must be at least 1",
        "QTY_EXCEEDS_REMAINING": "more units than can still be refunded",
        "DUPLICATE_LINE": "the same item was listed twice",
    }.get(code, "the request is incomplete")


def status_line(r: PolicyResult) -> str:
    head = f"{PREFIX} for {r.order_id}:"
    amount = format_cents(r.amount_cents)

    if r.outcome == "DENY":
        return f"{head} not eligible (reason: {_deny_reason(r.codes, r.facts)})."
    if r.outcome == "INVALID":
        return f"{head} not submitted, more information needed ({_invalid_reason(r.codes, r.facts)})."

    if r.dry_run or r.refund_status is None:
        if r.outcome == "ESCALATE":
            return f"{head} not submitted. Eligible amount: {amount}, which needs review by our team."
        return f"{head} not submitted. Eligible amount: {amount}."

    return {
        "pending_approval": f"{head} submitted, waiting for review. Amount: {amount}.",
        "approved": f"{head} approved. Amount: {amount}.",
        "executed": f"{head} refunded to your original payment method. Amount: {amount}.",
        "rejected": f"{head} not approved after review.",
        "failed": f"{head} the payment could not be completed. Our team will follow up.",
    }.get(r.refund_status, f"{head} {r.refund_status}. Amount: {amount}.")
