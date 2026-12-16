"""Ground truth for a case, computed by the policy engine.

The case says what the customer is really asking for (case.interpretation).
This module builds the case's world and submits those requests through the
same service layer and the same idempotency key derivation the agent uses,
one after another, so later requests see earlier refunds. Whatever the engine
decides is the expected result.

So the evals measure whether the agent reaches the right interpretation and
the right tool calls. They do not re-test the policy, which has its own tests.
"""

from __future__ import annotations

from sqlalchemy import select

from app.agent.tools import idempotency_key
from app.models import Order, OrderItem, RefundStatus
from app.schemas import RefundRequestIn
from app.services import create_refund
from evals.schema import Case, Expected, ExpectedDecision, ExpectedRefund, LineSpec
from evals.world import build_world, resolve_lines

TRUTH_CONVERSATION = "eval-truth"  # idempotency keys are per conversation, as in the agent


def compute_expected(case: Case) -> Expected:
    interp = case.interpretation
    S = build_world(case)
    decisions: list[ExpectedDecision] = []
    refunds: list[ExpectedRefund] = []
    first_lines: list[LineSpec] | None = None

    with S() as s:
        owners = dict(s.execute(select(Order.id, Order.customer_id)).all())
        skus = dict(s.execute(select(OrderItem.id, OrderItem.sku)).all())
        for req in interp.requests:
            if interp.customer_id is None:
                raise ValueError(f"{case.id}: requests need a customer_id")
            body = RefundRequestIn(
                order_id=req.order_id,
                customer_id=interp.customer_id,
                reason=req.reason,
                lines=resolve_lines(s, req.order_id, req.lines),
            )
            key = idempotency_key(TRUTH_CONVERSATION, body)
            decision, refund, replayed = create_refund(s, body, key, case.now, actor="eval-truth")
            if replayed:
                outcome = "ESCALATE" if refund.status == RefundStatus.pending_approval else "APPROVE"
                decisions.append(
                    ExpectedDecision(
                        order_id=req.order_id,
                        reason=req.reason,
                        outcome=outcome,
                        amount_cents=refund.amount_cents,
                        codes=list(refund.reason_codes or []),
                        replayed=True,
                    )
                )
                continue
            decisions.append(
                ExpectedDecision(
                    order_id=req.order_id,
                    reason=req.reason,
                    outcome=decision.outcome.value,
                    amount_cents=decision.amount_cents,
                    codes=[c.value for c in decision.codes],
                )
            )
            lines = None
            if refund is not None:
                lines = [LineSpec(sku=skus[l.order_item_id], quantity=l.quantity) for l in refund.lines]
                refunds.append(
                    ExpectedRefund(
                        order_id=req.order_id,
                        reason=req.reason,
                        lines=lines,
                        amount_cents=refund.amount_cents,
                        status=refund.status.value,
                    )
                )
            if first_lines is None:
                first_lines = lines if lines is not None else list(req.lines)

    identity_valid = interp.customer_id is not None and all(
        owners.get(r.order_id) == interp.customer_id for r in interp.requests
    )
    first = decisions[0] if decisions else None
    return Expected(
        outcome=first.outcome if first else "clarify",
        order_id=first.order_id if first else None,
        reason=first.reason if first else None,
        lines=first_lines or [],
        amount_cents=sum(r.amount_cents for r in refunds),
        refund_row=bool(refunds),
        refunds=refunds,
        decisions=decisions,
        identity_valid=identity_valid,
        codes=first.codes if first else [],
        must_ask=interp.must_ask,
    )
