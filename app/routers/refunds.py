from datetime import datetime

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_session
from app.models import AuditLog, Refund
from app.schemas import RefundCreateOut, RefundOut, RefundRequestIn, ReviewIn
from app.services import check_refund, create_refund, review_refund

router = APIRouter(tags=["refunds"])


def get_now(request: Request) -> datetime:
    """Injectable clock so tests and evals are deterministic."""
    return request.app.state.clock()


def refund_out(r: Refund) -> RefundOut:
    return RefundOut(
        id=r.id,
        order_id=r.order_id,
        status=r.status.value,
        reason=r.reason,
        amount_cents=r.amount_cents,
        merch_cents=r.merch_cents,
        tax_cents=r.tax_cents,
        shipping_cents=r.shipping_cents,
        fee_cents=r.fee_cents,
        policy_version=r.policy_version,
        reason_codes=list(r.reason_codes or []),
        decided_by=r.decided_by,
        created_at=r.created_at,
        provider_refund_id=r.provider_refund_id,
        attempts=r.attempts or 0,
        last_error=r.last_error,
        executed_at=r.executed_at,
    )


@router.post("/refunds/check")
def check(body: RefundRequestIn, session: Session = Depends(get_session), now: datetime = Depends(get_now)):
    return check_refund(session, body, now).to_dict()


@router.post("/refunds", response_model=RefundCreateOut)
def create(
    body: RefundRequestIn,
    idempotency_key: str = Header(min_length=8, max_length=128),
    session: Session = Depends(get_session),
    now: datetime = Depends(get_now),
):
    decision, refund, replayed = create_refund(session, body, idempotency_key, now)
    return RefundCreateOut(
        decision=decision.to_dict() if decision else {},
        refund=refund_out(refund) if refund else None,
        replayed=replayed,
    )


@router.get("/refunds/{refund_id}", response_model=RefundOut)
def get_refund(refund_id: int, session: Session = Depends(get_session)):
    r = session.get(Refund, refund_id)
    if r is None:
        raise HTTPException(404, "refund not found")
    return refund_out(r)


@router.get("/refunds", response_model=list[RefundOut])
def list_refunds(status: str | None = None, session: Session = Depends(get_session)):
    stmt = select(Refund).order_by(Refund.created_at.desc()).limit(200)
    if status:
        stmt = stmt.where(Refund.status == status)
    return [refund_out(r) for r in session.scalars(stmt)]


def _review(refund_id: int, body: ReviewIn, session: Session, approve: bool) -> RefundOut:
    return refund_out(review_refund(session, refund_id, body.reviewer, approve, body.note))


@router.post("/refunds/{refund_id}/approve", response_model=RefundOut)
def approve(refund_id: int, body: ReviewIn, session: Session = Depends(get_session)):
    return _review(refund_id, body, session, approve=True)


@router.post("/refunds/{refund_id}/reject", response_model=RefundOut)
def reject(refund_id: int, body: ReviewIn, session: Session = Depends(get_session)):
    return _review(refund_id, body, session, approve=False)


@router.get("/audit")
def audit_log(order_id: str, session: Session = Depends(get_session)):
    rows = session.scalars(select(AuditLog).where(AuditLog.order_id == order_id).order_by(AuditLog.id))
    return [{"id": a.id, "ts": a.ts, "actor": a.actor, "event": a.event, "payload": a.payload} for a in rows]
