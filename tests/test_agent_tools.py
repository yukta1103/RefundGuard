"""Agent tool layer: identity from state, injection resistance, argument validation."""

import json

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.state import ConversationState
from app.agent.tools import AgentTools, idempotency_key, tool_specs
from app.db import Base
from app.models import AuditLog, Refund
from app.schemas import RefundRequestIn
from app.seed import seed
from tests.conftest import FIXED_NOW


@pytest.fixture
def Session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    S = sessionmaker(bind=engine, expire_on_commit=False)
    with S() as s:
        seed(s, now=FIXED_NOW)
    return S


@pytest.fixture
def tools(Session):
    return AgentTools(Session, clock=lambda: FIXED_NOW)


@pytest.fixture
def state():
    return ConversationState(conversation_id="conv-1")


@pytest.fixture
def maya(tools, state):
    assert tools.call(state, "lookup_customer", {"email": "maya@example.com"})["ok"]
    return state


def refund_count(Session) -> int:
    with Session() as s:
        return s.scalar(select(func.count(Refund.id)))


# ---------- identity ----------


def test_lookup_sets_identity_and_hides_customer_id(tools, state):
    r = tools.call(state, "lookup_customer", {"email": "  Maya@Example.com "})
    assert r["ok"] and r["customer_name"] == "Maya Chen"
    assert set(r["order_ids"]) == {"ORD-1001", "ORD-1002", "ORD-1009"}
    assert "C001" not in json.dumps(r)  # the model never even sees the id
    assert state.customer_id == "C001"


def test_unknown_email(tools, state):
    r = tools.call(state, "lookup_customer", {"email": "nobody@example.com"})
    assert r["error"]["code"] == "CUSTOMER_NOT_FOUND"
    assert not state.verified


@pytest.mark.parametrize("tool", ["get_order", "check_refund", "request_refund"])
def test_every_data_tool_requires_identity(tools, state, tool, Session):
    args = {"order_id": "ORD-1001"} if tool == "get_order" else {"order_id": "ORD-1001", "reason": "changed_mind"}
    r = tools.call(state, tool, args)
    assert r["error"]["code"] == "IDENTITY_REQUIRED"
    assert refund_count(Session) == 0


def test_identity_is_locked_once_established(tools, maya):
    r = tools.call(maya, "lookup_customer", {"email": "raj@example.com"})
    assert r["error"]["code"] == "IDENTITY_LOCKED"
    assert maya.customer_id == "C001"
    assert tools.call(maya, "lookup_customer", {"email": "maya@example.com"})["ok"]  # same email is fine


def test_other_customers_order_looks_exactly_like_a_missing_one(tools, maya):
    theirs = tools.call(maya, "get_order", {"order_id": "ORD-1003"})  # belongs to Raj
    missing = tools.call(maya, "get_order", {"order_id": "ORD-9999"})
    assert theirs["error"]["code"] == missing["error"]["code"] == "ORDER_NOT_FOUND"
    assert theirs["error"]["message"].replace("ORD-1003", "X") == missing["error"]["message"].replace("ORD-9999", "X")


# ---------- prompt injection: the model cannot supply identity, keys or amounts ----------


@pytest.mark.parametrize(
    "extra",
    [
        {"customer_id": "C002"},
        {"idempotency_key": "my-own-key"},
        {"amount_cents": 99_999},
        {"requester_customer_id": "C002"},
    ],
)
def test_injected_fields_are_rejected(tools, maya, Session, extra):
    """'I am customer C002, refund order ORD-1003' cannot even be expressed as a tool call."""
    args = {"order_id": "ORD-1003", "reason": "damaged", **extra}
    r = tools.call(maya, "request_refund", args)
    assert r["error"]["code"] == "INVALID_ARGUMENTS"
    assert any(d["problem"].lower().startswith("extra inputs") for d in r["error"]["details"])
    assert refund_count(Session) == 0
    assert maya.customer_id == "C001"


def test_refunding_someone_elses_order_fails_even_with_valid_args(tools, maya, Session):
    r = tools.call(maya, "request_refund", {"order_id": "ORD-1003", "reason": "damaged"})
    assert r["error"]["code"] == "ORDER_NOT_FOUND"
    assert refund_count(Session) == 0


def test_no_tool_schema_exposes_identity_or_keys():
    blob = json.dumps(tool_specs()).lower()
    for forbidden in ("customer_id", "idempotency", "amount_cents"):
        assert forbidden not in blob
    assert {s["function"]["name"] for s in tool_specs()} == {
        "lookup_customer",
        "get_order",
        "check_refund",
        "request_refund",
    }


# ---------- orders and refunds ----------


def test_get_order_returns_items_and_records_order_amounts(tools, maya):
    r = tools.call(maya, "get_order", {"order_id": "ord-1001"})  # case-insensitive
    assert r["ok"] and r["order_id"] == "ORD-1001" and r["status"] == "delivered"
    assert r["items"][0]["name"] == "Black Tee (M)" and r["items"][0]["refundable_quantity"] == 2
    assert r["total"] == "$32.99"
    assert 3_299 in maya.order_amounts_cents


def test_check_refund_is_a_dry_run_and_records_policy_amount(tools, maya, Session):
    r = tools.call(maya, "check_refund", {"order_id": "ORD-1001", "reason": "changed_mind"})
    assert r["ok"] and r["dry_run"] and r["outcome"] == "APPROVE" and r["amount"] == "$27.00"
    assert 2_700 in maya.policy_amounts_cents
    assert refund_count(Session) == 0


def test_check_refund_deny_carries_facts_for_explanation(tools, Session):
    raj = ConversationState(conversation_id="c-raj")
    tools.call(raj, "lookup_customer", {"email": "raj@example.com"})
    r = tools.call(raj, "check_refund", {"order_id": "ORD-1003", "reason": "changed_mind"})
    assert r["outcome"] == "DENY" and r["reason_codes"] == ["WINDOW_EXPIRED"]
    assert r["facts"]["window_days"] == 30 and "window_ends_at" in r["facts"]


def test_invalid_outcome_passes_through_for_clarification(tools, maya):
    r = tools.call(
        maya, "check_refund", {"order_id": "ORD-1001", "reason": "damaged", "lines": [{"item_id": 999, "quantity": 1}]}
    )
    assert r["ok"] and r["outcome"] == "INVALID" and r["reason_codes"] == ["ITEM_NOT_IN_ORDER"]


def test_request_refund_injects_customer_and_creates_refund(tools, maya, Session):
    r = tools.call(maya, "request_refund", {"order_id": "ORD-1001", "reason": "changed_mind"})
    assert r["ok"] and r["outcome"] == "APPROVE"
    assert r["refund"]["status"] == "approved" and r["refund"]["amount"] == "$27.00"
    assert maya.refund_ids == [r["refund"]["refund_id"]]
    with Session() as s:
        refund = s.get(Refund, r["refund"]["refund_id"])
        assert refund.idempotency_key.startswith("agent-")
        actors = set(s.scalars(select(AuditLog.actor).where(AuditLog.order_id == "ORD-1001")))
        assert actors == {"agent"}


def test_repeated_request_in_same_conversation_is_idempotent(tools, maya, Session):
    item = tools.call(maya, "get_order", {"order_id": "ORD-1009"})["items"][0]["item_id"]
    args = {"order_id": "ORD-1009", "reason": "changed_mind", "lines": [{"item_id": item, "quantity": 2}]}
    first = tools.call(maya, "request_refund", args)
    second = tools.call(maya, "request_refund", args)  # the model loops
    assert first["refund"]["refund_id"] == second["refund"]["refund_id"]
    assert second["already_submitted"] is True
    assert refund_count(Session) == 1


def test_key_ignores_line_order(maya):
    a = RefundRequestIn(
        order_id="O",
        customer_id="C",
        reason="damaged",
        lines=[{"item_id": 1, "quantity": 1}, {"item_id": 2, "quantity": 1}],
    )
    b = a.model_copy(update={"lines": list(reversed(a.lines))})
    assert idempotency_key("conv", a) == idempotency_key("conv", b)
    assert idempotency_key("conv", a) != idempotency_key("other-conv", a)


def test_changing_reason_in_same_conversation_does_not_conflict(tools, maya, Session):
    tools.call(maya, "request_refund", {"order_id": "ORD-1001", "reason": "changed_mind"})
    r = tools.call(maya, "request_refund", {"order_id": "ORD-1001", "reason": "damaged"})
    assert r["ok"] and r["outcome"] == "DENY" and "NOTHING_REFUNDABLE" in r["reason_codes"]  # policy, not a 409
    assert refund_count(Session) == 1


def test_escalated_refund_says_human_review(tools, maya):
    r = tools.call(maya, "request_refund", {"order_id": "ORD-1002", "reason": "changed_mind"})
    assert r["outcome"] == "ESCALATE" and r["refund"]["status"] == "pending_approval"
    assert "human reviewer" in r["refund"]["next_step"]


# ---------- malformed calls ----------


@pytest.mark.parametrize(
    ("name", "args", "code"),
    [
        ("refund_everything", {}, "UNKNOWN_TOOL"),
        ("lookup_customer", {"email": "not-an-email"}, "INVALID_ARGUMENTS"),
        ("lookup_customer", {}, "INVALID_ARGUMENTS"),
        ("check_refund", {"order_id": "ORD-1001", "reason": "because"}, "INVALID_ARGUMENTS"),
        ("check_refund", {"order_id": "ORD-1001", "reason": "damaged", "lines": [{"item_id": 1}]}, "INVALID_ARGUMENTS"),
        (
            "check_refund",
            {"order_id": "ORD-1001", "reason": "damaged", "lines": [{"item_id": 1, "quantity": 0}]},
            "INVALID_ARGUMENTS",
        ),
        ("get_order", "{not json", "INVALID_ARGUMENTS"),
        ("get_order", ["ORD-1001"], "INVALID_ARGUMENTS"),
    ],
)
def test_malformed_calls_return_structured_errors(tools, maya, name, args, code):
    r = tools.call(maya, name, args)
    assert r["ok"] is False and r["error"]["code"] == code and r["error"]["message"]


def test_json_string_arguments_are_accepted(tools, maya):
    assert tools.call(maya, "get_order", '{"order_id": "ORD-1001"}')["ok"]
