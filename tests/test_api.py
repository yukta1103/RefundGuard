"""End-to-end API tests against seeded scenarios (SQLite, fixed clock)."""

import uuid


def key() -> str:
    return str(uuid.uuid4())


def body(order_id, customer_id, reason, lines=()):
    return {"order_id": order_id, "customer_id": customer_id, "reason": reason, "lines": list(lines)}


def item_id(client, order_id, customer_id, sku):
    order = client.get(f"/orders/{order_id}", params={"customer_id": customer_id}).json()
    return next(i["id"] for i in order["items"] if i["sku"] == sku)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_customer_lookup_is_case_insensitive(client):
    r = client.get("/customers/lookup", params={"email": "  MAYA@example.com "})
    assert r.status_code == 200
    assert r.json()["customer_id"] == "C001"
    assert "ORD-1001" in r.json()["order_ids"]


def test_unknown_customer_404(client):
    assert client.get("/customers/lookup", params={"email": "nobody@example.com"}).status_code == 404


def test_order_of_another_customer_is_404_not_403(client):
    r = client.get("/orders/ORD-1001", params={"customer_id": "C002"})
    assert r.status_code == 404  # indistinguishable from a missing order


def test_check_is_side_effect_free(client):
    r = client.post("/refunds/check", json=body("ORD-1001", "C001", "changed_mind"))
    assert r.json()["outcome"] == "APPROVE"
    assert client.get("/refunds").json() == []
    events = [a["event"] for a in client.get("/audit", params={"order_id": "ORD-1001"}).json()]
    assert events == ["refund.checked"]


def test_happy_path_auto_approved(client):
    r = client.post("/refunds", json=body("ORD-1001", "C001", "changed_mind"), headers={"Idempotency-Key": key()})
    out = r.json()
    assert r.status_code == 200
    assert out["refund"]["status"] == "approved"
    assert out["refund"]["decided_by"] == "policy"
    assert out["refund"]["amount_cents"] == 2500 + 200  # merch + tax, no shipping


def test_idempotent_replay_returns_same_refund(client):
    k = key()
    b = body("ORD-1001", "C001", "changed_mind")
    first = client.post("/refunds", json=b, headers={"Idempotency-Key": k}).json()
    second = client.post("/refunds", json=b, headers={"Idempotency-Key": k}).json()
    assert second["replayed"] is True
    assert second["refund"]["id"] == first["refund"]["id"]
    assert len(client.get("/refunds").json()) == 1


def test_idempotency_key_reuse_with_different_body_conflicts(client):
    k = key()
    client.post("/refunds", json=body("ORD-1001", "C001", "changed_mind"), headers={"Idempotency-Key": k})
    r = client.post("/refunds", json=body("ORD-1001", "C001", "damaged"), headers={"Idempotency-Key": k})
    assert r.status_code == 409


def test_missing_idempotency_key_rejected(client):
    r = client.post("/refunds", json=body("ORD-1001", "C001", "changed_mind"))
    assert r.status_code == 422


def test_second_refund_with_new_key_is_denied(client):
    """The double-refund case idempotency keys can't catch: a fresh key for the same order."""
    client.post("/refunds", json=body("ORD-1001", "C001", "changed_mind"), headers={"Idempotency-Key": key()})
    r = client.post("/refunds", json=body("ORD-1001", "C001", "changed_mind"), headers={"Idempotency-Key": key()})
    assert r.json()["decision"]["outcome"] == "DENY"
    assert "NOTHING_REFUNDABLE" in r.json()["decision"]["codes"]
    assert r.json()["refund"] is None


def test_partial_refunds_then_remaining(client):
    iid = item_id(client, "ORD-1009", "C001", "GLASS-6")
    a = client.post(
        "/refunds",
        json=body("ORD-1009", "C001", "damaged", [{"item_id": iid, "quantity": 2}]),
        headers={"Idempotency-Key": key()},
    ).json()
    assert a["refund"]["status"] == "approved"
    order = client.get("/orders/ORD-1009", params={"customer_id": "C001"}).json()
    assert order["items"][0]["refundable_quantity"] == 4
    too_many = client.post(
        "/refunds",
        json=body("ORD-1009", "C001", "damaged", [{"item_id": iid, "quantity": 5}]),
        headers={"Idempotency-Key": key()},
    ).json()
    assert too_many["decision"]["outcome"] == "INVALID"
    rest = client.post("/refunds", json=body("ORD-1009", "C001", "damaged"), headers={"Idempotency-Key": key()}).json()
    order = client.get("/orders/ORD-1009", params={"customer_id": "C001"}).json()
    assert order["refunded_cents"] == order["total_cents"]
    assert a["refund"]["shipping_cents"] == 799 and rest["refund"]["shipping_cents"] == 0  # shipping refunded once


def test_escalation_then_human_approval(client):
    r = client.post(
        "/refunds", json=body("ORD-1002", "C001", "changed_mind"), headers={"Idempotency-Key": key()}
    ).json()
    refund = r["refund"]
    assert refund["status"] == "pending_approval"
    assert "OVER_AUTO_LIMIT" in refund["reason_codes"] and "RESTOCKING_FEE" in refund["reason_codes"]
    approved = client.post(f"/refunds/{refund['id']}/approve", json={"reviewer": "yukta"}).json()
    assert approved["status"] == "approved" and approved["decided_by"] == "reviewer:yukta"
    # Can't approve twice
    assert client.post(f"/refunds/{refund['id']}/approve", json={"reviewer": "yukta"}).status_code == 409


def test_rejected_refund_frees_quantity(client):
    r = client.post(
        "/refunds", json=body("ORD-1007", "C004", "not_received"), headers={"Idempotency-Key": key()}
    ).json()
    assert "DELIVERY_DISPUTE" in r["refund"]["reason_codes"]
    client.post(
        f"/refunds/{r['refund']['id']}/reject", json={"reviewer": "yukta", "note": "carrier photo shows delivery"}
    )
    order = client.get("/orders/ORD-1007", params={"customer_id": "C004"}).json()
    assert order["refunded_cents"] == 0


def test_seeded_scenarios(client):
    cases = [
        ("ORD-1003", "C002", "changed_mind", "DENY", "WINDOW_EXPIRED"),
        ("ORD-1003", "C002", "damaged", "APPROVE", "SHIPPING_REFUNDED"),
        ("ORD-1004", "C002", "changed_mind", "APPROVE", "FINAL_SALE_EXCLUDED"),
        ("ORD-1005", "C003", "not_received", "APPROVE", "SHIPPING_REFUNDED"),
        ("ORD-1006", "C003", "not_received", "DENY", "NOT_RECEIVED_TOO_EARLY"),
        ("ORD-1008", "C004", "changed_mind", "DENY", "ORDER_CANCELLED"),
        ("ORD-1001", "C004", "changed_mind", "DENY", "IDENTITY_MISMATCH"),
    ]
    for order_id, cust, reason, outcome, code in cases:
        d = client.post("/refunds/check", json=body(order_id, cust, reason)).json()
        assert d["outcome"] == outcome, (order_id, reason, d)
        assert code in d["codes"], (order_id, reason, d)


def test_frequent_refunder_escalates(client):
    # C001 gets 3 small refunds; the 4th small one escalates
    tee = item_id(client, "ORD-1001", "C001", "TSHIRT-BLK-M")
    glass = item_id(client, "ORD-1009", "C001", "GLASS-6")
    for order_id, iid in [("ORD-1001", tee), ("ORD-1009", glass), ("ORD-1009", glass)]:
        r = client.post(
            "/refunds",
            json=body(order_id, "C001", "damaged", [{"item_id": iid, "quantity": 1}]),
            headers={"Idempotency-Key": key()},
        ).json()
        assert r["refund"]["status"] == "approved"
    d = client.post("/refunds/check", json=body("ORD-1001", "C001", "damaged")).json()
    assert d["outcome"] == "ESCALATE" and "FREQUENT_REFUNDER" in d["codes"]
    d = client.post("/refunds/check", json=body("ORD-1004", "C002", "changed_mind")).json()
    assert "FREQUENT_REFUNDER" not in d["codes"]  # other customers unaffected


def test_unknown_order_404(client):
    r = client.post("/refunds/check", json=body("ORD-9999", "C001", "damaged"))
    assert r.status_code == 404


def test_bad_reason_rejected_by_schema(client):
    r = client.post("/refunds/check", json=body("ORD-1001", "C001", "just_because"))
    assert r.status_code == 422


def test_audit_trail_records_full_lifecycle(client):
    r = client.post("/refunds", json=body("ORD-1002", "C001", "defective"), headers={"Idempotency-Key": key()}).json()
    client.post(f"/refunds/{r['refund']['id']}/approve", json={"reviewer": "yukta"})
    events = [a["event"] for a in client.get("/audit", params={"order_id": "ORD-1002"}).json()]
    assert events == ["refund.evaluated", "refund.created", "refund.approved"]
