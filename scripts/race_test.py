"""Concurrency check against a running server backed by Postgres.

Fires N simultaneous refund requests for the same order, each with a different
Idempotency-Key (the case idempotency alone can't catch). Exactly one should
create a refund; the rest must be denied because nothing is left to refund.

Usage: python scripts/race_test.py [base_url] [n]
"""

import concurrent.futures as cf
import sys
import uuid

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
BODY = {"order_id": "ORD-1005", "customer_id": "C003", "reason": "not_received", "lines": []}


def fire(_):
    r = httpx.post(f"{BASE}/refunds", json=BODY, headers={"Idempotency-Key": str(uuid.uuid4())}, timeout=30)
    r.raise_for_status()
    return r.json()


with cf.ThreadPoolExecutor(max_workers=N) as pool:
    results = list(pool.map(fire, range(N)))

created = [r for r in results if r["refund"]]
denied = [r for r in results if not r["refund"]]
order = httpx.get(f"{BASE}/orders/{BODY['order_id']}", params={"customer_id": BODY["customer_id"]}).json()

print(f"requests={N} created={len(created)} denied={len(denied)}")
print(f"order total={order['total_cents']} refunded={order['refunded_cents']}")
assert len(created) == 1, "double refund!"
assert order["refunded_cents"] <= order["total_cents"]
print("PASS: no double refund under concurrency")
