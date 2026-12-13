# Architecture

## Core principle

**The LLM never decides whether money moves.**

The agent (Phase 2) talks to the customer, figures out which order and items they mean, and calls tools. Eligibility and amounts come from a deterministic policy engine that is pure Python, has no I/O, and is unit tested to the cent. Any refund that can't be auto-approved waits for a human.

This splits the system into a part that can be wrong in harmless ways (the agent misunderstands, asks again) and a part that cannot be talked into anything (the policy engine ignores prompts entirely).

## Components

```mermaid
flowchart LR
    C[Customer] -->|chat| A[Agent<br/>Phase 2: LLM + LangGraph]
    A -->|tool calls| API[RefundGuard API<br/>FastAPI]
    API --> P[Policy engine<br/>pure, deterministic]
    API --> DB[(Postgres<br/>orders, refunds, audit_log)]
    API -->|pending_approval| H[Human reviewer<br/>Phase 3]
    H -->|approve / reject| API
    API -->|approved| S[Payment provider<br/>Phase 2: Stripe test mode]
```

| Component | Status | Responsibility |
|---|---|---|
| `app/policy/` | done | Eligibility, amounts, escalation. Pure functions. |
| `app/services.py` | done | Loads state, calls policy, enforces idempotency and locking, writes audit log |
| `app/routers/` | done | HTTP API (the agent's tool surface) |
| Agent | Phase 2 | Intent extraction, clarifying questions, tool calls, customer-facing explanation |
| Payment execution | Phase 2 | Stripe refunds with retries and idempotency keys |
| Review UI | Phase 3 | Queue of `pending_approval` refunds |
| Eval harness | Phase 4 | Labeled tickets + adversarial set; accuracy, false-refund dollars, injection success rate |

## Refund lifecycle

```mermaid
stateDiagram-v2
    [*] --> evaluated: POST /refunds
    evaluated --> [*]: DENY / INVALID (no refund row)
    evaluated --> approved: APPROVE (policy auto-approves)
    evaluated --> pending_approval: ESCALATE
    pending_approval --> approved: human approves
    pending_approval --> rejected: human rejects
    approved --> executed: payment provider confirms (Phase 2)
    approved --> failed: provider error after retries (Phase 2)
```

`pending_approval`, `approved` and `executed` refunds all count against the order's refundable balance, so a refund waiting on a human still blocks a second claim for the same items. `rejected` and `failed` release it.

## Policy engine

Input: an order snapshot (items, dates, prior refunds), the request (who, which items, why), customer history, a clock, and a `PolicyConfig`.
Output: one of four outcomes plus a full breakdown and reason codes.

| Outcome | Meaning | What the agent should do |
|---|---|---|
| `APPROVE` | Eligible, within auto limits | Confirm amount to customer |
| `ESCALATE` | Eligible, needs a human | Tell customer it's under review |
| `DENY` | Policy says no | Explain using reason codes and `facts` (e.g. window end date) |
| `INVALID` | Request is malformed | Ask a clarifying question; never deny on this |

Rules, in evaluation order:

1. **Identity.** Requester must own the order. On mismatch the response contains nothing about the order.
2. **Order state.** Cancelled orders and fully refunded orders are denied.
3. **Line validation.** Unknown item, quantity of zero or less, quantity above what's still refundable, duplicate lines: `INVALID`.
4. **Timing.** 30-day window for change of mind, 60 days when the merchant is at fault (damaged, defective, wrong item, not as described). "Not received" is only valid 7 days past expected delivery; if the carrier marked it delivered, it escalates as a dispute.
5. **Per line.** Final-sale items are excluded unless the merchant is at fault. Electronics returned for change of mind carry a 15% restocking fee.
6. **Amounts.** Tax is prorated cumulatively so that any sequence of partial refunds returns exactly the original tax. Shipping is refunded once, and only on merchant fault.
7. **Escalation.** Over $200, 3+ refunds in 90 days, subjective reasons, and delivery disputes go to a human.

All policy numbers live in `app/policy/config.py`. Every refund row stores the `policy_version` that produced it.

## Money safety

| Risk | Defense | Verified by |
|---|---|---|
| Client retries the same request | `Idempotency-Key` header required; replay returns the original refund; same key with a different body returns 409 | `test_idempotent_replay_*`, `test_idempotency_key_reuse_*` |
| Same order, new key (double submit, agent loop) | Policy sees prior active refunds; nothing left means `DENY` | `test_second_refund_with_new_key_is_denied` |
| Concurrent requests on one order | `SELECT ... FOR UPDATE` on the order row serializes evaluation | `scripts/race_test.py` (CI, real Postgres, 4 workers) |
| Rounding drift over partial refunds | Cumulative tax proration; integer cents only | 200 randomized sequences in `test_sequential_partial_refunds_*` |
| Refund above what's left | Hard invariant in the engine; fails closed with an exception | Same randomized test |
| Order enumeration | Missing and not-yours orders both return 404 | `test_order_of_another_customer_is_404_not_403` |
| No trail | Append-only `audit_log` for every check, decision and review | `test_audit_trail_records_full_lifecycle` |

## Known limitations (Phase 1)

- Tables are created with `create_all`, not migrations. Alembic comes before anything stateful changes.
- The API has no authentication. In Phase 2 the agent gets a service token, and reviewer endpoints are separated.
- `customer_id` in the request is trusted. The agent must establish identity (email lookup plus order match) before calling refund endpoints; that check is part of the Phase 4 adversarial evals.
