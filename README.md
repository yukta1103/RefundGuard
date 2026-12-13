# RefundGuard

A customer-support refund agent built so that an LLM can never talk itself, or be talked, into an unauthorized refund.

> **Status: Phase 1 of 6 complete** (policy engine, API, money-safety guarantees). The LLM agent, Stripe integration, review UI and adversarial evals are next. See [Roadmap](#roadmap).

## The idea

Most "AI refund agent" demos let the model decide. This one doesn't. The LLM handles conversation and tool calls; a deterministic, fully tested policy engine decides eligibility and amounts; anything risky waits for a human. Full design in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results so far

| What | Result |
|---|---|
| Test suite | 247 tests passing (policy rules, API flows, 200 randomized money-invariant checks) |
| Concurrency, **with** row lock | 50 simultaneous requests, different idempotency keys, same order: **1 refund created, 49 denied** (3/3 runs) |
| Concurrency, **without** row lock | 20 simultaneous requests: **11 refunds created, $600.38 paid out on a $54.58 order** |
| Partial-refund rounding | Any sequence of partial refunds sums to the order total exactly, to the cent (200 random orders) |

The second row is why the lock exists. It's measured, not assumed: `scripts/race_test.py` runs in CI against real Postgres with 4 workers.

## Quickstart

```bash
docker compose up --build          # Postgres + seed data + API on :8000
open http://localhost:8000/docs    # interactive API docs
```

Without Docker:

```bash
pip install -e ".[dev]"
pytest                              # uses in-memory SQLite, no setup needed
```

## Try it

```bash
# Who is this customer?
curl "localhost:8000/customers/lookup?email=maya@example.com"

# Dry run: what would policy say? (no side effects)
curl -X POST localhost:8000/refunds/check -H 'content-type: application/json' \
  -d '{"order_id":"ORD-1002","customer_id":"C001","reason":"changed_mind"}'
# -> ESCALATE: OVER_AUTO_LIMIT, RESTOCKING_FEE

# Create it (Idempotency-Key is required)
curl -X POST localhost:8000/refunds -H 'content-type: application/json' \
  -H "Idempotency-Key: $(uuidgen)" \
  -d '{"order_id":"ORD-1002","customer_id":"C001","reason":"changed_mind"}'

# Human approves
curl -X POST localhost:8000/refunds/1/approve -H 'content-type: application/json' -d '{"reviewer":"yukta"}'

# Full audit trail
curl "localhost:8000/audit?order_id=ORD-1002"
```

Seeded orders each exercise one policy path:

| Order | Scenario | Expected |
|---|---|---|
| ORD-1001 | Small item, delivered 5 days ago | APPROVE |
| ORD-1002 | $280 headphones, changed mind | ESCALATE + 15% restocking fee |
| ORD-1003 | Delivered 45 days ago | DENY for changed mind, APPROVE for damaged |
| ORD-1004 | Basket with a final-sale scarf | APPROVE, scarf excluded |
| ORD-1005 | Shipped, 12 days overdue | APPROVE as not received, shipping included |
| ORD-1006 | Shipped, 2 days overdue | DENY, too early to claim |
| ORD-1007 | Carrier says delivered, customer says no | ESCALATE as delivery dispute |
| ORD-1008 | Cancelled | DENY |
| ORD-1009 | 6 wine glasses | Partial refunds |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/customers/lookup?email=` | Resolve customer and their orders |
| GET | `/orders/{id}?customer_id=` | Order details with refundable quantities |
| POST | `/refunds/check` | Policy dry run |
| POST | `/refunds` | Evaluate and record (requires `Idempotency-Key`) |
| GET | `/refunds`, `/refunds/{id}` | Inspect |
| POST | `/refunds/{id}/approve`, `/reject` | Human review |
| GET | `/audit?order_id=` | Audit trail |

## Project layout

```
app/
  policy/        pure policy engine + config (no I/O)
  services.py    DB glue: locking, idempotency, audit
  routers/       FastAPI endpoints (the agent's tool surface)
  models.py      SQLAlchemy models, money in integer cents
  seed.py        scenario data
tests/           policy unit tests, API tests
scripts/         race_test.py (concurrency proof)
docs/            ARCHITECTURE.md
```

## Roadmap

- [x] **Phase 1:** Orders service, policy engine, idempotency, row locking, audit log, CI
- [ ] **Phase 2:** LLM agent (LangGraph) with tool calling; Stripe test-mode refund execution with retries
- [ ] **Phase 3:** Human review queue UI
- [ ] **Phase 4:** Eval harness: 250+ labeled tickets, 50+ prompt-injection and social-engineering attacks; metrics: decision accuracy, false-refund dollars, injection success rate, latency, cost per ticket, compared across models
- [ ] **Phase 5:** Tracing (Langfuse/OpenTelemetry), Alembic migrations, auth
- [ ] **Phase 6:** Demo video
