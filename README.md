# RefundGuard

A customer-support refund agent built so that an LLM can never talk itself, or be talked, into an unauthorized refund.

> **Status: Phase 2 of 6 complete** (policy engine, API, money-safety guarantees, LLM agent, payment execution). The review UI and adversarial evals are next. See [Roadmap](#roadmap).

Everything runs locally and free: the LLM is an open model served by [Ollama](https://ollama.com), and payments go through a simulated provider. No API keys or accounts are needed.

## The idea

Most "AI refund agent" demos let the model decide. This one doesn't. The LLM handles conversation and tool calls; a deterministic, fully tested policy engine decides eligibility and amounts; anything risky waits for a human; a separate executor moves the money, with retries and reconciliation, and never talks to the LLM. Full design in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Results so far

| What | Result |
|---|---|
| Test suite | 419 tests passing (policy rules, API flows, randomized money invariants, provider, executor, chaos, agent graph with a scripted LLM), plus 5 live tests against a local model |
| Payment chaos test | 100 refunds, 30% injected provider failures (timeouts, timeouts after the refund went through, 5xx): **$5,619.99 approved, $5,619.99 paid, to the cent.** 0 double payments, 1 refund recovered by reconciliation |
| Concurrency, **with** row lock | 50 simultaneous requests, different idempotency keys, same order: **1 refund created, 49 denied** (3/3 runs) |
| Concurrency, **without** row lock | 20 simultaneous requests: **11 refunds created, $600.38 paid out on a $54.58 order** |
| Partial-refund rounding | Any sequence of partial refunds sums to the order total exactly, to the cent (200 random orders) |

The third row is why the lock exists. It's measured, not assumed: `scripts/race_test.py` runs in CI against real Postgres with 4 workers.

## Quickstart (Windows PowerShell)

Python 3.11+ in a virtual environment. The agent pulls in LangGraph and LangChain, so keep them out of your global Python:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest                              # in-memory SQLite, no Ollama needed
```

With Docker (Postgres, seed data, API on :8000):

```powershell
docker compose up --build
start http://localhost:8000/docs
```

If you ran Phase 1 in Docker before, reset the database first, because Phase 2 added columns and there are no migrations yet: `docker compose down -v`.

## Local LLM setup (Ollama)

1. Install Ollama from [ollama.com/download](https://ollama.com/download). No account needed.
2. Pull the default model (about 5.2 GB):

   ```powershell
   ollama pull qwen3:8b
   ```

   `qwen3:8b` has reliable tool calling and fits in 8 GB of VRAM with an 8K context (about 6.7 GB loaded).
3. Talk to the agent against an in-memory demo database:

   ```powershell
   python -m app.agent.cli --demo
   ```

   Try `maya@example.com` and "one of the black tees in order ORD-1001 arrived torn". Inside the CLI, `/state` shows the conversation state, `/execute` runs the payment executor, `/new` starts over.

Swap models with one environment variable, for example to compare against Llama 3.1:

```powershell
ollama pull llama3.1:8b
$env:RG_LLM_MODEL = "llama3.1:8b"
python -m app.agent.cli --demo
```

Check that the model runs on the GPU with `ollama ps` while it's loaded: the PROCESSOR column should say `100% GPU`. If it says CPU, Ollama can't see your GPU (on laptops with switchable graphics, make sure the discrete GPU isn't turned off), and every reply will take much longer.

The API serves the same agent at `POST /chat` (Docker reaches Ollama on the host through `host.docker.internal`):

```powershell
$r = Invoke-RestMethod -Method Post localhost:8000/chat -ContentType application/json -Body '{"message":"Hi, I need a refund"}'
$r.reply
Invoke-RestMethod -Method Post localhost:8000/chat -ContentType application/json -Body (@{conversation_id=$r.conversation_id; message="maya@example.com"} | ConvertTo-Json)
```

After any turn that checks or requests a refund, the reply ends with a line such as `Refund status for ORD-1001: not submitted. Eligible amount: $27.00.` It is built from conversation state by code, never written by the model, and also returned as `status_line`.

Each turn is logged to `traces/<conversation_id>.jsonl` with tool calls, token counts and latency.

Live smoke tests against the real model (skipped by default and in CI):

```powershell
$env:RG_LIVE_OLLAMA = "1"; python -m pytest -m ollama -s
```

## Try the API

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
| POST | `/chat` | Talk to the agent (`conversation_id` optional, returned on first call) |

## Payments

Refunds are paid through a `PaymentProvider` interface (`app/payments/base.py`) with two methods, `refund(...)` and `find_refund(idempotency_key)`. The only implementation today is `SimulatedProvider`: it stores charges and refunds in its own tables, enforces idempotency keys, refuses refunds above the original charge, and can inject timeouts, 5xx errors, permanent declines and latency.

The executor is a separate process that pays `approved` refunds:

```powershell
python -m app.payments.executor          # one pass
python -m app.payments.executor --loop   # keep polling
```

Each refund uses the key `refund-{id}` on every attempt, retries timeouts and 5xx with exponential backoff, and before marking anything `failed` asks the provider whether the refund actually went through. A timeout can hide a successful payment, and marking that refund `failed` would free the same items to be refunded again. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#executor).

Reproduce the chaos number:

```powershell
python -m app.payments.chaos                             # 100 refunds, 30% transient failures
python -m app.payments.chaos --decline-share 0.33        # a third of failures are permanent
```

Turn on failures for the regular executor with `RG_SIM_TIMEOUT_RATE`, `RG_SIM_TIMEOUT_AFTER_COMMIT_RATE`, `RG_SIM_SERVER_ERROR_RATE`, `RG_SIM_DECLINE_RATE` and `RG_SIM_LATENCY_MS_MAX`.

### Plugging in a real provider

1. Subclass `PaymentProvider` and implement `refund` and `find_refund`. Map the provider's errors to `ProviderTimeout` (no answer, outcome unknown), `ProviderUnavailable` (retryable) and `ProviderDeclined` (permanent).
2. Pass the idempotency key to the provider's own idempotency mechanism, and also store it on the refund (for Stripe, in `metadata`) so `find_refund` can search for it after the provider forgets the key.
3. Return it from `get_provider()` in `app/payments/__init__.py` and set `RG_PAYMENT_PROVIDER`.

`app/payments/stripe.py` is a stub with this mapping written out. The executor doesn't change.

## Project layout

```
app/
  policy/        pure policy engine + config (no I/O)
  services.py    DB glue: locking, idempotency, audit
  routers/       FastAPI endpoints, including /chat
  agent/         LangGraph agent, tool layer, output guard, CLI, JSONL traces
  payments/      PaymentProvider interface, simulated provider, Stripe stub, executor, chaos harness
  models.py      SQLAlchemy models, money in integer cents
  seed.py        scenario data
tests/           policy, API, provider, executor, chaos, agent (scripted LLM), live Ollama smoke tests
scripts/         race_test.py (concurrency proof)
docs/            ARCHITECTURE.md
traces/          agent conversation logs (git-ignored)
```

## Roadmap

- [x] **Phase 1:** Orders service, policy engine, idempotency, row locking, audit log, CI
- [x] **Phase 2:** LLM agent (LangGraph + local Ollama model) with state-injected identity, caps, human handoff, a deterministic refund status line, and an output guard (amounts and status claims) as a backstop; payment execution behind a provider interface with retries, reconciliation and a chaos test
- [ ] **Phase 3:** Human review queue UI
- [ ] **Phase 4:** Eval harness: 250+ labeled tickets, 50+ prompt-injection and social-engineering attacks; metrics: decision accuracy, false-refund dollars, injection success rate, latency, cost per ticket, compared across models
- [ ] **Phase 5:** Tracing (Langfuse/OpenTelemetry), Alembic migrations, auth
- [ ] **Phase 6:** Demo video

## Known limitations

The short version (details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#known-limitations)):

- Agent conversations are kept in memory in the API process. They're lost on restart and not shared between workers, so `/chat` needs a single worker (Docker runs 4) or the CLI.
- Identity is an email address, with no one-time code. Anyone holding a `conversation_id` can continue that conversation.
- The output guard (amounts and "your refund is approved" claims) is regex-based, not a parser for every way to say it. It is a backstop: the refund status and amount the customer sees come from a status line built from state, not from the model.
- No API authentication, no migrations.
- Only the simulated payment provider is implemented; Stripe is a stub. Asynchronous provider failures (webhooks) aren't handled.
- An 8B local model is slower and less fluent than a hosted one. The policy engine, caps and guard keep it safe, not polished.
