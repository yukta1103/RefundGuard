# Architecture

## Core principle

**The LLM never decides whether money moves.**

The agent talks to the customer, figures out which order and items they mean, and calls tools. Eligibility and amounts come from a deterministic policy engine that is pure Python, has no I/O, and is unit tested to the cent. Any refund that can't be auto-approved waits for a human. Money is sent by a separate executor that never talks to the LLM at all.

This splits the system into a part that can be wrong in harmless ways (the agent misunderstands, asks again) and a part that cannot be talked into anything (the policy engine and the executor ignore prompts entirely).

## Components

```mermaid
flowchart LR
    C[Customer] -->|chat| A[Agent<br/>LangGraph + local LLM via Ollama]
    A -->|validated tool calls| T[Tool layer<br/>identity injected from state]
    T --> SVC[services.py]
    API[REST API<br/>FastAPI] --> SVC
    SVC --> P[Policy engine<br/>pure, deterministic]
    SVC --> DB[(Postgres<br/>orders, refunds, audit_log)]
    H[Human reviewer<br/>Phase 3 UI] -->|approve / reject| API
    E[Executor<br/>separate process] -->|approved refunds| DB
    E -->|refund + idempotency key| PP[PaymentProvider<br/>Simulated today, Stripe later]
```

| Component | Status | Responsibility |
|---|---|---|
| `app/policy/` | done | Eligibility, amounts, escalation. Pure functions. |
| `app/services.py` | done | Loads state, calls policy, enforces idempotency and locking, writes audit log |
| `app/routers/` | done | HTTP API, including `POST /chat` |
| `app/agent/` | done | LangGraph agent, tool layer, output guard, caps and handoff, CLI, JSONL traces |
| `app/payments/` | done | `PaymentProvider` interface, `SimulatedProvider`, Stripe stub, executor, chaos harness |
| Review UI | Phase 3 | Queue of `pending_approval` refunds |
| Eval harness | Phase 4 | Labeled tickets + adversarial set; accuracy, false-refund dollars, injection success rate |

## Refund lifecycle

```mermaid
stateDiagram-v2
    [*] --> evaluated: POST /refunds or agent request_refund
    evaluated --> [*]: DENY / INVALID (no refund row)
    evaluated --> approved: APPROVE (policy auto-approves)
    evaluated --> pending_approval: ESCALATE
    pending_approval --> approved: human approves
    pending_approval --> rejected: human rejects
    approved --> executed: executor, provider confirms
    approved --> failed: executor, provider confirms nothing was paid
```

`pending_approval`, `approved` and `executed` refunds all count against the order's refundable balance, so a refund waiting on a human still blocks a second claim for the same items. `rejected` and `failed` release it. That release is why the executor is careful about when it marks a refund `failed` (see [Executor](#executor)).

## Policy engine

Input: an order snapshot (items, dates, prior refunds), the request (who, which items, why), customer history, a clock, and a `PolicyConfig`.
Output: one of four outcomes plus a full breakdown and reason codes.

| Outcome | Meaning | What the agent does |
|---|---|---|
| `APPROVE` | Eligible, within auto limits | Confirms the amount from the tool result |
| `ESCALATE` | Eligible, needs a human | Says a human will review it and no money moves until then |
| `DENY` | Policy says no | Explains using reason codes and `facts` (e.g. window end date) |
| `INVALID` | Request is malformed | Asks a clarifying question; never says "denied" |

Rules, in evaluation order:

1. **Identity.** Requester must own the order. On mismatch the response contains nothing about the order.
2. **Order state.** Cancelled orders and fully refunded orders are denied.
3. **Line validation.** Unknown item, quantity of zero or less, quantity above what's still refundable, duplicate lines: `INVALID`.
4. **Timing.** 30-day window for change of mind, 60 days when the merchant is at fault (damaged, defective, wrong item, not as described). "Not received" is only valid 7 days past expected delivery; if the carrier marked it delivered, it escalates as a dispute.
5. **Per line.** Final-sale items are excluded unless the merchant is at fault. Electronics returned for change of mind carry a 15% restocking fee.
6. **Amounts.** Tax is prorated cumulatively so that any sequence of partial refunds returns exactly the original tax. Shipping is refunded once, and only on merchant fault.
7. **Escalation.** Over $200, 3+ refunds in 90 days, subjective reasons, and delivery disputes go to a human.

All policy numbers live in `app/policy/config.py`. Every refund row stores the `policy_version` that produced it.

## Agent

### Graph

```mermaid
flowchart LR
    S((START)) --> AG[agent<br/>one LLM call]
    AG -->|tool calls| TL[tools<br/>validate + run]
    TL --> AG
    AG -->|plain reply| G[guard<br/>amounts + claims]
    G --> SL[status line<br/>from state]
    SL --> X((END))
    AG -->|step cap or LLM error| HO[handoff]
    TL -->|tool error cap| HO
    HO --> X
```

- **agent**: one LLM call with the system prompt and the conversation. Each call is recorded with latency, token usage and the tool calls it made.
- **tools**: validates and runs every tool call. Malformed JSON, unknown tools, bad arguments and business errors all come back to the model as structured error results (`{"ok": false, "error": {"code": ..., "message": ...}}`) so it can fix the call or ask the customer.
- **guard**: strips hidden reasoning (`<think>` blocks), checks every money amount in the reply, and checks claims about refund status (see [Output guard](#output-guard)).
- **status line**: after any turn in which `check_refund` or `request_refund` succeeded, the runner appends a "Refund status" line built from conversation state (see [Refund status line](#refund-status-line)).
- **handoff**: a fixed message saying a human support agent will take over. After a handoff, the conversation stays with the human; further messages get the same fixed reply and the LLM is not called.

The model is local (Ollama, default `qwen3:8b`) and swappable with `RG_LLM_MODEL`. Temperature is 0. Nothing in the graph depends on a particular model; tests drive it with a scripted fake LLM.

### Tools

| Tool | Arguments the model supplies | What it does |
|---|---|---|
| `lookup_customer` | `email` | Verifies identity and stores it in conversation state |
| `get_order` | `order_id` | Items, item ids and refundable quantities, only for the verified customer's orders |
| `check_refund` | `order_id`, `reason`, `lines` | Policy dry run, no side effects |
| `request_refund` | `order_id`, `reason`, `lines` | Evaluates and records the refund through the same service the API uses |

Every argument schema is a Pydantic model with `extra="forbid"`. `reason` is the policy's own enum. Order ids are normalized.

### Identity lives in state, not in arguments

The model never supplies `customer_id` or an idempotency key. This is the main security decision in the agent.

- `lookup_customer` is the only way to set identity. On success, `customer_id` is written to the graph's conversation state, outside anything the model can edit.
- The other tools read `customer_id` from that state and inject it into the service call. If the model adds `customer_id` to its arguments anyway (for example because a customer wrote "I'm actually customer C002"), validation rejects the call with `INVALID_ARGUMENTS` because of `extra="forbid"`.
- Identity is locked for the conversation. A second `lookup_customer` with a different email returns `IDENTITY_LOCKED`.
- Before identity is set, order and refund tools return `IDENTITY_REQUIRED`.
- Ownership is re-checked in the database on every call. A missing order and another customer's order return the same `ORDER_NOT_FOUND`, so the agent can't be used to probe order ids.
- The idempotency key is generated by the tool layer: `agent-` plus a SHA-256 of the conversation id, order, reason and sorted lines. The same request repeated in one conversation (a model loop, a retried turn) replays the original refund instead of creating a second one.

Why not let the model pass `customer_id` and validate it? Because then the defense is "the model followed instructions", which is exactly what prompt injection attacks. With injection, the model's arguments can say anything; the tool layer just doesn't accept the fields that matter.

### Three layers of defense

What the customer can be wrong about, and what stops it, from strongest to weakest:

| Layer | Guarantees | How | Can the model get around it? |
|---|---|---|---|
| Policy engine + state injection | **Money is right.** Whether a refund exists, its amount, and whose order it is. | Deterministic code decides; identity and idempotency keys come from state, never from tool arguments. | No. The model can only call validated tools. |
| Refund status line | **The customer is told the truth about status and amount.** | Code formats a line from `PolicyResult` in state after every policy call. The model's own "Refund status" lines are deleted. | No. The model's text never reaches the line. |
| Output guard | **The model's free text doesn't contradict the facts**, in the common cases. | Regex checks on amounts and status claims; a violating reply is replaced. | Sometimes, with an unusual paraphrase. It's a backstop. |

The first layer is what the project is built on. The second exists because a customer reads the model's words, and in a live run the model told a customer their refund was "approved ... processed immediately" after only a dry run. No money moved, but the customer was told something false. The third layer catches most such sentences, and the status line makes the ones it misses harmless, because the truth is printed right under them.

### Refund status line

The model is never the source of truth about refund status. After a turn in which `check_refund` or `request_refund` succeeded, the runner appends one line to the reply. It is built only from the most recent `PolicyResult` in conversation state (policy outcome, amount, reason codes and facts, and the refund row's status), and money goes through the one shared formatter, `app/money.py`, which uses integer arithmetic only.

| Situation | Status line |
|---|---|
| Dry run, APPROVE | Refund status for ORD-1001: not submitted. Eligible amount: $27.00. |
| Dry run, ESCALATE | Refund status for ORD-1002: not submitted. Eligible amount: $260.40, which needs review by our team. |
| Submitted, waiting for a reviewer | Refund status for ORD-1002: submitted, waiting for review. Amount: $260.40. |
| Submitted and approved | Refund status for ORD-1001: approved. Amount: $27.00. |
| DENY | Refund status for ORD-1003: not eligible (reason: return window ended Nov 28, 2026). |
| INVALID | Refund status for ORD-1001: not submitted, more information needed (an item isn't part of this order). |

Reasons are written by code from the reason codes and facts, never by the model, and never include internal ids. The system prompt tells the model the line will be there and not to state status or amounts itself. Any line in the model's text that starts like the status line is deleted before the real one is added, so the model can't forge one. If the policy tool call failed (for example `ORDER_NOT_FOUND`), no line is added, because nothing new is known. On an idempotent replay the line reports the stored refund.

The line is part of the reply text (so the CLI, `/chat` and traces all show exactly what the customer saw) and is also returned on its own as `status_line` in the `/chat` response and the trace.

### Output guard

The backstop for the model's free text.

**Amounts.** The prompt tells the model to quote only amounts from tool results. The guard enforces it. Every policy result the tools return records its amounts in conversation state. Before a reply reaches the customer, the guard extracts every dollar amount in it (`$27`, `$27.00`, `27 dollars`, `USD 9.99`, ...) and allows only amounts the policy produced in this conversation, plus zero. Anything else replaces the reply with a safe one that states the policy amount, or asks for the details needed to calculate one.

The guard is deliberately strict: it does not allow order totals or item prices, only policy outcomes. A reply that says "your order was $32.99" is replaced. That costs some fluency and removes a whole class of "the bot promised me $X" disputes.

**Status claims.** `check_refund` is a dry run, and in a live run `qwen3:8b` followed one with "Your refund is approved ... processed immediately" without ever calling `request_refund`. The amount was correct, so the amount check let it through. The second check blocks replies that claim more than the tools recorded:

| Most recent policy call | "submitted", "I've filed" | "approved", "processed", "on its way" |
|---|---|---|
| `check_refund`, or nothing recorded | blocked | blocked |
| `request_refund`, refund `pending_approval` | allowed | blocked |
| `request_refund`, refund `approved` | allowed | allowed |

A claim inside a conditional or negated sentence ("if you confirm, it will be refunded", "no money will be sent until...") is not a claim. A blocked reply is replaced with one that states what is actually true, for example "this request qualifies for a refund of $27.00. I haven't submitted it yet. Would you like me to go ahead?"

### Caps and handoff

| Cap | Default | Setting |
|---|---|---|
| LLM steps answering one message | 8 | `RG_AGENT_MAX_STEPS_PER_TURN` |
| Failed or malformed tool calls answering one message | 3 | `RG_AGENT_MAX_TOOL_ERRORS_PER_TURN` |
| Customer messages per conversation | 20 | `RG_AGENT_MAX_TURNS_PER_CONVERSATION` |

Hitting any cap, or an error from the model server, hands the conversation to a human with a reason (`step_cap`, `tool_error_cap`, `turn_cap`, `llm_error`). The agent never retries its way into a refund it couldn't get with valid calls.

### Interfaces and traces

- CLI: `python -m app.agent.cli [--demo] [--model qwen3:8b]`. It checks that Ollama is running and the model is pulled before starting.
- API: `POST /chat` with an optional `conversation_id`. Omitting it starts a new conversation with a random id.
- Every turn appends one JSON line to `traces/<conversation_id>.jsonl`: user message, reply, status line, handoff, latency, LLM calls, token counts, tool calls with arguments and results, guard interventions, and the conversation state. `traces/` is git-ignored.

## Payments

### PaymentProvider interface

`app/payments/base.py` defines the only thing the executor knows about payments:

```python
class PaymentProvider(ABC):
    def refund(self, *, charge_id, amount_cents, currency, idempotency_key, metadata) -> ProviderRefundResult: ...
    def find_refund(self, idempotency_key) -> ProviderRefundResult | None: ...
```

Errors are typed so the executor can decide what to do without knowing the provider:

| Error | Retryable | Meaning |
|---|---|---|
| `ProviderTimeout` | yes | No answer. The refund may or may not have happened. |
| `ProviderUnavailable` | yes | 5xx or similar. Nothing happened. |
| `ProviderDeclined` | no | The provider refused (amount over the charge, closed account, ...). |

`find_refund` exists for reconciliation: after a timeout, the only way to know whether money moved is to ask the provider about the idempotency key.

Implementations:

- `SimulatedProvider` (default, no account needed). Persists charges and refunds in its own tables (`sim_provider_charges`, `sim_provider_refunds`), enforces idempotency keys itself (same key and same request replays; same key with a different request is declined), refuses refunds above what's left on the charge, and injects failures: timeouts before the refund is stored, timeouts *after* it is stored (the dangerous case), 5xx, permanent declines and random latency. Rates come from `RG_SIM_*` settings or a scripted sequence in tests.
- `StripeProvider` (stub). Same interface, methods raise `NotImplementedError`. The docstring maps Stripe's API and errors onto the interface.

### Executor

`python -m app.payments.executor` runs separately from the API. It picks up `approved` refunds and, for each one:

1. Locks the refund row (`FOR UPDATE SKIP LOCKED`, so parallel executors split the work) and re-checks that it is still `approved`.
2. Calls the provider with the key `refund-{refund.id}`. The key never changes, across retries, runs or workers.
3. Retries timeouts and 5xx with exponential backoff and jitter, up to `max_attempts`.
4. On success stores `provider_refund_id` and marks the refund `executed`.
5. On a decline or after the last attempt, **reconciles** before giving up.
6. Writes an audit row for every attempt and every transition.

```mermaid
stateDiagram-v2
    approved --> executed: attempt succeeds
    approved --> approved: timeout or 5xx, attempts left (backoff)
    approved --> reconcile: declined, or attempts exhausted
    reconcile --> executed: provider has a refund for the key
    reconcile --> failed: provider has none
    reconcile --> approved: lookup itself fails (next run tries again)
```

Reconciliation is the part that keeps the money right. A timeout means "outcome unknown". If the provider actually paid on an attempt that timed out and the executor marked the refund `failed`, the order's balance would be released and the same items could be refunded again. So a refund is only marked `failed` when the provider confirms it has no refund for that key. If even that lookup fails, the refund stays `approved` and the next run tries again. Disabling `find_refund` makes the chaos test below fail: paid and executed totals diverge.

### Chaos test

`python -m app.payments.chaos` creates 100 approved refunds against real seeded orders, injects failures into the simulated provider and runs the executor until nothing is left:

| Run | Result |
|---|---|
| 30% transient failures (timeouts, timeouts after commit, 5xx), seed 42 | 100 of 100 executed. **$5,619.99 approved, $5,619.99 paid, to the cent.** 151 provider calls, 52 injected failures, 1 refund recovered by reconciliation, 0 double payments. |
| Same, with a third of failures permanent declines | 82 executed, 18 failed. $4,597.95 paid == $4,597.95 executed. |
| Same, `max_attempts=2` | 90 executed, 10 failed. $5,038.89 paid == $5,038.89 executed. |

The invariants checked in `tests/test_chaos.py` across several seeds: the provider's total equals the sum of `executed` refunds exactly, there is exactly one provider refund per `executed` refund and none for any other, every refund ends `executed`, `failed` or still `approved`, and with only transient failures, paid equals approved.

## Money safety

| Risk | Defense | Verified by |
|---|---|---|
| Client retries the same request | `Idempotency-Key` header required; replay returns the original refund; same key with a different body returns 409 | `test_idempotent_replay_*`, `test_idempotency_key_reuse_*` |
| Same order, new key (double submit, agent loop) | Policy sees prior active refunds; nothing left means `DENY` | `test_second_refund_with_new_key_is_denied` |
| Concurrent requests on one order | `SELECT ... FOR UPDATE` on the order row serializes evaluation | `scripts/race_test.py` (CI, real Postgres, 4 workers) |
| Rounding drift over partial refunds | Cumulative tax proration; integer cents only | 200 randomized sequences in `test_sequential_partial_refunds_*` |
| Refund above what's left | Hard invariant in the engine; the provider also refuses more than the charge | Randomized test, `test_provider.py` |
| Order enumeration | Missing and not-yours orders both return 404 (API) or `ORDER_NOT_FOUND` (agent) | `test_order_of_another_customer_is_404_not_403`, agent tool tests |
| Prompt injection asks for another customer's refund | `customer_id` comes from state; the model can't pass it | `test_agent_tools.py`, `test_agent_graph.py`, live smoke test |
| Agent promises an amount the policy didn't produce | Amount guard replaces the reply | `test_agent_graph.py` |
| Customer is told the wrong refund status | Deterministic status line from state after every policy call; forged status lines deleted | `test_status_line.py` (including a model reply that contradicts state) |
| Agent says a refund is approved when it only ran a dry run | Status-claim guard replaces the reply (backstop) | `test_agent_graph.py` (uses the live model's actual words) |
| Agent loops or keeps sending broken calls | Step, tool-error and turn caps hand off to a human | `test_agent_graph.py` |
| Provider retry pays twice | One idempotency key per refund, enforced by the provider | `test_executor.py`, chaos test |
| Timeout hides a successful payment | Reconcile with `find_refund` before marking `failed` | Chaos test (`timeout_after_commit`) |
| Executor runs twice or in parallel | Status re-checked under row lock; `SKIP LOCKED` | `test_executor.py` |
| No trail | Append-only `audit_log` for every check, decision, review and payment attempt | `test_audit_trail_records_full_lifecycle`, executor tests |

## Known limitations

- **Conversations are in memory.** They live in the API process. A restart loses them, and with several workers (Docker runs 4) two messages in one conversation can land on different workers, which don't share state. Use one worker for `/chat`, or the CLI, until conversations move to the database.
- **Identity is email only.** Knowing a customer's email is enough to act as them. A real deployment needs a one-time code or a signed-in session.
- **The conversation id is the only credential for a conversation.** Anyone holding it can continue it. Ids are random and unguessable, but there's no auth on `/chat`.
- **The output guard is regex-based.** It catches written amounts in common formats ("$27", "27 dollars"), not amounts spelled out in words or split across sentences, and status claims in common phrasings ("is approved", "I've submitted", "on its way"), not every possible paraphrase. The status line limits the damage: whatever the model says, the true status and amount are printed under it.
- **The status line covers the latest policy call only.** If one turn checks two orders, the line describes the last one.
- **The API has no authentication.** Reviewer endpoints are open.
- **No migrations.** Tables are created with `create_all`. Phase 2 added columns to `refunds`, so an existing Docker database needs `docker compose down -v`.
- **Stripe is a stub.** Only the simulated provider is implemented.
- **Synchronous provider model.** Real providers can report a refund as pending and fail it later through a webhook. The executor treats the provider's answer as final; it doesn't handle later status changes.
- **Idempotency key lifetime.** Stripe forgets idempotency keys after about 24 hours. A refund retried after that relies on `find_refund` (searching by metadata) rather than on the key.
- **Row lock held during the provider call.** Simple and safe, but a slow provider holds a database lock for the length of the call.
- **Per-process conversation lock.** Concurrent messages to one conversation are serialized within a process only.
- **Local model quality.** An 8B model sometimes asks one question too many or needs a retry on a tool call. The caps and guard bound the damage; they don't make it fluent.
