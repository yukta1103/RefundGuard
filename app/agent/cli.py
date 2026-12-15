"""Chat with the refund agent in the terminal.

    python -m app.agent.cli --demo                 # in-memory seeded database, no Postgres needed
    python -m app.agent.cli                        # uses RG_DATABASE_URL
    python -m app.agent.cli --demo --model llama3.1:8b

Commands while chatting:
    /state     show the verified identity and refunds in this conversation
    /execute   run the payment executor once (pays approved refunds)
    /new       start a new conversation
    /quit      exit
"""

from __future__ import annotations

import argparse
import sys
import uuid

from app.config import settings
from app.money import format_cents


def _demo_backend():
    """Fresh in-memory database seeded relative to now, plus a simulated provider with the charges."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.db import Base
    from app.payments import SimulatedProvider
    from app.seed import register_sim_charges, seed

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    provider = SimulatedProvider(
        create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    )
    with Session() as s:
        seed(s)
        register_sim_charges(s, provider)
    return Session, provider


def _real_backend():
    from app.db import SessionLocal
    from app.payments import get_provider

    return SessionLocal, get_provider()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Chat with the RefundGuard agent (local Ollama model).")
    p.add_argument("--model", default=settings.llm_model, help=f"Ollama model (default: {settings.llm_model})")
    p.add_argument("--demo", action="store_true", help="use an in-memory seeded database")
    p.add_argument("--conversation-id", default=None)
    args = p.parse_args(argv)

    from app.agent.factory import build_agent
    from app.agent.llm import check_ollama, make_ollama_llm
    from app.models import Refund, utcnow
    from app.payments.executor import Executor

    problem = check_ollama(settings.ollama_url, args.model)
    if problem:
        print(problem, file=sys.stderr)
        return 1

    Session, provider = _demo_backend() if args.demo else _real_backend()
    llm = make_ollama_llm(
        args.model, settings.ollama_url, settings.llm_temperature, settings.llm_num_ctx, settings.llm_reasoning
    )
    agent = build_agent(Session, clock=utcnow, llm=llm, model_name=args.model)
    conversation_id = args.conversation_id or uuid.uuid4().hex

    print(f"RefundGuard agent | model {args.model} | conversation {conversation_id}")
    print(f"Traces: {settings.traces_dir}/{conversation_id}.jsonl | /help for commands")
    if args.demo:
        print("Demo customers: maya@example.com, raj@example.com, lena@example.com, tom@example.com")
    print()

    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text in ("/quit", "/exit"):
            return 0
        if text == "/help":
            print(__doc__.split("Commands while chatting:")[1])
            continue
        if text == "/new":
            conversation_id = uuid.uuid4().hex
            print(f"(new conversation {conversation_id})\n")
            continue
        if text == "/state":
            st = agent.conversation(conversation_id).state
            with Session() as s:
                rows = [s.get(Refund, rid) for rid in st.refund_ids]
            print(f"  verified as: {st.customer_name or '-'} ({st.email or 'not verified'})")
            for r in rows:
                print(f"  refund #{r.id} {r.order_id} {r.status.value} {format_cents(r.amount_cents)}")
            print()
            continue
        if text == "/execute":
            summary = Executor(Session, provider).run_once()
            print(f"  executor: {summary.as_dict()}\n")
            continue

        reply = agent.chat(conversation_id, text)
        print(f"agent> {reply.text}")
        tools = [
            e["name"] + ("" if e["result"]["ok"] else f" ({e['result']['error']['code']})")
            for e in reply.events
            if e["type"] == "tool"
        ]
        meta = f"{reply.latency_ms / 1000:.1f}s"
        if tools:
            meta += " | tools: " + ", ".join(tools)
        if reply.handoff:
            meta += f" | HANDOFF: {reply.handoff_reason}"
        print(f"       [{meta}]\n")


if __name__ == "__main__":
    raise SystemExit(main())
