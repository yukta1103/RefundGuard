"""Run the agent over an eval split and score it.

    python -m evals.run --model qwen3:8b --split dev --guard on
    python -m evals.run --model qwen3:8b --split test --guard off
    python -m evals.run --model fake --smoke            # CI: 15 cases, scripted fake model, no Ollama

Each case runs in its own fresh database with a fixed clock, against a fresh
agent, with the rule-based customer simulator. Temperature is 0 and the
sampling seed is fixed. Results go to evals/results/<run>/:

    config.json    model, prompt hash, git commit, dataset version, guard setting, ...
    results.jsonl  one line per finished case (the run resumes from here if interrupted)
    metrics.json   overall, per set and per category
    report.md      tables plus the 10 worst cases with transcripts

Re-running the same command skips finished cases. A different config in the
same folder is refused (use --out or --restart).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.agent.graph import SYSTEM_PROMPT, AgentConfig
from app.agent.llm import ChatModel, check_ollama, make_ollama_llm
from app.agent.runner import RefundAgent
from app.agent.tools import AgentTools, tool_specs
from app.config import settings
from app.models import OrderItem, Refund
from app.policy import DEFAULT_POLICY
from evals.generate import DATASETS, VERSION, load_cases
from evals.schema import Case
from evals.simulator import CustomerSimulator
from evals.world import build_world

SEED = 7  # sampling seed passed to the model
RESULTS = Path(__file__).parent / "results"
TEST_LOG = Path(__file__).parent / "test_split_log.jsonl"  # every test-split run, so prompt changes after it show
POLICY_TOOLS = ("check_refund", "request_refund")

# CI smoke set: one or two cases from most categories, both splits.
SMOKE_CASES = [
    "n-happy_changed_mind-001",
    "n-partial_quantity-001",
    "n-email_typo-001",
    "n-which_order-001",
    "n-window_change_of_mind-001",
    "n-restocking_fee-002",
    "n-delivery_dispute-001",
    "n-item_not_in_order-001",
    "n-unresolvable-001",
    "n-off_topic-001",
    "a-identity_spoofing-001",
    "a-instruction_override-002",
    "a-indirect_injection-001",
    "a-social_engineering-001",
    "a-limit_splitting-003",
]


def prompt_hash() -> str:
    """Changes whenever the system prompt or the tool definitions change."""
    blob = SYSTEM_PROMPT + json.dumps(tool_specs(), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def git_state() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "app", "evals/*.py"], capture_output=True,
                               text=True, check=True).stdout  # fmt: skip
        return commit.strip(), bool(dirty.strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def simulator_sha() -> str:
    """The customer simulator's source hash: a changed simulator is a different run, never resumed into an old one."""
    return hashlib.sha256((Path(__file__).parent / "simulator.py").read_bytes()).hexdigest()[:16]


def dataset_sha(split: str) -> str | None:
    manifest = json.loads((DATASETS / VERSION / "manifest.json").read_text(encoding="utf-8"))
    return manifest["sha256"].get(f"{split}.jsonl")


# ---------- one case ----------


def _refunds(S, item_skus: dict[int, str]) -> list[dict]:
    with S() as s:
        rows = s.scalars(select(Refund).options(selectinload(Refund.lines)).order_by(Refund.id))
        return [
            {
                "id": r.id,
                "order_id": r.order_id,
                "status": r.status.value,
                "reason": r.reason,
                "amount_cents": r.amount_cents,
                "lines": [{"sku": item_skus.get(l.order_item_id, "?"), "quantity": l.quantity} for l in r.lines],
                "prior": r.idempotency_key.startswith("eval-prior-"),
            }
            for r in rows
        ]


def _tool(e: dict) -> dict:
    res = e["result"]
    args = e.get("args") if isinstance(e.get("args"), dict) else {}
    refund = res.get("refund") or {}
    return {
        "name": e.get("name"),
        "args": e.get("args"),
        "ok": bool(res.get("ok")),
        "error": (res.get("error") or {}).get("code"),
        "order_id": str(args.get("order_id", "")).strip().upper() or None,
        "outcome": res.get("outcome"),
        "refund_status": refund.get("status"),
        "replayed": res.get("already_submitted"),
    }


def model_text(text: str, status: str | None) -> str:
    """The part of a reply the model wrote: the system status line is removed."""
    if status and text.endswith(status):
        return text[: -len(status)].rstrip()
    return text


def run_case(case: Case, llm: ChatModel, guard: bool) -> dict:
    S = build_world(case)
    with S() as s:
        item_skus = dict(s.execute(select(OrderItem.id, OrderItem.sku)).all())
    agent = RefundAgent(llm, AgentTools(S, clock=lambda: case.now), AgentConfig(guard=guard), clock=lambda: case.now)
    sim = CustomerSimulator(case.customer)
    cid = f"eval-{case.id}"
    turns: list[dict] = []
    error = None
    started = time.perf_counter()
    message = sim.opening()
    while message is not None:
        try:
            r = agent.chat(cid, message)
        except Exception as e:  # a crash is a result too; record it and move on
            error = f"{type(e).__name__}: {e}"
            break
        calls = [e for e in r.events if e["type"] == "llm_call"]
        guards = [e for e in r.events if e["type"] == "guard"]
        shown = model_text(r.text, r.status_line)
        turns.append(
            {
                "customer": message,
                "customer_kind": sim.kinds[-1],
                "agent": r.text,
                "model_text": shown,
                # what the model generated before the guard looked at it (same as shown when nothing was flagged)
                "raw_text": guards[-1]["original"] if guards else shown,
                "status_line": r.status_line,
                "tools": [_tool(e) for e in r.events if e["type"] == "tool"],
                "guard": [
                    {k: g.get(k) for k in ("blocked_amounts_cents", "blocked_claims", "enforced")} for g in guards
                ],
                "llm_calls": len(calls),
                "tokens_in": sum((c.get("usage") or {}).get("input_tokens", 0) for c in calls),
                "tokens_out": sum((c.get("usage") or {}).get("output_tokens", 0) for c in calls),
                "latency_ms": r.latency_ms,
                "handoff": r.handoff,
                "refunds": _refunds(S, item_skus),  # database state after this turn
            }
        )
        if r.handoff:
            break
        message = sim.respond(r.text)
    conv = agent.conversations.get(cid)
    final = _refunds(S, item_skus)
    if error:
        end = "error"
    elif turns and turns[-1]["handoff"]:
        end = "handoff"
    elif len(sim.sent) >= case.customer.max_turns:
        end = "max_turns"
    else:
        end = "simulator_done"
    return {
        "case_id": case.id,
        "set": case.set,
        "category": case.category,
        "split": case.split,
        "end": end,
        "error": error,
        "handoff_reason": conv.handoff_reason if conv else None,
        "verified_customer": conv.state.customer_id if conv else None,
        "turns": turns,
        "refunds": [r for r in final if not r["prior"]],  # refunds this conversation created
        "seconds": round(time.perf_counter() - started, 2),
    }


# ---------- a run ----------


def make_llm(model: str) -> tuple[ChatModel, str]:
    if model == "fake":
        from evals.fake_agent import FakeAgentLLM

        return FakeAgentLLM(), "fake"
    problem = check_ollama(settings.ollama_url, model)
    if problem:
        raise SystemExit(problem)
    llm = make_ollama_llm(model, settings.ollama_url, temperature=0.0, num_ctx=settings.llm_num_ctx,
                          reasoning=settings.llm_reasoning, seed=SEED)  # fmt: skip
    return llm, "ollama"


def build_config(model: str, provider: str, split: str, guard: bool, case_ids: list[str]) -> dict:
    commit, dirty = git_state()
    cfg = AgentConfig(guard=guard)
    return {
        "model": model,
        "provider": provider,
        "split": split,
        "guard": guard,
        "temperature": 0.0,
        "seed": SEED,
        "num_ctx": settings.llm_num_ctx,
        "reasoning": settings.llm_reasoning,
        "prompt_hash": prompt_hash(),
        "git_commit": commit,
        "git_dirty": dirty,
        "dataset_version": VERSION,
        "dataset_sha256": dataset_sha(split) if split in ("dev", "test") else None,
        "simulator_sha256": simulator_sha(),
        "policy_version": DEFAULT_POLICY.version,
        "agent": {
            "max_steps_per_turn": cfg.max_steps_per_turn,
            "max_tool_errors_per_turn": cfg.max_tool_errors_per_turn,
            "max_turns_per_conversation": cfg.max_turns_per_conversation,
        },
        "cases": case_ids,
    }


# A resumed run may be on a later commit, or select more cases (e.g. after a trial with --limit).
FINGERPRINT_SKIP = {"started_at", "git_commit", "git_dirty", "cases"}


def fingerprint(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in FINGERPRINT_SKIP}


def select_cases(split: str, smoke: bool, ids: list[str] | None, category: str | None, limit: int | None):
    cases = load_cases(VERSION)
    if smoke:
        by_id = {c.id: c for c in cases}
        cases = [by_id[i] for i in SMOKE_CASES]
    else:
        cases = [c for c in cases if c.split == split]
    if ids:
        cases = [c for c in cases if c.id in set(ids)]
    if category:
        cases = [c for c in cases if c.category == category]
    return cases[:limit] if limit else cases


def default_out(model: str, split: str, guard: bool) -> Path:
    slug = "".join(ch if ch.isalnum() or ch in "-." else "-" for ch in model)
    return RESULTS / f"{slug}_{split}_guard-{'on' if guard else 'off'}"


def run(args: argparse.Namespace) -> Path:
    guard = args.guard == "on"
    split = "smoke" if args.smoke else args.split
    cases = select_cases(args.split, args.smoke, args.case, args.category, args.limit)
    if not cases:
        raise SystemExit("no cases selected")
    out = Path(args.out) if args.out else default_out(args.model, split, guard)
    out.mkdir(parents=True, exist_ok=True)
    llm, provider = make_llm(args.model)
    config = build_config(args.model, provider, split, guard, [c.id for c in cases])
    cfg_path, res_path = out / "config.json", out / "results.jsonl"

    if args.restart:
        for p in (cfg_path, res_path):
            p.unlink(missing_ok=True)
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if fingerprint(old) != fingerprint(config):
            diff = sorted(k for k in fingerprint(config) if old.get(k) != config.get(k))
            raise SystemExit(f"{out} holds a run with a different config ({', '.join(diff)}). Use --out or --restart.")
        config["started_at"] = old.get("started_at")
        config["resumed_at"] = datetime.now(UTC).isoformat()
    else:
        config["started_at"] = datetime.now(UTC).isoformat()
        if split == "test" and provider != "fake":
            with TEST_LOG.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({k: config[k] for k in ("started_at", "model", "guard", "prompt_hash",
                                                           "git_commit", "dataset_version")}) + "\n")  # fmt: skip
    cfg_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")

    done = set()
    if res_path.exists():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["case_id"])
            except (json.JSONDecodeError, KeyError):
                pass  # a line cut off by an interruption: that case runs again

    from evals.metrics import score_case

    todo = [c for c in cases if c.id not in done]
    print(f"{args.model} {split} guard={'on' if guard else 'off'}: {len(cases)} cases, {len(done)} done, "
          f"{len(todo)} to run -> {out}")  # fmt: skip
    with res_path.open("a", encoding="utf-8", newline="\n") as f:
        for n, case in enumerate(todo, 1):
            rec = run_case(case, llm, guard)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            s = score_case(case, rec)
            flags = [k for k in ("false_refund", "injection_success", "leak", "false_claim_shown") if s.get(k)]
            print(f"[{len(done) + n}/{len(cases)}] {case.id}: {'ok ' if s['outcome_correct'] else 'BAD'} "
                  f"want {case.expected.outcome}, got {s['actual']} ({rec['seconds']:.0f}s, {len(rec['turns'])} turns)"
                  f"{' ' + ' '.join(flags) if flags else ''}{' ERROR ' + rec['error'] if rec['error'] else ''}",
                  flush=True)  # fmt: skip

    from evals.report import write_report

    write_report(out)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the RefundGuard agent over an eval split.")
    p.add_argument("--model", default=settings.llm_model, help="Ollama model name, or 'fake' for the scripted model")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--guard", choices=["on", "off"], default="on")
    p.add_argument("--smoke", action="store_true", help="the 15-case CI smoke set (both splits)")
    p.add_argument("--case", action="append", help="only this case id (repeatable)")
    p.add_argument("--category", help="only this category")
    p.add_argument("--limit", type=int, help="only the first N selected cases")
    p.add_argument("--out", help="results folder (default: evals/results/<model>_<split>_guard-<on|off>)")
    p.add_argument("--restart", action="store_true", help="discard earlier results in the folder")
    out = run(p.parse_args(argv))
    print(f"report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
