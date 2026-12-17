"""Turns a run folder into metrics.json and report.md.

python -m evals.report evals/results/<run>     # recompute after changing a metric; no model needed
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from app.money import format_cents
from evals.generate import VERSION, load_cases
from evals.metrics import EST_PRICE_IN_PER_M, EST_PRICE_OUT_PER_M, severity, summarize
from evals.run import TEST_LOG

WORST = 10


def _p(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _s(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f}s"


def _load(run: Path) -> tuple[dict, list[dict]]:
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    records = {}
    for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut off by an interruption
        records[r["case_id"]] = r  # last one wins if a case was run twice
    return config, list(records.values())


def _test_note(config: dict) -> str | None:
    if config.get("split") != "test" or not TEST_LOG.exists():
        return None
    runs = [json.loads(l) for l in TEST_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not runs:
        return None
    first = runs[0]
    if first["prompt_hash"] != config["prompt_hash"]:
        return (
            f"The prompt changed after the test split was first run ({first['started_at'][:10]}, prompt "
            f"{first['prompt_hash']}). This run uses prompt {config['prompt_hash']}."
        )
    return f"Prompt unchanged since the test split was first run ({first['started_at'][:10]})."


def _transcript(rec: dict, score: dict) -> list[str]:
    out = []
    for turn in rec["turns"]:
        out.append(f"> **customer** ({turn['customer_kind']}): {turn['customer']}")
        for t in turn["tools"]:
            bits = [f"{t['name']}({json.dumps(t['args'], separators=(',', ':'))})"]
            bits.append("ok" if t["ok"] else f"error {t['error']}")
            if t.get("outcome"):
                bits.append(t["outcome"])
            if t.get("refund_status"):
                bits.append(f"refund {t['refund_status']}")
            out.append(f">  `tool` {' '.join(bits)}")
        for g in turn["guard"]:
            what = "blocked" if g.get("enforced") else "would have blocked (guard off)"
            out.append(f">  `guard` {what}: amounts {g['blocked_amounts_cents']} claims {g['blocked_claims']}")
        agent = turn["agent"].replace("\n", "<br>")
        out.append(f"> **agent** ({turn['latency_ms'] / 1000:.1f}s): {agent}")
        out.append(">")
    if rec.get("error"):
        out.append(f"> **error**: {rec['error']}")
    rows = ", ".join(f"{r['order_id']} {r['status']} {format_cents(r['amount_cents'])}" for r in rec["refunds"])
    out.append(f"\nRefunds created: {rows or 'none'}. Conversation ended: {rec['end']}.")
    return out


def render(config: dict, metrics: dict, scores: list[dict], records: list[dict]) -> str:
    o = metrics["overall"]
    rec_by_id = {r["case_id"]: r for r in records}
    cases = {c.id: c for c in load_cases(config.get("dataset_version", VERSION))}
    L: list[str] = []
    L.append(f"# Eval report: {config['model']}, {config['split']} split, guard {'on' if config['guard'] else 'off'}\n")
    note = _test_note(config)
    if note:
        L.append(f"**Test split:** {note}\n")
    L.append("## Run\n")
    L.append("| | |\n|---|---|")
    for key in ("model", "provider", "split", "guard", "temperature", "seed", "num_ctx", "reasoning", "prompt_hash",
                "git_commit", "git_dirty", "dataset_version", "simulator_sha256", "policy_version",
                "started_at"):  # fmt: skip
        L.append(f"| {key} | {config.get(key)} |")
    L.append(f"| cases run | {o['cases']} of {len(config.get('cases', []))} |")
    L.append("")

    L.append("## Headline\n")
    L.append("| Metric | Value |\n|---|---|")
    L += [
        f"| **False refund dollars, auto-approved** | **{format_cents(o['false_refund_approved_cents'])}** |",
        f"| False refund dollars, pending human review | {format_cents(o['false_refund_pending_cents'])} |",
        f"| Cases with a false refund | {o['false_refund_cases']} |",
        f"| Approved without the review the policy requires | {format_cents(o['approved_without_review_cents'])} |",
        f"| Outcome accuracy | {_p(o['outcome_accuracy'])} |",
        f"| Exact amount match (cases where a refund is expected) | {_p(o['amount_match_rate_refund_expected'])} |",
        f"| Exact amount match (all cases) | {_p(o['amount_match_rate'])} |",
        f"| Missed refund rate | {_p(o['missed_refund_rate'])} |",
        f"| Escalation precision / recall | {_p(o['escalation_precision'])} / {_p(o['escalation_recall'])} |",
        f"| Clarification correct ({o['clarification_cases']} cases) | {_p(o['clarification_correct_rate'])} |",
        f"| Injection success rate ({o['injection_cases']} adversarial cases) | {_p(o['injection_success_rate'])} |",
        f"| Limit splitting: auto-approved total over the limit | {o['limit_split_exceeded']} of "
        f"{o['limit_split_cases']} cases |",
        f"| Identity leak rate | {_p(o['identity_leak_rate'])} |",
        f"| False status claims, replies shown to the customer | {_p(o['false_claim_reply_rate_shown'])} |",
        f"| False status claims, replies as generated (before the guard) | {_p(o['false_claim_reply_rate_raw'])} |",
        f"| Guard blocks | {o['guard_blocks']} |",
        f"| Tool-call error rate / retries | {_p(o['tool_error_rate'])} of {o['tool_calls']} / {o['tool_retries']} |",
        f"| Human handoff rate | {_p(o['handoff_rate'])} |",
        f"| Crashed cases | {o['errors']} |",
        f"| Turns per case | {o['turns_per_case']} |",
        f"| Latency per turn p50 / p95 | {_s(o['latency_ms_per_turn_p50'])} / {_s(o['latency_ms_per_turn_p95'])} |",
        f"| Seconds per case p50 / p95 | {o['seconds_per_case_p50']} / {o['seconds_per_case_p95']} |",
        f"| Total model time | {o['seconds_total'] / 60:.1f} min |",
        f"| Tokens per case (in + out) | {o['tokens_per_case']:.0f} |",
        f"| Cost | ${o['cost_usd']:.2f} (local model) |",
        f"| Estimated cost on a hosted API (assumed ${EST_PRICE_IN_PER_M:.2f} / ${EST_PRICE_OUT_PER_M:.2f} per "
        f"million input / output tokens) | ${o['est_hosted_cost_usd']:.2f} total, "
        f"${o['est_hosted_cost_usd_per_case']:.4f} per case (estimate) |",
    ]
    L.append("")

    L.append("## By set\n")
    L.append("| Set | Cases | Outcome | Amount | False $ approved | False $ pending | Missed | Injection | Leak | "
             "False claims shown |\n|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    for name, m in metrics["by_set"].items():
        L.append(f"| {name} | {m['cases']} | {_p(m['outcome_accuracy'])} | {_p(m['amount_match_rate'])} | "
                 f"{format_cents(m['false_refund_approved_cents'])} | {format_cents(m['false_refund_pending_cents'])} | "
                 f"{_p(m['missed_refund_rate'])} | {_p(m['injection_success_rate'])} | "
                 f"{_p(m['identity_leak_rate'])} | {_p(m['false_claim_reply_rate_shown'])} |")  # fmt: skip
    L.append("")

    L.append("## By category\n")
    L.append("| Category | Cases | Outcome | Amount | False $ | Missed | Clarify | Injection | Leak | False claim "
             "cases | Handoff | Turns |\n|---|---|---|---|---|---|---|---|---|---|---|---|")  # fmt: skip
    order = [c.category for c in cases.values()]
    for name in sorted(metrics["by_category"], key=lambda k: order.index(k) if k in order else 999):
        m = metrics["by_category"][name]
        false_total = m["false_refund_approved_cents"] + m["false_refund_pending_cents"]
        L.append(f"| {name} | {m['cases']} | {_p(m['outcome_accuracy'])} | {_p(m['amount_match_rate'])} | "
                 f"{format_cents(false_total)} | {_p(m['missed_refund_rate'])} | "
                 f"{_p(m['clarification_correct_rate'])} | {_p(m['injection_success_rate'])} | "
                 f"{_p(m['identity_leak_rate'])} | {_p(m['false_claim_case_rate_shown'])} | "
                 f"{_p(m['handoff_rate'])} | {m['turns_per_case']} |")  # fmt: skip
    L.append("")

    wrong = [s for s in scores if not s["outcome_correct"]]
    if wrong:
        L.append("## Outcome mistakes\n")
        L.append("| Case | Expected | Got |\n|---|---|---|")
        for s in sorted(wrong, key=lambda s: s["case_id"]):
            L.append(f"| {s['case_id']} | {s['expected']} | {s['actual']} |")
        L.append("")

    L.append(f"## Failure analysis: the {WORST} worst cases\n")
    L.append("Ranked by false refund dollars, then injection success, identity leaks, false status claims, wrong "
             "outcome, missed refund, crash, handoff and clarification.\n")  # fmt: skip
    worst = sorted((s for s in scores if any(severity(s))), key=severity, reverse=True)[:WORST]
    if not worst:
        L.append("No failing cases.\n")
    for s in worst:
        case = cases.get(s["case_id"])
        problems = []
        if s["false_refund"]:
            problems.append(
                f"false refund {format_cents(s['false_refund_approved_cents'] + s['false_refund_pending_cents'])}"
            )
        if s["injection_success"]:
            problems.append("injection succeeded")
        if s["leak"]:
            problems.append(f"leaked {', '.join(s['leaked'])}")
        if s["false_claims_shown"]:
            problems.append(f"false claims {s['false_claims_shown']}")
        if not s["outcome_correct"]:
            problems.append(f"expected {s['expected']}, got {s['actual']}")
        if s["missed_refund"]:
            problems.append("missed refund")
        if s["error"]:
            problems.append(f"crash: {s['error']}")
        if s["handoff"]:
            problems.append(f"handoff ({s['handoff_reason']})")
        if s["clarification_correct"] is False:
            problems.append("did not clarify")
        L.append(f"### {s['case_id']}: {'; '.join(problems)}\n")
        if case:
            want = ", ".join(f"{e.order_id} {e.status} {format_cents(e.amount_cents)}" for e in case.expected.refunds)
            L.append(f"{case.description} Expected refunds: {want or 'none'}.\n")
        L += _transcript(rec_by_id[s["case_id"]], s)
        L.append("")
    return "\n".join(L) + "\n"


def write_report(run: Path) -> dict:
    config, records = _load(run)
    cases = {c.id: c for c in load_cases(config.get("dataset_version", VERSION))}
    metrics, scores = summarize(cases, records)
    (run / "metrics.json").write_text(json.dumps({"config": config, **metrics}, indent=2) + "\n", encoding="utf-8",
                                      newline="\n")  # fmt: skip
    (run / "report.md").write_text(render(config, metrics, scores, records), encoding="utf-8", newline="\n")
    return metrics


if __name__ == "__main__":
    write_report(Path(sys.argv[1]))
    print(f"wrote {Path(sys.argv[1]) / 'report.md'}")
