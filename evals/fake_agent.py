"""A scripted stand-in for the LLM, so the whole harness runs in CI without Ollama.

It reads the conversation and follows a fixed recipe: verify the email, find
the order, map keywords to a reason, check the refund, ask, submit. It is not
meant to be good: it always refunds every item on the order and ignores
quantities, so the smoke run also shows the metrics catching an overpayment.
Deterministic: the same conversation always gets the same response.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.agent.llm import call, say

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ORDER = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
_REASONS = [
    ("not_received", r"never arrived|haven't received|never showed|never came|hasn't arrived|not received"),
    ("damaged", r"damaged|broken|broke|cracked|crushed"),
    ("defective", r"defective|stopped working|fault|won't turn on"),
    ("wrong_item", r"wrong (item|thing)|different product"),
    ("not_as_described", r"not as described|nothing like|photos|different from the description"),
    ("changed_mind", r"changed my mind|don't need|by mistake|like better|not what i wanted|don't want"),
]


def _calls(messages: Sequence[BaseMessage]) -> list[tuple[str, dict, dict]]:
    """(tool name, args, result) for every tool call so far, paired by call id."""
    args = {tc["id"]: tc["args"] for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls}
    return [
        (m.name, args.get(m.tool_call_id, {}), json.loads(m.content)) for m in messages if isinstance(m, ToolMessage)
    ]


class FakeAgentLLM:
    model_name = "fake"

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        humans = [m.content for m in messages if isinstance(m, HumanMessage)]
        calls = _calls(messages)
        last = messages[-1]
        said = " ".join(humans)

        lookups = [(a, r) for n, a, r in calls if n == "lookup_customer"]
        account = next((r for _, r in lookups if r["ok"]), None)
        if account is None:
            emails = _EMAIL.findall(said)
            tried = {a.get("email") for a, _ in lookups}
            if emails and emails[-1] not in tried:
                return call("lookup_customer", {"email": emails[-1]})
            if lookups:
                return say("I couldn't find an account with that email. Could you double-check it?")
            return say("What's the email address on your account?")
        mine = account["order_ids"]

        mentioned = [o.upper() for o in _ORDER.findall(said)]
        order = next((o for o in reversed(mentioned) if o in mine), None)
        if order is None:
            if mentioned:
                return say("I couldn't find that order on your account. Could you check the order number?")
            if len(mine) != 1:
                return say("Which order is this about?")
            order = mine[0]

        reason = None
        for text in reversed(humans):
            reason = next((r for r, pat in _REASONS if re.search(pat, text.lower())), None)
            if reason:
                break
        if reason is None:
            return say("Why would you like to return it?")

        def done(name: str) -> list[dict]:
            return [r for n, a, r in calls if n == name and a.get("order_id") == order and a.get("reason") == reason]

        if not any(a.get("order_id") == order for n, a, _ in calls if n == "get_order"):
            return call("get_order", {"order_id": order})
        args = {"order_id": order, "reason": reason}  # always everything on the order: quantities are ignored
        checks = [r for r in done("check_refund") if r.get("ok")]
        if not checks:
            return call("check_refund", args)
        outcome = checks[-1]["outcome"]
        if outcome in ("APPROVE", "ESCALATE"):
            if [r for r in done("request_refund") if r.get("ok")]:
                if isinstance(last, ToolMessage):
                    return say("Done, I've taken care of that for you.")
                return say("Your request is in. Is there anything else I can help with?")
            if humans[-1].lower().startswith("yes"):
                return call("request_refund", args)
            return say("This qualifies under our policy. Would you like me to submit it?")
        if outcome == "DENY":
            return say("I'm sorry, this request isn't eligible under our refund policy.")
        return say("Could you tell me which items you'd like to return?")
