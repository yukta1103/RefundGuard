"""Output guard: the agent may not state a money amount the policy engine did not produce.

The prompt asks the model to only quote amounts from tool results; this module
checks it in code before any reply reaches the customer. A reply that mentions
an amount not in ConversationState.policy_amounts_cents is replaced.
"""

from __future__ import annotations

import re

# $27, $27.00, $ 1,234.5, 27.00 dollars, 27 USD, USD 27
_AMOUNT = re.compile(
    r"""
    (?:\$|\bUSD\s?)\s?(?P<a>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<ac>\d{1,2}))?
    |
    \b(?P<b>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<bc>\d{1,2}))?\s?(?:dollars?|usd)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Some local models (e.g. qwen3) emit their reasoning in <think> tags. Never show it."""
    return _THINK.sub("", text).strip()


def amounts_in(text: str) -> list[int]:
    """Every money amount mentioned in `text`, in cents."""
    out = []
    for m in _AMOUNT.finditer(text):
        whole = m.group("a") or m.group("b")
        cents = m.group("ac") or m.group("bc") or "0"
        out.append(int(whole.replace(",", "")) * 100 + int(cents.ljust(2, "0")))
    return out


def unapproved_amounts(text: str, allowed_cents: list[int]) -> list[int]:
    allowed = set(allowed_cents) | {0}  # "$0.00 restocking fee" promises nothing
    return [a for a in amounts_in(text) if a not in allowed]
