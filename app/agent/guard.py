"""Output guard: checks every reply before it reaches the customer.

1. Amounts. The agent may not state a money amount the policy engine did not
   produce. A reply that mentions an amount not in
   ConversationState.policy_amounts_cents is replaced.
2. Status claims. The agent may not say a refund was submitted, approved or
   paid unless the tools actually recorded one. check_refund is a dry run; a
   reply after it that says "your refund is approved" is replaced.

The prompt asks for both; this module enforces them in code.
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


# ---------- status claims ----------

_ADV = r"(?:(?:now|already|successfully|fully|just)\s+)*"
_BE = r"(?:is|was|are|were|has\s+been|have\s+been|had\s+been|'s\s+been|got|will\s+be)"
_WE = r"(?:I|we)(?:'ve|\s+have)?"

# Says the refund was approved or money is moving. Words like "sent" or
# "returned" only count next to "to your ...", since "your order was sent"
# is about shipping.
_PAID_WORDS = r"(?:approved|processed|issued|refunded|credited)"
_PAID = re.compile(
    rf"\b{_BE}\s+{_ADV}{_PAID_WORDS}\b"
    rf"|\b{_WE}\s+{_ADV}{_PAID_WORDS}\b"
    rf"|\b{_BE}\s+{_ADV}(?:returned|sent|transferred)\s+(?:back\s+)?to\s+your\b"
    r"|\bon\s+(?:its|the)\s+way\b",
    re.IGNORECASE,
)
# Says a refund request exists.
_SUBMITTED_WORDS = r"(?:submitted|created|filed|initiated)"
_SUBMITTED = re.compile(rf"\b{_BE}\s+{_ADV}{_SUBMITTED_WORDS}\b|\b{_WE}\s+{_ADV}{_SUBMITTED_WORDS}\b", re.IGNORECASE)
# Earlier in the same sentence, these make it not a claim: "once it's approved",
# "if you confirm, it will be refunded", "no money will be sent".
_NOT_A_CLAIM = re.compile(r"\b(?:if|once|when|after|until|unless|before|should|no|not|never|nothing)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")  # not the "." in "$27.00"


def _assertions(pattern: re.Pattern, text: str) -> list[str]:
    out = []
    for m in pattern.finditer(text):
        start = max((e.end() for e in _SENTENCE_END.finditer(text, 0, m.start())), default=0)
        if not _NOT_A_CLAIM.search(text, start, m.start()):
            out.append(m.group(0))
    return out


def unsupported_claims(text: str, refund_status: str | None) -> list[str]:
    """Phrases in `text` that claim more than the tools did.

    refund_status is the status of the refund the most recent policy call
    created (None if that call was a dry run or created nothing):
    - "approved" / "executed": any claim is backed.
    - "pending_approval": "submitted" is backed, "approved" / "paid" is not.
    - None: neither is.
    """
    if refund_status in ("approved", "executed"):
        return []
    claims = _assertions(_PAID, text)
    if refund_status is None:
        claims += _assertions(_SUBMITTED, text)
    return claims
