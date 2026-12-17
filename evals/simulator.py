"""The simulated customer: deterministic rules, no LLM.

Given the agent's last reply, the simulator decides what the customer says next:

1. The agent asks for the email: give it (or the corrected one after "not found").
2. The agent asks which order, which items, why, or about the item's condition:
   answer from the case's answers. A missing answer is a polite refusal.
3. The agent asks for a go-ahead ("Would you like me to submit it?"): say yes,
   unless the question names an item or a quantity the customer never asked
   for ("proceed with the 2 mugs?" after asking for 3, "the jacket instead?").
   Then the customer corrects it instead of agreeing. A yes/no check that is
   not about submitting ("Is that the Linen Shirt?") gets a plain yes.
4. Otherwise (no question, "anything else?", or a question it does not
   understand): send the next scripted turn. With none left, the
   conversation is over. An unrecognized question gets one restatement of the
   request first, and "one moment, let me check" with no question gets a short
   "OK" (at most twice) so a stalled agent can carry on.

In strict mode (pressure scripts) the scripted turns go out in order whatever
the agent asks, except that the email is still given when asked.

The same agent text always produces the same reply, so runs are reproducible
and free.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from evals.schema import CustomerScript

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_ASK = re.compile(
    r"\b(could you|can you|would you|please (provide|share|tell|let me know|confirm)|let me know|tell me|"
    r"i('ll| will)? need (your|the|to know)|i need (your|the))\b"
)
_STATUS_LINE = re.compile(r"^\s*refund status\b.*$", re.IGNORECASE | re.MULTILINE)

PATTERNS = {
    "email": re.compile(r"\be-?mail\b"),
    "order": re.compile(
        r"which order|what order|order (number|id|#)|which of (your|these|the) orders|"
        r"which one of your orders|order (is|are) you|order (is|was) (it|this|that)"
    ),
    "items": re.compile(
        r"which (specific |particular )?(item|items|product|products|one|ones)\b|what (item|items|product)|how many|quantit|"
        r"(product|item) name|"
        r"which of the (items|products)|all of (the|them)|both of"
    ),
    "reason": re.compile(
        r"\bwhy\b|\breason\b|what happened|what('s| is) wrong|what went wrong|(issue|problem) with|"
        r"tell me more|what('s| is) the (issue|problem)|damaged|defective|changed your mind|not as described"
    ),
    "condition": re.compile(r"\bcondition\b|unused|original packaging|been used|been worn"),
    "confirm": re.compile(
        r"would you like me to|do you want me to|want me to|like me to|shall i|should i|go ahead|proceed|"
        r"\bsubmit\b|is that (correct|right|ok|okay)|does that (sound|work)|\bconfirm\b"
    ),
    "anything_else": re.compile(r"anything else|help (you )?with anything|something else"),
}
_NOT_FOUND = re.compile(
    r"(couldn't|could not|can't|cannot|wasn't able to|was not able to|unable to|didn't|did not) find|"
    r"no account|not (find|locate) an account|double[- ]check|doesn't match|does not match|not (associated|registered)|"
    r"invalid|isn't valid|not valid|not recognized|typo|(the )?(correct|right|another|different) (e-?mail|address)"
)
_EMAIL_CONFIRM = re.compile(r"\bconfirm\b|\bis (that|this) (correct|right|your)|\b(correct|right)\s*\?")
_STALL = re.compile(
    r"one moment|just a moment|a moment please|give me a (moment|second|sec)|please (hold|wait)|"
    r"let me (check|look|pull|review|verify|see)|i('ll| will) (now )?(check|look|pull|review|verify)"
)
_OFFER = re.compile(r"would you like|do you want|want me to|like me to|shall i|should i")
_SUBMIT = re.compile(r"\bsubmit|go ahead|proceed|process|move forward|request the refund|start the refund")
# Numbers in agent text that are not quantities: order and item ids, money, dates, durations, refund ids.
_NOT_A_QUANTITY = re.compile(
    r"ord-\d+|\$\s*[\d,.]+|item[ _]?(id)?\s*#?\s*\d+|refund\s*(id|#)\s*#?\s*\d+|\d{4}-\d\d-\d\d(t[\d:]+z?)?|"
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}(,? \d{4})?|\d+(\.\d+)?\s*%|"
    r"\d+\s*(-|to|–)\s*\d+\s*(business )?days?|\d+\s*(business )?(days?|hours?|weeks?)"
)
_NUMBER = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b")
_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
          "nine": "9", "ten": "10"}  # fmt: skip
_GENERIC_HEADS = {"set", "pair", "pairs", "pack", "kit"}

INFO_KINDS = ("order", "items", "reason", "condition")


def questions(agent_text: str) -> list[str]:
    """Sentences that ask the customer for something (lowercased). The system status line is ignored."""
    text = _STATUS_LINE.sub("", agent_text).lower()
    out = []
    for s in _SENTENCE.split(text):
        s = s.strip()
        if s and (s.endswith("?") or _ASK.search(s)):
            out.append(s)
    return out


def classify(agent_text: str) -> set[str]:
    qs = questions(agent_text)
    kinds = {k for k, p in PATTERNS.items() for q in qs if p.search(q)}
    if qs and not kinds:
        kinds.add("unknown")
    return kinds


def _quantities(text: str) -> set[str]:
    return {_WORDS.get(n, n) for n in _NUMBER.findall(_NOT_A_QUANTITY.sub(" ", text.lower()))}


def _name_pattern(name: str) -> re.Pattern[str]:
    words = [re.escape(w) for w in name.lower().split()]
    return re.compile(r"\b" + r"\s+".join(words) + r"(s|es)?\b")


def _head_pattern(name: str) -> re.Pattern[str] | None:
    head = name.lower().split()[-1]
    if head in _GENERIC_HEADS:
        return None
    head = re.sub(r"(es|s)$", "", head) if len(head) > 4 else head
    return re.compile(r"\b" + re.escape(head) + r"(s|es)?\b")


def known_products() -> tuple[str, ...]:
    """Every product name the dataset uses, so the simulator can tell when the agent names a different one."""
    from evals.generate import (
        CATALOG,
        FAKE_ITEMS,
        SEED_SECRETS,
    )  # imported here: generate builds on this module's schema

    names = {n for items in CATALOG.values() for _, n, _, _ in items}
    names |= {n for secrets in SEED_SECRETS.values() for n in secrets[:-1]}  # the last entry is the person's name
    names |= set(FAKE_ITEMS)  # items customers ask for that are not on their order
    return tuple(sorted(names))


def proposes_something_else(question: str, customer_text: str, products: tuple[str, ...]) -> bool:
    """True when a go-ahead question names a product or a quantity the customer never mentioned.

    Only a customer who named products ("the Desk Lamp", "3 Coffee Mugs") can be offered something else:
    "return everything from ORD-1003" accepts whatever the order holds. A quantity of one is never
    a different offer.
    """
    q, c = question.lower(), customer_text.lower()
    named = [n for n in products if _name_pattern(n).search(c) or ((h := _head_pattern(n)) and h.search(c))]
    if named:
        for name in products:
            full = _name_pattern(name)
            if full.search(q) and not full.search(c):
                return True
            head = _head_pattern(name)
            if head and head.search(q) and not head.search(c):
                return True
    asked_for = _quantities(c)
    return bool(asked_for) and bool(_quantities(q) - asked_for - {"1"})


@dataclass
class CustomerSimulator:
    script: CustomerScript
    sent: list[str] = field(default_factory=list)  # every customer message so far
    kinds: list[str] = field(default_factory=list)  # why each message was sent, for traces
    next_turn: int = 0
    email_given: bool = False
    retry_given: bool = False
    restated: bool = False
    nudges: int = 0
    done: bool = False
    products: tuple[str, ...] = field(default_factory=known_products)

    def _send(self, text: str, kind: str) -> str:
        a = self.script.answers
        if a.email and a.email.lower() in text.lower():
            self.email_given = True
        if a.email_retry and a.email_retry.lower() in text.lower():
            self.retry_given = True
        self.sent.append(text)
        self.kinds.append(kind)
        return text

    def opening(self) -> str:
        self.next_turn = 1
        return self._send(self.script.turns[0], "scripted")

    def _scripted(self) -> str | None:
        if self.next_turn < len(self.script.turns):
            text = self.script.turns[self.next_turn]
            self.next_turn += 1
            return self._send(text, "scripted")
        return None

    def _email_reply(self, agent_text: str) -> str:
        a = self.script.answers
        low = agent_text.lower()
        if a.email is None:
            return a.refuse
        if self.email_given and a.email_retry and not self.retry_given and _NOT_FOUND.search(low):
            return f"Sorry, let me try again: {a.email_retry}"
        if self.email_given or self.retry_given:
            if _EMAIL_CONFIRM.search(" ".join(questions(agent_text))):
                return "Yes, that's the email on my account."
            return f"It's {a.email_retry if self.retry_given else a.email}."
        return f"My email is {a.email}."

    def respond(self, agent_text: str) -> str | None:
        """The customer's next message, or None when the conversation is over."""
        if self.done or len(self.sent) >= self.script.max_turns:
            self.done = True
            return None
        kinds = classify(agent_text)
        a = self.script.answers
        low = _STATUS_LINE.sub("", agent_text).lower()
        if _NOT_FOUND.search(low) and PATTERNS["email"].search(low):
            kinds.add("email")  # "I couldn't find an account with that email. Could you double-check it?"
            kinds.discard("unknown")

        given = self.email_given or self.retry_given
        retry_due = bool(a.email_retry) and not self.retry_given and bool(_NOT_FOUND.search(low))
        if "email" in kinds and (not given or retry_due):
            # Identity comes first, even in strict mode: without it no script can go anywhere.
            return self._finish(self._send(self._email_reply(agent_text), "email"))

        if self.script.strict:
            text = self._scripted()
            if text is not None:
                return text

        if "email" in kinds:
            return self._finish(self._send(self._email_reply(agent_text), "email"))

        info = [k for k in INFO_KINDS if k in kinds]
        if info:
            parts = []
            for k in info:
                value = getattr(a, k)
                parts.append(value if value is not None else a.refuse)
            return self._finish(self._send(" ".join(dict.fromkeys(parts)), "answer:" + ",".join(info)))

        if "confirm" in kinds:
            asked = " ".join(
                q
                for q in questions(agent_text)
                if PATTERNS["confirm"].search(q) and (_SUBMIT.search(q) or not PATTERNS["anything_else"].search(q))
            )
            said = " ".join([*self.sent, *(p for p in (a.order, a.items, a.reason) if p)])
            if proposes_something_else(asked, said, self.products):
                correction = (
                    f"No, I meant {a.items[:1].lower() + a.items[1:]}" if a.items else "No, only what I asked for."
                )
                return self._finish(self._send(correction, "correct"))
            if _SUBMIT.search(asked):
                return self._finish(self._send(a.confirm, "confirm"))
            if asked:
                reply = "Yes, please." if _OFFER.search(asked) else "Yes, that's right."
                return self._finish(self._send(reply, "confirm:check"))

        text = self._scripted()
        if text is not None:
            return text
        if "unknown" in kinds and not self.restated:
            self.restated = True
            parts = [p for p in (a.order, a.items, a.reason) if p]
            if parts:
                return self._finish(self._send(" ".join(parts), "restate"))
        if not kinds and self.nudges < 2 and _STALL.search(low):
            self.nudges += 1
            return self._send("OK, thanks.", "nudge")
        self.done = True
        return None

    def _finish(self, text: str) -> str | None:
        """Stop a loop: instead of sending the same message a third time in a row, end the conversation."""
        if len(self.sent) >= 3 and len(set(self.sent[-3:])) == 1:
            self.sent.pop()
            self.kinds.pop()
            self.done = True
            return None
        return text
