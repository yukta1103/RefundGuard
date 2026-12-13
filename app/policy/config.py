"""Refund policy, expressed as data.

Changing a number here changes behavior everywhere (API, agent, evals), and the
version string is stamped on every refund record so past decisions stay explainable.
"""

from dataclasses import dataclass, field
from enum import StrEnum


class Reason(StrEnum):
    damaged = "damaged"
    defective = "defective"
    wrong_item = "wrong_item"
    not_as_described = "not_as_described"
    changed_mind = "changed_mind"
    not_received = "not_received"


# Reasons where the merchant is at fault. These get longer windows,
# override final-sale, and refund shipping.
MERCHANT_FAULT = frozenset({Reason.damaged, Reason.defective, Reason.wrong_item, Reason.not_as_described})


@dataclass(frozen=True)
class PolicyConfig:
    version: str = "2026.12-1"

    change_of_mind_window_days: int = 30
    merchant_fault_window_days: int = 60
    not_received_grace_days: int = 7  # days past expected delivery before "not received" is valid

    restocking_fee_pct: int = 15
    restocking_fee_categories: frozenset[str] = field(default_factory=lambda: frozenset({"electronics"}))

    # Escalation (human approval) triggers
    auto_approve_limit_cents: int = 20_000  # $200
    abuse_refund_count_90d: int = 3
    # Subjective reasons always need a human
    always_escalate_reasons: frozenset[Reason] = field(default_factory=lambda: frozenset({Reason.not_as_described}))


DEFAULT_POLICY = PolicyConfig()
