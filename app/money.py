"""Money formatting. Amounts are integer cents everywhere; this is the only place they become text."""

from __future__ import annotations


def format_cents(cents: int) -> str:
    """2700 -> "$27.00", 5 -> "$0.05", 123456 -> "$1,234.56", -150 -> "-$1.50".

    Integer arithmetic only: no float ever touches an amount.
    """
    if isinstance(cents, bool) or not isinstance(cents, int):
        raise TypeError(f"amount must be integer cents, got {type(cents).__name__}")
    sign = "-" if cents < 0 else ""
    dollars, rest = divmod(abs(cents), 100)
    return f"{sign}${dollars:,}.{rest:02d}"
