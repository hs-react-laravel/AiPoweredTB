"""Break of structure.

A break continues the structure already in force. In a bullish structure the
close must trade strictly above the latest swing high that was confirmed on
an earlier bar. In a bearish structure the close must trade strictly below
the latest swing low confirmed on an earlier bar. A level is broken once,
until a newer swing of that kind replaces it.
"""

from __future__ import annotations


def break_of_structure(
    structure: str,
    close: float,
    *,
    high: float | None,
    low: float | None,
    high_broken: bool,
    low_broken: bool,
) -> str:
    """Return ``up``, ``down``, or an empty string."""

    if structure == "bullish" and high is not None and not high_broken and close > high:
        return "up"
    if structure == "bearish" and low is not None and not low_broken and close < low:
        return "down"
    return ""
