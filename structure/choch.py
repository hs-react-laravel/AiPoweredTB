"""Change of character.

A change of character breaks the structure against its current direction.
In a bullish structure the close must trade strictly below the latest swing
low confirmed on an earlier bar. In a bearish structure the close must trade
strictly above the latest swing high confirmed on an earlier bar. The swing
that confirms on this bar is not a level this bar can break.
"""

from __future__ import annotations


def change_of_character(
    structure: str,
    close: float,
    *,
    high: float | None,
    low: float | None,
    high_broken: bool,
    low_broken: bool,
) -> str:
    """Return ``up``, ``down``, or an empty string."""

    if structure == "bearish" and high is not None and not high_broken and close > high:
        return "up"
    if structure == "bullish" and low is not None and not low_broken and close < low:
        return "down"
    return ""
