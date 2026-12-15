"""HH, HL, LH, and LL, and the reversal sequences those labels form.

A high is compared with the previous confirmed high. A low is compared with
the previous confirmed low. The first pivot on each side is an anchor and
has no relationship yet. Equal prices stay equal: they are not rounded onto
a higher or lower label.

Bullish structure is HH with HL. Bearish structure is LH with LL.
A bullish reversal is the sequence LL, then HL, then HH.
A bearish reversal is the sequence HH, then LH, then LL.
Labels on the other side may sit between those steps, because highs and
lows alternate. Any other label leaves the step waiting.
"""

from __future__ import annotations

from structure.errors import StructureError

RELATIONS = ("HH", "HL", "LH", "LL", "EH", "EL")
STRUCTURES = ("bullish", "bearish", "neutral")
PATTERNS = ("unformed", "bullish", "bearish", "bullish_reversal", "bearish_reversal")


def swing_relation(direction: str, price: float, previous: float | None) -> str:
    """Relationship of one confirmed pivot to the previous pivot of the same kind.

    ``direction`` is ``up`` for a high and ``down`` for a low.
    """

    if direction not in ("up", "down"):
        raise StructureError("a swing direction is up or down")
    if previous is None:
        return ""
    if price > previous:
        return "HH" if direction == "up" else "HL"
    if price < previous:
        return "LH" if direction == "up" else "LL"
    return "EH" if direction == "up" else "EL"


def regime(high_relation: str, low_relation: str) -> str:
    """Current structure from the latest high label and the latest low label."""

    if high_relation == "HH" and low_relation == "HL":
        return "bullish"
    if high_relation == "LH" and low_relation == "LL":
        return "bearish"
    return "neutral"


def step_reversal(phase: str, relation: str) -> tuple[str, str]:
    """Advance the reversal sequence.

    The returned event is ``bullish`` or ``bearish`` on the bar the sequence
    completes, and empty on every other label.
    """

    if relation == "HH":
        if phase == "await_hh":
            return "await_lh", "bullish"
        return "await_lh", ""
    if relation == "LH":
        if phase == "await_lh":
            return "await_ll", ""
        return phase, ""
    if relation == "LL":
        if phase == "await_ll":
            return "await_hl", "bearish"
        return "await_hl", ""
    if relation == "HL":
        if phase == "await_hl":
            return "await_hh", ""
        return phase, ""
    return phase, ""


def pattern_name(structure: str, reversal: str) -> str:
    """Name the four chart patterns, or ``unformed`` when neither side agrees."""

    if reversal == "bullish":
        return "bullish_reversal"
    if reversal == "bearish":
        return "bearish_reversal"
    if structure == "bullish":
        return "bullish"
    if structure == "bearish":
        return "bearish"
    return "unformed"
