"""Persistence, pullback depth, and impulse strength.

Persistence is the trailing run of labels that agree with the current
structure: HH and HL while bullish, LH and LL while bearish. Strength folds
that run into ``(0, 1)`` as ``n / (n + 1)``. Quality is whether the latest
high label and the latest low label tell the same story.

The impulse is the latest with-trend leg. The retracement is the latest
counter-trend leg divided by the with-trend leg it pulled back from.
"""

from __future__ import annotations

from structure.swing_geometry import Swing

_BULL = frozenset({"HH", "HL"})
_BEAR = frozenset({"LH", "LL"})
_KNOWN = _BULL | _BEAR | frozenset({"EH", "EL"})


def persistence(relations: tuple[str, ...] | list[str], structure: str) -> int:
    """Trailing labels that match ``structure``."""

    if structure == "bullish":
        matching = _BULL
    elif structure == "bearish":
        matching = _BEAR
    else:
        return 0
    count = 0
    for label in reversed(tuple(relations)):
        if label in matching:
            count += 1
            continue
        if label in _KNOWN:
            break
    return count


def quality(high_relation: str, low_relation: str) -> str:
    """``agreement``, ``one_sided``, ``conflict``, or ``unformed``."""

    high_known = high_relation in _KNOWN
    low_known = low_relation in _KNOWN
    if not high_known and not low_known:
        return "unformed"
    if high_known and low_known:
        pair = {high_relation, low_relation}
        if pair <= _BULL or pair <= _BEAR:
            return "agreement"
        return "conflict"
    return "one_sided"


def strength(run: int, structure: str) -> float:
    """Map a persistence run onto ``(0, 1)``. An unformed structure scores 0."""

    if structure not in ("bullish", "bearish") or run < 1:
        return 0.0
    return run / (run + 1)


def impulse_and_retracement(swings: tuple[Swing, ...] | list[Swing], structure: str) -> tuple[float | None, float | None]:
    """Latest with-trend magnitude, and the pullback ratio that preceded or followed it."""

    if structure == "bullish":
        with_trend, counter = "up", "down"
    elif structure == "bearish":
        with_trend, counter = "down", "up"
    else:
        return None, None
    impulse: float | None = None
    retracement: float | None = None
    last_with: float | None = None
    for swing in swings:
        if swing.magnitude <= 0:
            continue
        if swing.direction == with_trend:
            last_with = float(swing.magnitude)
            impulse = last_with
        elif swing.direction == counter and last_with:
            retracement = float(swing.magnitude) / last_with
    return impulse, retracement
