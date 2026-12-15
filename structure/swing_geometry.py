"""Confirmed swing records.

A swing is the leg that ends at a pivot. ``magnitude`` and ``duration_ms``
are measured from the previous confirmed pivot. The first pivot is the
anchor of the path, so both are zero.

``pivot_time_ms`` is the open time of the candle that printed the extreme.
``confirmed_at_ms`` is the close time of the candle that first proved the
reversal. A historical replay may show the swing at ``confirmed_at_ms``
and must not show it earlier.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from structure.errors import StructureError

SWING_COLUMNS = (
    "scale",
    "direction",
    "pivot_price",
    "pivot_time_ms",
    "confirmed_at_ms",
    "magnitude",
    "duration_ms",
    "pivot_index",
    "confirm_index",
)


@dataclass(frozen=True)
class Swing:
    """One confirmed pivot and the leg that ended there."""

    scale: str
    direction: str
    pivot_price: float
    pivot_time_ms: int
    confirmed_at_ms: int
    magnitude: float
    duration_ms: int
    pivot_index: int
    confirm_index: int

    def record(self) -> dict:
        return {
            "scale": self.scale,
            "direction": self.direction,
            "pivot_price": self.pivot_price,
            "pivot_time_ms": self.pivot_time_ms,
            "confirmed_at_ms": self.confirmed_at_ms,
            "magnitude": self.magnitude,
            "duration_ms": self.duration_ms,
        }


def assemble_swings(
    pivots: list[tuple[str, float, int, int]],
    open_time_ms: np.ndarray,
    available_at_ms: np.ndarray,
    *,
    scale: str,
) -> tuple[Swing, ...]:
    """Build swing records from ``(kind, price, pivot_index, confirm_index)`` rows.

    ``kind`` is ``high`` or ``low``. A high ends an up leg. A low ends a down leg.
    """

    swings: list[Swing] = []
    previous: Swing | None = None
    for kind, price, pivot_index, confirm_index in pivots:
        if kind not in ("high", "low"):
            raise StructureError("a pivot kind is high or low")
        if confirm_index < pivot_index:
            raise StructureError("a swing cannot be confirmed before its pivot")
        pivot_time = int(open_time_ms[pivot_index])
        confirmed_at = int(available_at_ms[confirm_index])
        pivot_known = int(available_at_ms[pivot_index])
        if confirmed_at < pivot_known:
            raise StructureError("confirmation time is earlier than the pivot candle close")
        if previous is None:
            magnitude = 0.0
            duration = 0
        else:
            magnitude = abs(float(price) - previous.pivot_price)
            duration = pivot_time - previous.pivot_time_ms
            if duration < 0:
                raise StructureError("pivot times must move forward")
        swing = Swing(
            scale=scale,
            direction="up" if kind == "high" else "down",
            pivot_price=float(price),
            pivot_time_ms=pivot_time,
            confirmed_at_ms=confirmed_at,
            magnitude=magnitude,
            duration_ms=duration,
            pivot_index=int(pivot_index),
            confirm_index=int(confirm_index),
        )
        swings.append(swing)
        previous = swing
    return tuple(swings)


def swing_frame(swings: tuple[Swing, ...] | list[Swing]) -> pd.DataFrame:
    """One row per confirmed swing, in confirmation order."""

    rows = [swing.record() | {"pivot_index": swing.pivot_index, "confirm_index": swing.confirm_index} for swing in swings]
    frame = pd.DataFrame(rows, columns=list(SWING_COLUMNS))
    for name in ("pivot_time_ms", "confirmed_at_ms", "duration_ms", "pivot_index", "confirm_index"):
        if not frame.empty:
            frame[name] = frame[name].astype("int64")
    return frame


def visible_swings(swings: tuple[Swing, ...] | list[Swing], as_of_ms: int) -> tuple[Swing, ...]:
    """Swings whose confirmation time is at or before ``as_of_ms``.

    The pivot may have printed earlier. It stays hidden until confirmation.
    """

    if isinstance(as_of_ms, bool) or not isinstance(as_of_ms, (int, np.integer)):
        raise StructureError("as_of_ms must be an integer timestamp")
    instant = int(as_of_ms)
    return tuple(swing for swing in swings if swing.confirmed_at_ms <= instant)
