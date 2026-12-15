"""Percentage zigzag.

A classical zigzag connects alternating extremes that reverse by
``deviation`` of the extreme price. ``deviation`` 0.05 is a 5% reversal.
The pivot is withheld until the close has travelled that far, and it is
not revised afterward. That is the same confirmation rule as ATR
directional change, with a price-fraction width instead of an ATR width.

RollE is unchanged. It remains the strategy baseline, not a zigzag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from structure.errors import require_positive
from structure.swing_detector import reversal_swings
from structure.swing_geometry import Swing


class ZigZag:
    """One percentage zigzag."""

    name = "zigzag"

    def __init__(self, deviation: float = 0.05) -> None:
        self.deviation = require_positive("deviation", deviation)

    def detect(self, candles: pd.DataFrame) -> tuple[Swing, ...]:
        deviation = self.deviation
        count = len(candles) if isinstance(candles, pd.DataFrame) else 0
        blank = np.full(count, np.nan, dtype=np.float64)

        def width(price: float, atr_value: float) -> float:
            del atr_value
            if not np.isfinite(price) or price == 0.0:
                return float("nan")
            return abs(float(price)) * deviation

        return reversal_swings(candles, blank, scale="zigzag", width=width)


def zigzag(candles: pd.DataFrame, deviation: float = 0.05) -> tuple[Swing, ...]:
    """Confirm percentage reversals on ``candles``."""

    return ZigZag(deviation).detect(candles)
