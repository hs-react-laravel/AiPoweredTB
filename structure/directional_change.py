"""ATR directional change.

A directional-change event is a reversal of ``atr_multiple`` times the ATR
printed on the extreme bar. While price is rising, the extreme is the
highest high. A downturn is confirmed when the close falls at least that
many ATRs from the high. While price is falling, the extreme is the lowest
low, and an upturn is confirmed when the close rises by the same distance.

The reversal distance uses the ATR on the extreme's own candle. When that
candle is still inside the ATR warmup, the distance uses the ATR known on
the confirmation candle instead. Later candles do not rewrite a pivot after
its confirmation close.

The initial thresholds are 1 ATR (micro), 2.5 ATR (intermediate), and
5 ATR (major). ``multi_scale`` runs those three.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from structure.errors import require_label, require_positive
from structure.progress import BarProgress
from structure.swing_detector import reversal_swings
from structure.swing_geometry import Swing


class DirectionalChange:
    """One ATR reversal scale."""

    name = "directional_change"

    def __init__(self, atr_multiple: float = 1.0, scale: str = "micro") -> None:
        self.atr_multiple = require_positive("atr_multiple", atr_multiple)
        self.scale = require_label(scale, "scale")

    def detect(
        self,
        candles: pd.DataFrame,
        atr: np.ndarray,
        *,
        on_progress: BarProgress | None = None,
    ) -> tuple[Swing, ...]:
        multiple = self.atr_multiple

        def width(price: float, atr_value: float) -> float:
            del price
            if not np.isfinite(atr_value) or atr_value <= 0:
                return float("nan")
            return multiple * float(atr_value)

        return reversal_swings(candles, atr, scale=self.scale, width=width, on_progress=on_progress)


def directional_change(
    candles: pd.DataFrame,
    atr: np.ndarray,
    atr_multiple: float = 1.0,
    *,
    scale: str = "micro",
) -> tuple[Swing, ...]:
    """Confirm ATR reversals on ``candles``."""

    return DirectionalChange(atr_multiple, scale).detect(candles, atr)
