"""Maximum favorable and adverse excursion of the forward path.

The path starts on the candle after the decision and ends on the
confirmation of the last swing that window actually contains. A censored
tail after that confirmation is not part of the excursion. Favorable and
adverse are measured from the decision close, in the direction of the next
swing, and scaled by the decision ATR. A row with no future swing has no
direction, so both excursions stay missing.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from labels.swing_labels import Prepared, prepare
from structure.swing_geometry import Swing

EXCURSION_COLUMNS = (
    "maximum_favorable_excursion",
    "maximum_adverse_excursion",
)


def excursion_label_frame(prepared: Prepared) -> pd.DataFrame:
    """MFE and MAE, in decision-bar ATR, through the last labeled swing."""

    high = prepared.frame["high"].to_numpy(dtype=np.float64)
    low = prepared.frame["low"].to_numpy(dtype=np.float64)
    close = prepared.frame["close"].to_numpy(dtype=np.float64)
    favorable: list[float] = []
    adverse: list[float] = []
    for window in prepared.windows:
        favorable_move, adverse_move = _excursions(prepared, window, high, low, close)
        favorable.append(favorable_move)
        adverse.append(adverse_move)
    return pd.DataFrame(
        {
            "maximum_favorable_excursion": np.array(favorable, dtype=np.float64),
            "maximum_adverse_excursion": np.array(adverse, dtype=np.float64),
        }
    )


def excursion_labels(
    candles: pd.DataFrame,
    atr: np.ndarray,
    swings: tuple[Swing, ...] | list[Swing],
) -> pd.DataFrame:
    """Excursion labels for each closed candle."""

    return excursion_label_frame(prepare(candles, swings, atr))


def path_excursions(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: float,
    start: int,
    end: int,
    direction: str,
) -> tuple[float, float]:
    """Favorable and adverse ATR moves from ``close[start]`` through ``end``."""

    if direction not in ("up", "down"):
        return math.nan, math.nan
    if not math.isfinite(atr) or atr <= 0 or end <= start:
        return math.nan, math.nan
    peak = float(np.max(high[start + 1 : end + 1]))
    trough = float(np.min(low[start + 1 : end + 1]))
    up_move = (peak - float(close[start])) / atr
    down_move = (float(close[start]) - trough) / atr
    if direction == "up":
        return up_move, down_move
    return down_move, up_move


def _excursions(
    prepared: Prepared,
    window,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
) -> tuple[float, float]:
    if window.excursion_end is None or not window.swing_indexes:
        return math.nan, math.nan
    direction = prepared.ordered[window.swing_indexes[0]].direction
    return path_excursions(
        high,
        low,
        close,
        float(prepared.atr[window.index]),
        window.index,
        int(window.excursion_end),
        direction,
    )
