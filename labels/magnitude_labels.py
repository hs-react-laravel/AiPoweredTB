"""Signed swing size in ATR units of the decision bar.

The numerator is the future pivot minus the previous pivot. An up leg is
positive and a down leg is negative. The denominator is the ATR on the
decision candle, which is known when the row is formed. ATR printed later
does not rescale the target. The anchor leg and a non-positive ATR are
missing targets, not zeros.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from labels.swing_labels import Prepared, leg_span, prepare
from structure.swing_geometry import Swing

MAGNITUDE_COLUMNS = (
    "next_swing_magnitude_atr",
    "second_swing_magnitude_atr",
    "third_swing_magnitude_atr",
)


def magnitude_label_frame(prepared: Prepared) -> pd.DataFrame:
    """One signed ATR magnitude per rank, aligned to ``prepared``."""

    columns = {name: [] for name in MAGNITUDE_COLUMNS}
    for window in prepared.windows:
        scale = float(prepared.atr[window.index])
        usable = math.isfinite(scale) and scale > 0
        for rank, name in enumerate(MAGNITUDE_COLUMNS):
            if rank >= window.swings_ahead or not usable:
                columns[name].append(np.nan)
                continue
            span = leg_span(prepared.ordered, window.swing_indexes[rank])
            columns[name].append(np.nan if span is None else span[0] / scale)
    return pd.DataFrame({name: np.array(values, dtype=np.float64) for name, values in columns.items()})


def magnitude_labels(
    candles: pd.DataFrame,
    atr: np.ndarray,
    swings: tuple[Swing, ...] | list[Swing],
) -> pd.DataFrame:
    """Signed ATR magnitudes for the next three swings."""

    return magnitude_label_frame(prepare(candles, swings, atr))
