"""Swing length in candles, from one pivot to the next.

The count is the distance between pivot indexes, which is the same length
the swing record stores in milliseconds when candles are evenly spaced.
The anchor has no earlier pivot, so its duration is missing rather than a
zero-candle leg.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from labels.swing_labels import Prepared, leg_span, prepare
from structure.swing_geometry import Swing

DURATION_COLUMNS = (
    "next_swing_duration",
    "second_swing_duration",
    "third_swing_duration",
)


def duration_label_frame(prepared: Prepared) -> pd.DataFrame:
    """Candle counts for the swings in each forward window."""

    columns = {name: [] for name in DURATION_COLUMNS}
    for window in prepared.windows:
        for rank, name in enumerate(DURATION_COLUMNS):
            if rank >= window.swings_ahead:
                columns[name].append(np.nan)
                continue
            span = leg_span(prepared.ordered, window.swing_indexes[rank])
            columns[name].append(np.nan if span is None else float(span[1]))
    return pd.DataFrame({name: np.array(values, dtype=np.float64) for name, values in columns.items()})


def duration_labels(candles: pd.DataFrame, swings: tuple[Swing, ...] | list[Swing]) -> pd.DataFrame:
    """Durations, in candles, of the next three swings."""

    return duration_label_frame(prepare(candles, swings))
