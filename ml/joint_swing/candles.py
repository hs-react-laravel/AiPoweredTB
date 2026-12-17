"""Recent-candle windowing for joint inference."""

from __future__ import annotations

import pandas as pd

from ml.joint_swing.config import MS_PER_DAY


def filter_recent_candles(candles: pd.DataFrame, days: int) -> pd.DataFrame:
    if days <= 0:
        raise ValueError("--days must be positive")

    frame = candles.sort_values("open_time_ms").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No historical candles")

    latest = int(frame["open_time_ms"].max())
    start_ms = latest - days * MS_PER_DAY

    selected = frame.loc[frame["open_time_ms"] > start_ms].reset_index(
        drop=True
    )
    if selected.empty:
        raise ValueError("No candles in selected time range")

    return selected