"""Clock and price checks shared by the backtester."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.errors import BacktestError
from backtest.events import Bar

_REQUIRED = ("open_time_ms", "available_at_ms", "open", "high", "low", "close")


def prepare_candles(candles: pd.DataFrame) -> list[Bar]:
    missing = [name for name in _REQUIRED if name not in candles.columns]
    if missing:
        raise BacktestError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(_REQUIRED)].copy()
    if frame.empty:
        return []
    opens = _integer_clock(frame["open_time_ms"], "open_time_ms")
    ready = _integer_clock(frame["available_at_ms"], "available_at_ms")
    frame = frame.assign(open_time_ms=opens, available_at_ms=ready)
    frame = frame.sort_values(["open_time_ms", "available_at_ms"], kind="mergesort").reset_index(drop=True)
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    ready = frame["available_at_ms"].to_numpy(dtype=np.int64)
    if opens.size >= 2 and np.any(np.diff(opens) <= 0):
        raise BacktestError("open_time_ms must be strictly increasing")
    if ready.size >= 2 and np.any(np.diff(ready) <= 0):
        raise BacktestError("available_at_ms must increase with open_time_ms")
    if np.any(ready < opens):
        raise BacktestError("available_at_ms cannot precede open_time_ms")
    _require_prices(frame, opens)
    bars: list[Bar] = []
    for row in frame.itertuples(index=False):
        bars.append(
            Bar(
                open_time_ms=int(row.open_time_ms),
                available_at_ms=int(row.available_at_ms),
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
            )
        )
    return bars


def _integer_clock(values: pd.Series, name: str) -> np.ndarray:
    clock = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(clock).all():
        raise BacktestError(f"{name} must be a finite millisecond timestamp")
    rounded = np.rint(clock)
    if np.any(np.abs(clock - rounded) > 1e-6):
        raise BacktestError(f"{name} must be an integer millisecond timestamp")
    return rounded.astype(np.int64)


def _require_prices(frame: pd.DataFrame, opens: np.ndarray) -> None:
    open_ = frame["open"].to_numpy(dtype=np.float64)
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)
    body_high = np.maximum(open_, close)
    body_low = np.minimum(open_, close)
    bad = (
        ~np.isfinite(open_)
        | ~np.isfinite(high)
        | ~np.isfinite(low)
        | ~np.isfinite(close)
        | (close <= 0)
        | (open_ <= 0)
        | (high < low)
        | (high < body_high)
        | (low > body_low)
    )
    if bad.any():
        index = int(np.flatnonzero(bad)[0])
        raise BacktestError(f"candle at open_time_ms {int(opens[index])} is not a valid positive-price bar")
