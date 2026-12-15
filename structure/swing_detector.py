"""Shared reversal engine for directional change and zigzag.

Both analyzers walk closed candles once. The extreme is updated with the
bar's high or low, which are known at the close. The reversal is tested on
the close against that extreme. A pivot is emitted only on the bar that
clears the threshold, and that record is never revised.

The close is the last price of the candle. In an established trend the
same-bar high or low can be the pivot, because it printed before the close.
The opposite wick on that confirmation bar is not used as the next extreme:
a single candle does not order its high against its low. The next extreme
then starts at the close.

RollE remains the strategy baseline in ``backtest.strategies``. It is not a
pivot list. Fractal swings remain in ``features.structure``.
"""

from __future__ import annotations

from collections.abc import Callable

from structure.progress import BarProgress

import numpy as np
import pandas as pd

from structure.errors import StructureError, require_label
from structure.swing_geometry import Swing, assemble_swings

REQUIRED_COLUMNS = ("open_time_ms", "available_at_ms", "high", "low", "close")
Width = Callable[[float, float], float]


def reversal_swings(
    candles: pd.DataFrame,
    atr: np.ndarray,
    *,
    scale: str,
    width: Width,
    on_progress: BarProgress | None = None,
) -> tuple[Swing, ...]:
    """Confirmed swings for one reversal width.

    ``width(extreme_price, atr_at_extreme)`` returns the reversal distance.
    A non-finite or non-positive width does not confirm.
    """

    scale = require_label(scale, "scale")
    frame = _candles(candles)
    ranges = _atr(atr, len(frame))
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)
    pivots = _pivots(high, low, close, ranges, width, on_progress=on_progress)
    return assemble_swings(
        pivots,
        frame["open_time_ms"].to_numpy(dtype=np.int64),
        frame["available_at_ms"].to_numpy(dtype=np.int64),
        scale=scale,
    )


def prefix_until(candles: pd.DataFrame, as_of_ms: int) -> pd.DataFrame:
    """Closed candles whose ``available_at_ms`` is at or before ``as_of_ms``."""

    frame = _candles(candles)
    if isinstance(as_of_ms, bool) or not isinstance(as_of_ms, (int, np.integer)):
        raise StructureError("as_of_ms must be an integer timestamp")
    times = frame["available_at_ms"].to_numpy(dtype=np.int64)
    count = int(np.searchsorted(times, int(as_of_ms), side="right"))
    return frame.iloc[:count]


def _pivots(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    width: Width,
    *,
    on_progress: BarProgress | None = None,
) -> list[tuple[str, float, int, int]]:
    pivots: list[tuple[str, float, int, int]] = []
    mode = "seek"
    high_price: float | None = None
    low_price: float | None = None
    high_index = 0
    low_index = 0
    high_atr = float("nan")
    low_atr = float("nan")

    def remember_high(index: int, price: float | None = None) -> None:
        nonlocal high_price, high_index, high_atr
        high_price = float(high[index] if price is None else price)
        high_index = index
        high_atr = float(atr[index])

    def remember_low(index: int, price: float | None = None) -> None:
        nonlocal low_price, low_index, low_atr
        low_price = float(low[index] if price is None else price)
        low_index = index
        low_atr = float(atr[index])

    total = close.size
    for index in range(total):
        if on_progress is not None:
            on_progress(index, total)
        if high_price is None or low_price is None:
            remember_high(index)
            remember_low(index)
            continue
        if mode == "seek":
            if high[index] > high_price:
                remember_high(index)
            if low[index] < low_price:
                remember_low(index)
            up, down = _seek_sides(
                close[index],
                high_price,
                _known_atr(high_atr, atr[index]),
                low_price,
                _known_atr(low_atr, atr[index]),
                width,
            )
            if up:
                pivots.append(("low", low_price, low_index, index))
                mode = "up"
                _seed_high(index, low_index, high, close, atr, remember_high)
            elif down:
                pivots.append(("high", high_price, high_index, index))
                mode = "down"
                _seed_low(index, high_index, low, close, atr, remember_low)
            continue
        if mode == "up":
            if high[index] > high_price:
                remember_high(index)
            if _cleared(high_price - close[index], width(high_price, _known_atr(high_atr, atr[index]))):
                pivots.append(("high", high_price, high_index, index))
                mode = "down"
                _seed_low(index, high_index, low, close, atr, remember_low)
            continue
        if low[index] < low_price:
            remember_low(index)
        if _cleared(close[index] - low_price, width(low_price, _known_atr(low_atr, atr[index]))):
            pivots.append(("low", low_price, low_index, index))
            mode = "up"
            _seed_high(index, low_index, high, close, atr, remember_high)
    return pivots


def _seek_sides(
    close: float,
    high_price: float,
    high_atr: float,
    low_price: float,
    low_atr: float,
    width: Width,
) -> tuple[bool, bool]:
    up_width = width(low_price, low_atr)
    down_width = width(high_price, high_atr)
    up = _cleared(close - low_price, up_width)
    down = _cleared(high_price - close, down_width)
    if not (up and down):
        return up, down
    up_ratio = (close - low_price) / up_width
    down_ratio = (high_price - close) / down_width
    if up_ratio > down_ratio:
        return True, False
    if down_ratio > up_ratio:
        return False, True
    return False, False


def _seed_high(confirm: int, pivot: int, high: np.ndarray, close: np.ndarray, atr: np.ndarray, remember) -> None:
    """Next up extreme after a confirmed low.

    A later candle can contribute its high. The confirmation candle contributes
    its close when the low is on that same candle, because the high and the low
    of one candle have no known order.
    """

    del atr
    if confirm == pivot:
        remember(confirm, float(close[confirm]))
        return
    segment = high[pivot + 1 : confirm + 1]
    offset = int(np.argmax(segment))
    remember(pivot + 1 + offset)


def _seed_low(confirm: int, pivot: int, low: np.ndarray, close: np.ndarray, atr: np.ndarray, remember) -> None:
    """Next down extreme after a confirmed high."""

    del atr
    if confirm == pivot:
        remember(confirm, float(close[confirm]))
        return
    segment = low[pivot + 1 : confirm + 1]
    offset = int(np.argmin(segment))
    remember(pivot + 1 + offset)


def _known_atr(stored: float, current: float) -> float:
    """ATR on the extreme candle, or the ATR known now when that candle has none."""

    if np.isfinite(stored) and stored > 0:
        return float(stored)
    return float(current)


def _cleared(distance: float, width: float) -> bool:
    return bool(np.isfinite(width) and width > 0 and distance >= width)


def _candles(candles: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(candles, pd.DataFrame):
        raise StructureError("candles must be a dataframe")
    missing = [name for name in REQUIRED_COLUMNS if name not in candles.columns]
    if missing:
        raise StructureError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(REQUIRED_COLUMNS)].copy()
    opens = _int_column(frame["open_time_ms"], "open_time_ms")
    available = _int_column(frame["available_at_ms"], "available_at_ms")
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)
    for name, values in (("high", high), ("low", low), ("close", close)):
        if values.size and not np.isfinite(values).all():
            raise StructureError(f"{name} must be finite")
    if np.any(high < low):
        raise StructureError("high must be at least the low")
    if np.any(close > high) or np.any(close < low):
        raise StructureError("close must sit inside the high and the low")
    if opens.size and (np.any(np.diff(opens) <= 0) or np.any(np.diff(available) <= 0)):
        raise StructureError("candle times must be strictly increasing")
    if np.any(available <= opens):
        raise StructureError("available_at_ms must be later than open_time_ms")
    frame["open_time_ms"] = opens
    frame["available_at_ms"] = available
    return frame.reset_index(drop=True)


def _atr(atr: np.ndarray, count: int) -> np.ndarray:
    values = np.asarray(atr, dtype=np.float64)
    if values.ndim != 1 or values.size != count:
        raise StructureError("atr must be one value per candle")
    return values


def _int_column(values: pd.Series, name: str) -> np.ndarray:
    array = values.to_numpy()
    if array.dtype == np.bool_:
        raise StructureError(f"{name} must be integer milliseconds")
    if np.issubdtype(array.dtype, np.floating):
        if array.size and (not np.isfinite(array).all() or np.any(array != np.floor(array))):
            raise StructureError(f"{name} must be integer milliseconds")
    try:
        cast = np.array(array, dtype=np.int64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StructureError(f"{name} must be integer milliseconds") from exc
    return cast
