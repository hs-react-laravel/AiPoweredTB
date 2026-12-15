"""Next three confirmed swings, one row per closed candle.

The target at bar ``t`` is the swing whose confirmation is strictly after
``t``, then the swing after that, then the third. Confirmation order is
the event order. A pivot that has already printed is not a swing until the
bar that proves the reversal, so an unconfirmed extreme is the next event
only for bars that close before that proof. ``next_pivot_unconfirmed`` marks
the case where the extreme is already on the chart and the confirmation is
not. An extreme that never confirms is not in the swing list and cannot
become a target.

Three missing swings is a no-swing row. One or two missing swings is a
censored row: the observed swings stay, and the missing ranks stay empty.
A censored window runs through the last candle, because that is the bar
that establishes the absence. A complete window ends on the third
confirmation. Those windows overlap from one decision bar to the next.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from labels.errors import LabelError
from structure.classifier import swing_relation
from structure.structure_state import read_structure
from structure.swing_geometry import Swing

RANKS = ("next", "second", "third")
REQUIRED_COLUMNS = ("open_time_ms", "available_at_ms", "high", "low", "close")
SWING_LABEL_COLUMNS = (
    "next_swing_type",
    "next_swing_direction",
    "next_swing_price",
    "second_swing_type",
    "third_swing_type",
    "swings_ahead",
    "censored",
    "next_pivot_unconfirmed",
    "no_swing",
    "label_end",
    "horizon",
)


@dataclass(frozen=True)
class ForwardWindow:
    """Future swings visible to one decision bar, in confirmation order."""

    index: int
    swing_indexes: tuple[int, ...]
    label_end: int
    excursion_end: int | None
    censored: bool
    pending_pivot: bool

    @property
    def swings_ahead(self) -> int:
        return len(self.swing_indexes)

    @property
    def no_swing(self) -> bool:
        return not self.swing_indexes


@dataclass(frozen=True)
class Prepared:
    """Candles, ATR, and the forward window of every bar."""

    frame: pd.DataFrame
    atr: np.ndarray
    ordered: tuple[Swing, ...]
    windows: tuple[ForwardWindow, ...]


def prepare(candles: pd.DataFrame, swings: tuple[Swing, ...] | list[Swing], atr: np.ndarray | None = None) -> Prepared:
    """Validate the series and align one forward window with each candle."""

    frame = _frame(candles)
    ranges = _atr_array(atr, len(frame))
    read_structure(frame, swings)
    ordered = tuple(sorted(swings, key=lambda swing: (swing.confirm_index, swing.pivot_index, swing.direction)))
    for earlier, later in zip(ordered, ordered[1:]):
        if later.pivot_index < earlier.pivot_index:
            raise LabelError("pivot indexes must move forward")
    count = len(frame)
    confirms = [swing.confirm_index for swing in ordered]
    windows: list[ForwardWindow] = []
    for index in range(count):
        start = int(np.searchsorted(confirms, index, side="right"))
        chosen = tuple(range(start, min(start + 3, len(ordered))))
        censored = len(chosen) < 3
        if censored:
            label_end = count - 1 if count else 0
            excursion_end = ordered[chosen[-1]].confirm_index if chosen else None
        else:
            label_end = ordered[chosen[-1]].confirm_index
            excursion_end = label_end
        pending = bool(chosen) and ordered[chosen[0]].pivot_index <= index
        windows.append(
            ForwardWindow(
                index=index,
                swing_indexes=chosen,
                label_end=label_end,
                excursion_end=excursion_end,
                censored=censored,
                pending_pivot=pending,
            )
        )
    return Prepared(frame, ranges, ordered, tuple(windows))


def relation_at(ordered: tuple[Swing, ...], index: int) -> str:
    """HH, HL, LH, LL, EH, or EL against the previous same-side pivot."""

    swing = ordered[index]
    previous: float | None = None
    for earlier in ordered[:index]:
        if earlier.direction == swing.direction:
            previous = earlier.pivot_price
    return swing_relation(swing.direction, swing.pivot_price, previous)


def leg_span(ordered: tuple[Swing, ...], index: int) -> tuple[float, int] | None:
    """Signed price change and candle count from the previous pivot.

    The anchor swing has no earlier pivot, so the leg is undefined.
    """

    if index == 0:
        return None
    previous = ordered[index - 1]
    swing = ordered[index]
    return swing.pivot_price - previous.pivot_price, swing.pivot_index - previous.pivot_index


def swing_label_frame(prepared: Prepared) -> pd.DataFrame:
    """Type, direction, price, and the censorship flags for each bar."""

    types = {rank: [] for rank in RANKS}
    directions: list[str] = []
    prices: list[float] = []
    ahead: list[int] = []
    censored: list[bool] = []
    pending: list[bool] = []
    no_swing: list[bool] = []
    label_end: list[int] = []
    horizon: list[int] = []
    for window in prepared.windows:
        relations = [relation_at(prepared.ordered, index) for index in window.swing_indexes]
        for rank, column in enumerate(RANKS):
            types[column].append(relations[rank] if rank < len(relations) else "")
        if window.swing_indexes:
            directions.append(prepared.ordered[window.swing_indexes[0]].direction)
            prices.append(prepared.ordered[window.swing_indexes[0]].pivot_price)
        else:
            directions.append("")
            prices.append(np.nan)
        ahead.append(window.swings_ahead)
        censored.append(window.censored)
        pending.append(window.pending_pivot)
        no_swing.append(window.no_swing)
        label_end.append(window.label_end)
        horizon.append(window.label_end - window.index)
    return pd.DataFrame(
        {
            "next_swing_type": np.array(types["next"], dtype=object),
            "next_swing_direction": np.array(directions, dtype=object),
            "next_swing_price": np.array(prices, dtype=np.float64),
            "second_swing_type": np.array(types["second"], dtype=object),
            "third_swing_type": np.array(types["third"], dtype=object),
            "swings_ahead": np.array(ahead, dtype=np.int64),
            "censored": np.array(censored, dtype=bool),
            "next_pivot_unconfirmed": np.array(pending, dtype=bool),
            "no_swing": np.array(no_swing, dtype=bool),
            "label_end": np.array(label_end, dtype=np.int64),
            "horizon": np.array(horizon, dtype=np.int64),
        }
    )


def swing_labels(candles: pd.DataFrame, swings: tuple[Swing, ...] | list[Swing]) -> pd.DataFrame:
    """Swing identity labels for each closed candle."""

    return swing_label_frame(prepare(candles, swings))


def _frame(candles: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(candles, pd.DataFrame):
        raise LabelError("candles must be a dataframe")
    missing = [name for name in REQUIRED_COLUMNS if name not in candles.columns]
    if missing:
        raise LabelError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(REQUIRED_COLUMNS)].copy()
    opens = _int_column(frame["open_time_ms"], "open_time_ms")
    available = _int_column(frame["available_at_ms"], "available_at_ms")
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)
    for name, values in (("high", high), ("low", low), ("close", close)):
        if values.size and not np.isfinite(values).all():
            raise LabelError(f"{name} must be finite")
    if np.any(high < low):
        raise LabelError("high must be at least the low")
    if np.any(close > high) or np.any(close < low):
        raise LabelError("close must sit inside the high and the low")
    if opens.size and (np.any(np.diff(opens) <= 0) or np.any(np.diff(available) <= 0)):
        raise LabelError("candle times must be strictly increasing")
    if np.any(available <= opens):
        raise LabelError("available_at_ms must be later than open_time_ms")
    frame["open_time_ms"] = opens
    frame["available_at_ms"] = available
    frame["high"] = high
    frame["low"] = low
    frame["close"] = close
    return frame.reset_index(drop=True)


def _atr_array(atr: np.ndarray | None, count: int) -> np.ndarray:
    if atr is None:
        return np.full(count, np.nan, dtype=np.float64)
    values = np.asarray(atr)
    if values.dtype == np.bool_ or values.ndim != 1 or values.size != count:
        raise LabelError("atr must be one value per candle")
    try:
        return np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise LabelError("atr must be one value per candle") from exc


def _int_column(values: pd.Series, name: str) -> np.ndarray:
    array = values.to_numpy()
    if array.dtype == np.bool_:
        raise LabelError(f"{name} must be integer milliseconds")
    if np.issubdtype(array.dtype, np.floating):
        if array.size and (not np.isfinite(array).all() or np.any(array != np.floor(array))):
            raise LabelError(f"{name} must be integer milliseconds")
    try:
        cast = np.array(array, dtype=np.int64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise LabelError(f"{name} must be integer milliseconds") from exc
    return cast
