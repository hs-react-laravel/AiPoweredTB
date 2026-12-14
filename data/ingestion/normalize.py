"""Turn raw exchange candles into one aligned series.

Duplicates collapse to the latest real row. Open times that are off the
timeframe grid are dropped. The forming candle is dropped when ``now_ms``
is set. Gaps of at most four hours are filled with a flat candle whose
``is_synthetic`` flag is true; longer holes are left empty and reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from data.availability import exchange_close_time_ms, format_utc, interval_ms, to_epoch_ms
from data.errors import DataError
from data.schema import CANDLE_COLUMNS, CANDLE_DTYPES, MAX_GAP_FILL_MS, empty_candles, require_timeframe

_PRICE_COLUMNS = ("open", "high", "low", "close")
_VOLUME_COLUMNS = ("volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume")


@dataclass
class NormalizeResult:
    rows_in: int = 0
    invalid_rows_dropped: int = 0
    unaligned_rows_dropped: int = 0
    duplicate_rows_removed: int = 0
    forming_rows_dropped: int = 0
    missing_candles_filled: int = 0
    unfilled_gap_bars: int = 0
    unfilled_gaps: list[dict[str, int | str]] = field(default_factory=list)
    rows_out: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "rows_in": self.rows_in,
            "invalid_rows_dropped": self.invalid_rows_dropped,
            "unaligned_rows_dropped": self.unaligned_rows_dropped,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "forming_rows_dropped": self.forming_rows_dropped,
            "missing_candles_filled": self.missing_candles_filled,
            "unfilled_gap_bars": self.unfilled_gap_bars,
            "unfilled_gaps": self.unfilled_gaps[:50],
            "unfilled_gap_ranges": len(self.unfilled_gaps),
            "rows_out": self.rows_out,
        }


def normalize_ohlcv(
    incoming: pd.DataFrame,
    *,
    timeframe: str,
    symbol: str,
    exchange: str,
    market: str,
    now_ms: int | None = None,
) -> tuple[pd.DataFrame, NormalizeResult]:
    """Return a grid-aligned frame and the counts of what was repaired."""

    timeframe = require_timeframe(timeframe)
    step = interval_ms(timeframe)
    stats = NormalizeResult(rows_in=int(len(incoming)))
    if incoming.empty:
        return empty_candles(), stats

    required = (
        "open_time_ms",
        "close_time_ms",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trade_count",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
    )
    missing = [column for column in required if column not in incoming.columns]
    if missing:
        raise DataError(f"candles are missing columns: {', '.join(missing)}")

    frame = incoming.copy()
    frame = _coerce(frame)
    frame, dropped = _drop_invalid(frame)
    stats.invalid_rows_dropped = dropped
    if frame.empty:
        return empty_candles(), stats

    opens = np.array([to_epoch_ms(value) for value in frame["open_time_ms"].tolist()], dtype=np.int64)
    closes = np.array([to_epoch_ms(value) for value in frame["close_time_ms"].tolist()], dtype=np.int64)
    frame["open_time_ms"] = opens
    frame["close_time_ms"] = closes
    frame["available_at_ms"] = opens + step

    aligned = frame["open_time_ms"] % step == 0
    stats.unaligned_rows_dropped = int((~aligned).sum())
    frame = frame.loc[aligned]
    if frame.empty:
        return empty_candles(), stats

    before = len(frame)
    frame = _collapse_duplicates(frame)
    stats.duplicate_rows_removed = before - len(frame)

    if now_ms is not None:
        closed = frame["available_at_ms"] <= int(now_ms)
        stats.forming_rows_dropped = int((~closed).sum())
        frame = frame.loc[closed]

    frame = _stamp_identity(frame, exchange=exchange, market=market, symbol=symbol, timeframe=timeframe)
    frame, filled, unfilled_bars, unfilled = _fill_short_gaps(frame, timeframe)
    stats.missing_candles_filled = filled
    stats.unfilled_gap_bars = unfilled_bars
    stats.unfilled_gaps = unfilled
    stats.rows_out = int(len(frame))
    if frame.empty:
        return empty_candles(), stats
    frame = frame.loc[:, list(CANDLE_COLUMNS)].reset_index(drop=True)
    frame["trade_count"] = frame["trade_count"].fillna(-1)
    return frame.astype(CANDLE_DTYPES), stats


def _coerce(frame: pd.DataFrame) -> pd.DataFrame:
    for column in ("open_time_ms", "close_time_ms", "trade_count"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in _PRICE_COLUMNS + _VOLUME_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "is_synthetic" not in frame.columns:
        frame["is_synthetic"] = False
    frame["is_synthetic"] = frame["is_synthetic"].fillna(False).astype(bool)
    return frame


def _drop_invalid(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    required = ("open_time_ms", "close_time_ms", *_PRICE_COLUMNS)
    valid = np.ones(len(frame), dtype=bool)
    for column in required:
        values = frame[column].to_numpy(dtype=float)
        valid &= np.isfinite(values)
    dropped = int((~valid).sum())
    return frame.loc[valid].copy(), dropped


def _collapse_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the newest real bar when the same open time appears twice.

    A later incremental row replaces an earlier one. A real row replaces a
    synthetic row at the same open even if the synthetic row was appended later.
    """

    ranked = frame.copy()
    ranked["_seq"] = np.arange(len(ranked))
    ranked = ranked.sort_values(
        ["open_time_ms", "is_synthetic", "_seq"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    ranked = ranked.drop_duplicates("open_time_ms", keep="last")
    return ranked.drop(columns="_seq")


def _stamp_identity(
    frame: pd.DataFrame,
    *,
    exchange: str,
    market: str,
    symbol: str,
    timeframe: str,
) -> pd.DataFrame:
    frame = frame.copy()
    frame["exchange"] = exchange
    frame["market"] = market
    frame["symbol"] = symbol
    frame["timeframe"] = timeframe
    return frame


def _fill_short_gaps(
    frame: pd.DataFrame,
    timeframe: str,
) -> tuple[pd.DataFrame, int, int, list[dict[str, int | str]]]:
    frame = frame.sort_values("open_time_ms", kind="mergesort")
    if len(frame) < 2:
        return frame, 0, 0, []

    step = interval_ms(timeframe)
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    deltas = np.diff(opens)
    gap_at = np.flatnonzero(deltas != step)
    if len(gap_at) == 0:
        return frame, 0, 0, []

    parts: list[pd.DataFrame] = []
    cursor = 0
    filled = 0
    unfilled_bars = 0
    unfilled: list[dict[str, int | str]] = []
    for index in gap_at.tolist():
        parts.append(frame.iloc[cursor : index + 1])
        delta = int(deltas[index])
        if delta <= 0 or delta % step != 0:
            raise ValueError(
                f"open times on {timeframe} are not a positive multiple of {step} ms "
                f"({int(opens[index])} -> {int(opens[index + 1])})"
            )
        missing = delta // step - 1
        start_open = int(opens[index]) + step
        if missing * step <= MAX_GAP_FILL_MS:
            parts.append(_synthetic_block(frame.iloc[index], start_open, missing, timeframe))
            filled += missing
        else:
            unfilled_bars += missing
            end_open = int(opens[index + 1]) - step
            unfilled.append(
                {
                    "start_open_time_ms": start_open,
                    "end_open_time_ms": end_open,
                    "bars": missing,
                    "start_open_time_utc": format_utc(start_open),
                    "end_open_time_utc": format_utc(end_open),
                }
            )
        cursor = index + 1
    parts.append(frame.iloc[cursor:])
    return pd.concat(parts, ignore_index=True), filled, unfilled_bars, unfilled


def _synthetic_block(previous: pd.Series, start_open: int, count: int, timeframe: str) -> pd.DataFrame:
    step = interval_ms(timeframe)
    price = float(previous["close"])
    opens = start_open + np.arange(count, dtype=np.int64) * step
    return pd.DataFrame(
        {
            "open_time_ms": opens,
            "close_time_ms": [exchange_close_time_ms(int(open_time), timeframe) for open_time in opens],
            "available_at_ms": opens + step,
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 0.0,
            "quote_volume": 0.0,
            "trade_count": 0,
            "taker_buy_base_volume": 0.0,
            "taker_buy_quote_volume": 0.0,
            "is_synthetic": True,
            "exchange": previous["exchange"],
            "market": previous["market"],
            "symbol": previous["symbol"],
            "timeframe": previous["timeframe"],
        }
    )
