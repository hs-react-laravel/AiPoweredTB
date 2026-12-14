"""Small candle frames for unit tests."""

from __future__ import annotations

import pandas as pd

from data.availability import available_at_ms, exchange_close_time_ms
from data.ingestion.normalize import NormalizeResult, normalize_ohlcv


def raw_candle(open_ms: int, timeframe: str, close: float, *, high: float | None = None, low: float | None = None) -> dict:
    price_high = close + 1 if high is None else high
    price_low = close - 1 if low is None else low
    return {
        "open_time_ms": open_ms,
        "close_time_ms": exchange_close_time_ms(open_ms, timeframe),
        "available_at_ms": available_at_ms(open_ms, timeframe),
        "open": close,
        "high": price_high,
        "low": price_low,
        "close": close,
        "volume": 1.0,
        "quote_volume": 2.0,
        "trade_count": 3,
        "taker_buy_base_volume": 0.4,
        "taker_buy_quote_volume": 0.5,
        "is_synthetic": False,
    }


def normalize_rows(
    rows: list[dict],
    timeframe: str,
    *,
    now_ms: int | None = None,
) -> tuple[pd.DataFrame, NormalizeResult]:
    return normalize_ohlcv(
        pd.DataFrame(rows),
        timeframe=timeframe,
        symbol="BTCUSDT",
        exchange="binance",
        market="usdm",
        now_ms=now_ms,
    )
