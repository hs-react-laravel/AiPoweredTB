"""Candle schema shared by the loader, validator, and feature store.

Times are Unix epoch milliseconds. ``open_time_ms`` is the exchange open.
``available_at_ms`` is the first instant a closed candle may be used.
"""

from __future__ import annotations

import pandas as pd

EXCHANGE = "binance"
MARKET_USDM = "usdm"
MARKET_SPOT = "spot"
MARKETS = frozenset({MARKET_USDM, MARKET_SPOT})

SUPPORTED_SYMBOLS = frozenset({"BTCUSDT"})
SUPPORTED_TIMEFRAMES = ("15m", "1h", "4h")

INTERVAL_MS: dict[str, int] = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}

# Gaps no longer than this are filled with a flat synthetic candle flagged
# ``is_synthetic``. Longer holes stay empty so a missing archive day is not
# turned into a fake price path.
MAX_GAP_FILL_MS = 4 * 60 * 60 * 1000

AVAILABILITY_RULE = (
    "A candle may be used only at or after open_time_ms + interval_ms, "
    "the moment it closes. Higher-timeframe columns are joined backward "
    "on that instant, so a base bar never observes a higher-timeframe "
    "candle that is still open."
)

VISION_SOURCE = "data.binance.vision"
REST_SOURCE = "binance-rest"

CANDLE_COLUMNS = (
    "open_time_ms",
    "close_time_ms",
    "available_at_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "is_synthetic",
    "exchange",
    "market",
    "symbol",
    "timeframe",
)

CANDLE_DTYPES = {
    "open_time_ms": "int64",
    "close_time_ms": "int64",
    "available_at_ms": "int64",
    "open": "float64",
    "high": "float64",
    "low": "float64",
    "close": "float64",
    "volume": "float64",
    "quote_volume": "float64",
    "trade_count": "int64",
    "taker_buy_base_volume": "float64",
    "taker_buy_quote_volume": "float64",
    "is_synthetic": "bool",
    "exchange": "string",
    "market": "string",
    "symbol": "string",
    "timeframe": "string",
}


def empty_candles() -> pd.DataFrame:
    """Empty frame with the canonical column order and dtypes."""

    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in CANDLE_DTYPES.items()})


def require_symbol(symbol: str) -> str:
    normalized = symbol.upper()
    if normalized not in SUPPORTED_SYMBOLS:
        enabled = ", ".join(sorted(SUPPORTED_SYMBOLS))
        raise UnsupportedSeries(f"symbol {symbol} is not enabled; week 1 supports {enabled}")
    return normalized


def require_timeframe(timeframe: str) -> str:
    if timeframe not in INTERVAL_MS:
        enabled = ", ".join(SUPPORTED_TIMEFRAMES)
        raise UnsupportedSeries(f"timeframe {timeframe} is not enabled; use {enabled}")
    return timeframe


def require_market(market: str) -> str:
    if market not in MARKETS:
        enabled = ", ".join(sorted(MARKETS))
        raise UnsupportedSeries(f"market {market} is not enabled; use {enabled}")
    return market
