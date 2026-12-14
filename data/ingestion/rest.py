"""Incremental (and historical) candles from the Binance REST kline API.

Pages stop at the last fully closed candle. The forming candle is omitted
so a catch-up cannot store a bar whose close is still unknown.

``getter`` replaces HTTP in tests. It receives ``(path, params)`` and returns
the decoded JSON body.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pandas as pd

from data.availability import interval_ms, to_epoch_ms
from data.errors import DataError
from data.ingestion.base import FetchMeta
from data.ingestion.http import get_json
from data.schema import REST_SOURCE, empty_candles, require_market, require_symbol, require_timeframe

_HOST = {
    "usdm": "https://fapi.binance.com",
    "spot": "https://api.binance.com",
}
_KLINES = {
    "usdm": "/fapi/v1/klines",
    "spot": "/api/v3/klines",
}
_TIME = {
    "usdm": "/fapi/v1/time",
    "spot": "/api/v3/time",
}
_LIMIT = {
    "usdm": 1500,
    "spot": 1000,
}

JsonGetter = Callable[[str, dict[str, object]], object]


class BinanceRestAdapter:
    """Closed klines from Binance spot or USD-M futures."""

    exchange = "binance"

    def __init__(
        self,
        market: str = "usdm",
        *,
        getter: JsonGetter | None = None,
        pause_s: float = 0.05,
        page_limit: int | None = None,
    ) -> None:
        self.market = require_market(market)
        self.pause_s = pause_s
        self.page_limit = page_limit or _LIMIT[self.market]
        self._getter = getter

    def server_time_ms(self) -> int:
        payload = self._get(_TIME[self.market], {})
        if not isinstance(payload, dict) or "serverTime" not in payload:
            raise DataError(f"binance time response was not understood: {payload!r}")
        return int(payload["serverTime"])

    def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> tuple[pd.DataFrame, FetchMeta]:
        return self._paginate(symbol, timeframe, start_ms=start_ms, end_ms=end_ms, since_open_ms=None)

    def fetch_incremental(
        self,
        symbol: str,
        timeframe: str,
        since_open_ms: int,
        end_ms: int | None = None,
    ) -> tuple[pd.DataFrame, FetchMeta]:
        return self._paginate(
            symbol,
            timeframe,
            start_ms=None,
            end_ms=end_ms,
            since_open_ms=int(since_open_ms),
        )

    def _paginate(
        self,
        symbol: str,
        timeframe: str,
        *,
        start_ms: int | None,
        end_ms: int | None,
        since_open_ms: int | None,
    ) -> tuple[pd.DataFrame, FetchMeta]:
        symbol = require_symbol(symbol)
        timeframe = require_timeframe(timeframe)
        step = interval_ms(timeframe)
        cursor = 0 if start_ms is None else int(start_ms)
        if since_open_ms is not None:
            cursor = max(cursor, int(since_open_ms) + step)
        raw_rows: list[list[object]] = []
        pages = 0
        while pages < 10000:
            params: dict[str, object] = {
                "symbol": symbol,
                "interval": timeframe,
                "startTime": cursor,
                "limit": self.page_limit,
            }
            if end_ms is not None:
                params["endTime"] = int(end_ms)
            payload = self._get(_KLINES[self.market], params)
            pages += 1
            if isinstance(payload, dict):
                raise DataError(f"binance kline error: {payload}")
            if not isinstance(payload, list) or not payload:
                break
            raw_rows.extend(payload)
            last_open = to_epoch_ms(int(payload[-1][0]))
            next_cursor = last_open + step
            if next_cursor <= cursor or len(payload) < self.page_limit:
                break
            cursor = next_cursor
            if self.pause_s:
                time.sleep(self.pause_s)
        frame = klines_to_frame(
            raw_rows,
            timeframe=timeframe,
            exchange=self.exchange,
            market=self.market,
            symbol=symbol,
        )
        frame = _closed_window(frame, start_ms=start_ms, end_ms=end_ms, since_open_ms=since_open_ms)
        return frame, FetchMeta(source=REST_SOURCE, rows=int(len(frame)), pages=pages)

    def _get(self, path: str, params: dict[str, object]) -> object:
        if self._getter is not None:
            return self._getter(path, params)
        return get_json(_HOST[self.market] + path, params, timeout=20)


def klines_to_frame(
    rows: list[list[object]],
    *,
    timeframe: str,
    exchange: str,
    market: str,
    symbol: str,
) -> pd.DataFrame:
    step = interval_ms(timeframe)
    if not rows:
        return empty_candles()
    records = []
    for row in rows:
        open_ms = to_epoch_ms(int(row[0]))
        records.append(
            {
                "open_time_ms": open_ms,
                "close_time_ms": to_epoch_ms(int(row[6])),
                "available_at_ms": open_ms + step,
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5]),
                "quote_volume": float(row[7]),
                "trade_count": int(row[8]),
                "taker_buy_base_volume": float(row[9]),
                "taker_buy_quote_volume": float(row[10]),
                "is_synthetic": False,
                "exchange": exchange,
                "market": market,
                "symbol": symbol,
                "timeframe": timeframe,
            }
        )
    return pd.DataFrame.from_records(records)


def _closed_window(
    frame: pd.DataFrame,
    *,
    start_ms: int | None,
    end_ms: int | None,
    since_open_ms: int | None,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    mask = pd.Series(True, index=frame.index)
    if start_ms is not None:
        mask &= frame["open_time_ms"] >= int(start_ms)
    if since_open_ms is not None:
        mask &= frame["open_time_ms"] > int(since_open_ms)
    if end_ms is not None:
        mask &= frame["available_at_ms"] <= int(end_ms)
    else:
        mask &= frame["available_at_ms"] <= int(time.time() * 1000)
    return frame.loc[mask].reset_index(drop=True)
