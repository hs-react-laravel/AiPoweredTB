"""Build the BTCUSDT candle store from Binance Vision, then validate it.

Historical loads read monthly archives. Incremental loads read only the
archives that can contain candles after the last real open already stored.
The REST API is attempted afterward for the still-unpublished tail. A
network block (HTTP 451) is recorded on the quality report and does not
discard the archive dataset.

Run from the repository root:

    python data_loader.py
    python data_loader.py --full
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from data.errors import DataError, DataSourceUnavailable
from data.ingestion.rest import BinanceRestAdapter
from data.ingestion.vision import BinanceVisionAdapter
from data.schema import EXCHANGE, MARKETS, SUPPORTED_TIMEFRAMES, require_market, require_symbol, require_timeframe
from data_validator import format_report, validate_dataset
from feature_store import FeatureStore

Progress = Callable[[str], None]


def sync_symbol(
    symbol: str = "BTCUSDT",
    timeframes: Sequence[str] = SUPPORTED_TIMEFRAMES,
    *,
    market: str = "usdm",
    store: FeatureStore | None = None,
    full: bool = False,
    include_rest: bool = True,
    now_ms: int | None = None,
    vision: BinanceVisionAdapter | None = None,
    rest: BinanceRestAdapter | None = None,
    on_progress: Progress | None = None,
) -> dict:
    """Fetch, normalize, store, and validate one symbol. Returns the quality report."""

    symbol = require_symbol(symbol)
    market = require_market(market)
    enabled = tuple(require_timeframe(timeframe) for timeframe in timeframes)
    if not enabled:
        raise DataError("no timeframes requested")
    clock = int(time.time() * 1000) if now_ms is None else int(now_ms)
    store = store or FeatureStore()
    vision = vision or BinanceVisionAdapter(market, on_progress=on_progress)
    rest = rest or BinanceRestAdapter(market)
    log = on_progress or (lambda _message: None)

    server_now, rest_error = _probe_rest(rest, include_rest, log)
    frames = {}
    stats = {}
    fetch_log: dict[str, list[dict]] = {}
    rest_rows = 0
    for timeframe in enabled:
        since = None if full else store.last_real_open_ms(EXCHANGE, market, symbol, timeframe)
        if since is None:
            log(f"{symbol} {timeframe}: historical backfill")
            incoming, fetch = vision.fetch_historical(symbol, timeframe, end_ms=clock)
        else:
            log(f"{symbol} {timeframe}: incremental catch-up after open {since}")
            incoming, fetch = vision.fetch_incremental(symbol, timeframe, since, end_ms=clock)
        frame, result = store.upsert(
            incoming,
            exchange=EXCHANGE,
            market=market,
            symbol=symbol,
            timeframe=timeframe,
            now_ms=clock,
            fetch=fetch,
        )
        logged = [fetch.to_dict()]
        if server_now is not None and rest_error is None:
            tail_since = store.last_real_open_ms(EXCHANGE, market, symbol, timeframe)
            try:
                tail, tail_fetch = rest.fetch_incremental(symbol, timeframe, int(tail_since), end_ms=server_now)
            except (DataSourceUnavailable, DataError) as exc:
                rest_error = str(exc)
                log(f"{symbol} {timeframe}: live rest stopped: {exc}")
            else:
                rest_rows += tail_fetch.rows
                logged.append(tail_fetch.to_dict())
                if not tail.empty:
                    frame, result = store.upsert(
                        tail,
                        exchange=EXCHANGE,
                        market=market,
                        symbol=symbol,
                        timeframe=timeframe,
                        now_ms=server_now,
                        fetch=tail_fetch,
                    )
        frames[timeframe] = frame
        stats[timeframe] = result
        fetch_log[timeframe] = logged

    live_rest = {
        "attempted": include_rest,
        "ok": include_rest and rest_error is None,
        "rows": rest_rows,
        "detail": _rest_detail(include_rest, rest_error, rest_rows),
    }
    report = validate_dataset(
        frames,
        now_ms=clock,
        exchange=EXCHANGE,
        market=market,
        symbol=symbol,
        live_rest=live_rest,
        stats=stats,
    )
    for timeframe in enabled:
        section = report["timeframes"][timeframe]
        section["fetches"] = fetch_log[timeframe]
        section["parquet"] = str(store.candle_path(EXCHANGE, market, symbol, timeframe))
    path = store.write_report(EXCHANGE, market, symbol, report)
    report["report_path"] = str(path)
    return report


def _probe_rest(
    rest: BinanceRestAdapter,
    include_rest: bool,
    log: Progress,
) -> tuple[int | None, str | None]:
    if not include_rest:
        return None, None
    try:
        server_now = rest.server_time_ms()
    except (DataSourceUnavailable, DataError) as exc:
        log(f"live rest unavailable: {exc}")
        return None, str(exc)
    return server_now, None


def _rest_detail(include_rest: bool, rest_error: str | None, rest_rows: int) -> str:
    if not include_rest:
        return "not requested"
    if rest_error is not None:
        return rest_error
    return f"appended {rest_rows} closed candles from the live API"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download, normalize, and validate BTCUSDT candles.")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--market", default="usdm", choices=sorted(MARKETS))
    parser.add_argument("--timeframes", default="15m,1h,4h")
    parser.add_argument("--full", action="store_true", help="Re-read historical archives instead of catching up.")
    parser.add_argument("--skip-rest", action="store_true", help="Do not request the live Binance kline API.")
    parser.add_argument("--store", type=Path, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    timeframes = tuple(part.strip() for part in args.timeframes.split(",") if part.strip())
    store = FeatureStore(args.store) if args.store is not None else FeatureStore()
    report = sync_symbol(
        args.symbol,
        timeframes,
        market=args.market,
        store=store,
        full=args.full,
        include_rest=not args.skip_rest,
        on_progress=print,
    )
    print(format_report(report))
    print(f"report: {report['report_path']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
