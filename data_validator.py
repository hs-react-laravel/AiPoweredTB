"""Data-quality checks for a stored OHLCV series and its higher-timeframe join."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from data.availability import format_utc, interval_ms
from data.schema import AVAILABILITY_RULE, CANDLE_COLUMNS, INTERVAL_MS, MAX_GAP_FILL_MS
from feature_store import align_frames

_PRICE_COLUMNS = ("open", "high", "low", "close")
_ACTIVITY_COLUMNS = ("volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume", "trade_count")


def validate_dataset(
    frames: dict[str, pd.DataFrame],
    *,
    now_ms: int,
    exchange: str,
    market: str,
    symbol: str,
    live_rest: dict,
    stats: dict | None = None,
) -> dict:
    """Validate each timeframe and the close-time join across them."""

    sections: dict[str, dict] = {}
    passed = True
    ordered = sorted(frames, key=lambda timeframe: INTERVAL_MS[timeframe])
    for timeframe in ordered:
        section = validate_timeframe(
            frames[timeframe],
            timeframe=timeframe,
            symbol=symbol,
            exchange=exchange,
            market=market,
            now_ms=now_ms,
            stats=None if stats is None else stats.get(timeframe),
        )
        sections[timeframe] = section
        passed = passed and section["passed"]

    if len(ordered) >= 2:
        base = ordered[0]
        higher = {timeframe: frames[timeframe] for timeframe in ordered[1:]}
        try:
            _aligned, audit = align_frames(frames[base], higher)
        except Exception as exc:
            audit = {
                "passed": False,
                "base": base,
                "rows": 0,
                "mismatches": None,
                "higher": {},
                "detail": f"{type(exc).__name__}: {exc}",
            }
        passed = passed and bool(audit["passed"])
    else:
        audit = {
            "passed": True,
            "base": ordered[0] if ordered else None,
            "rows": 0,
            "mismatches": 0,
            "higher": {},
            "detail": "single timeframe; higher-timeframe join not checked",
        }
        passed = passed and True

    return {
        "symbol": symbol,
        "exchange": exchange,
        "market": market,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "availability_rule": AVAILABILITY_RULE,
        "max_gap_fill_ms": MAX_GAP_FILL_MS,
        "as_of_ms": int(now_ms),
        "as_of_utc": format_utc(int(now_ms)),
        "passed": passed,
        "timeframes": sections,
        "alignment": audit,
        "live_rest": live_rest,
    }


def validate_timeframe(
    frame: pd.DataFrame,
    *,
    timeframe: str,
    symbol: str,
    exchange: str,
    market: str,
    now_ms: int,
    stats: object | None = None,
) -> dict:
    step = interval_ms(timeframe)
    column_check = _has_columns(frame)
    checks = [_has_rows(frame), column_check]
    if column_check["passed"]:
        checks.extend(
            [
                _unique_sorted(frame),
                _aligned(frame, step),
                _availability_clock(frame, step),
                _close_times(frame),
                _ohlc(frame),
                _prices(frame),
                _activity(frame),
                _closed_by(frame, now_ms),
                _identity(frame, exchange=exchange, market=market, symbol=symbol, timeframe=timeframe),
                _no_missing(frame, step),
            ]
        )
    first_open, last_open, last_ready, first_close, last_close = _bounds(frame)
    ingest = stats.to_dict() if stats is not None and hasattr(stats, "to_dict") else None
    return {
        "rows": int(len(frame)),
        "synthetic_rows": int(frame["is_synthetic"].astype(bool).sum()) if "is_synthetic" in frame.columns else 0,
        "first_open_time_utc": None if first_open is None else format_utc(first_open),
        "last_open_time_utc": None if last_open is None else format_utc(last_open),
        "last_available_at_utc": None if last_ready is None else format_utc(last_ready),
        "first_close": first_close,
        "last_close": last_close,
        "ingest": ingest,
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
    }


def format_report(report: dict) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        f"{report['symbol']} {report['market']} on {report['exchange']}: {status}",
        report["availability_rule"],
    ]
    for timeframe, section in report["timeframes"].items():
        lines.append(
            f"  {timeframe}: {section['rows']} rows ({section['synthetic_rows']} synthetic) "
            f"{section['first_open_time_utc']} -> {section['last_open_time_utc']}"
        )
        for check in section["checks"]:
            if not check["passed"]:
                lines.append(f"    FAIL {check['name']}: {check['detail']}")
    alignment = report.get("alignment") or {}
    alignment_status = "PASS" if alignment.get("passed") else "FAIL"
    lines.append(f"  alignment: {alignment_status} {alignment.get('detail', '')}")
    rest = report.get("live_rest") or {}
    lines.append(f"  live rest: {rest.get('detail', '')}")
    return "\n".join(lines)


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _has_rows(frame: pd.DataFrame) -> dict:
    return _check("has_rows", len(frame) > 0, f"{len(frame)} rows")


def _has_columns(frame: pd.DataFrame) -> dict:
    missing = [column for column in CANDLE_COLUMNS if column not in frame.columns]
    return _check("columns", not missing, "canonical columns present" if not missing else f"missing {missing}")


def _unique_sorted(frame: pd.DataFrame) -> dict:
    if frame.empty or "open_time_ms" not in frame.columns:
        return _check("unique_sorted_open_times", False, "no open times")
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    unique = len(np.unique(opens)) == len(opens)
    ordered = bool(np.all(opens[1:] > opens[:-1])) if len(opens) > 1 else True
    return _check("unique_sorted_open_times", unique and ordered, f"unique={unique} sorted={ordered}")


def _aligned(frame: pd.DataFrame, step: int) -> dict:
    if frame.empty:
        return _check("aligned_to_interval", False, "no rows")
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    off = int(np.count_nonzero(opens % step))
    return _check("aligned_to_interval", off == 0, f"{off} open times off the {step} ms grid")


def _availability_clock(frame: pd.DataFrame, step: int) -> dict:
    if frame.empty:
        return _check("availability_clock", False, "no rows")
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    ready = frame["available_at_ms"].to_numpy(dtype=np.int64)
    bad = int(np.count_nonzero(ready != opens + step))
    return _check("availability_clock", bad == 0, f"{bad} rows whose usable time is not the candle close")


def _close_times(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return _check("close_time_matches_interval", False, "no rows")
    ready = frame["available_at_ms"].to_numpy(dtype=np.int64)
    close_time = frame["close_time_ms"].to_numpy(dtype=np.int64)
    bad_index = np.flatnonzero(close_time + 1 != ready)
    detail = "exchange close time is the millisecond before the next open"
    if len(bad_index):
        sample = int(frame["open_time_ms"].iloc[int(bad_index[0])])
        detail = f"{len(bad_index)} mismatches, first open {format_utc(sample)}"
    return _check("close_time_matches_interval", len(bad_index) == 0, detail)


def _ohlc(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return _check("ohlc_relationships", False, "no rows")
    open_ = frame["open"].to_numpy(dtype=float)
    high = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    close = frame["close"].to_numpy(dtype=float)
    bad = (high < low) | (high < open_) | (high < close) | (low > open_) | (low > close)
    bad |= ~np.isfinite(open_) | ~np.isfinite(high) | ~np.isfinite(low) | ~np.isfinite(close)
    count = int(np.count_nonzero(bad))
    detail = "high and low bound the open and close"
    if count:
        detail = f"{count} bars break OHLC bounds, first open {_first_open(frame, bad)}"
    return _check("ohlc_relationships", count == 0, detail)


def _prices(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return _check("prices_positive", False, "no rows")
    values = np.column_stack([frame[column].to_numpy(dtype=float) for column in _PRICE_COLUMNS])
    bad = np.any(~np.isfinite(values) | (values <= 0), axis=1)
    count = int(np.count_nonzero(bad))
    detail = "open, high, low, and close are finite and positive"
    if count:
        detail = f"{count} bars have a non-positive price, first open {_first_open(frame, bad)}"
    return _check("prices_positive", count == 0, detail)


def _activity(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return _check("activity_non_negative", False, "no rows")
    bad = np.zeros(len(frame), dtype=bool)
    for column in _ACTIVITY_COLUMNS:
        values = frame[column].to_numpy(dtype=float)
        bad |= ~np.isfinite(values) | (values < 0)
    count = int(np.count_nonzero(bad))
    detail = "volume and trade count are finite and non-negative"
    if count:
        detail = f"{count} bars have negative activity, first open {_first_open(frame, bad)}"
    return _check("activity_non_negative", count == 0, detail)


def _closed_by(frame: pd.DataFrame, now_ms: int) -> dict:
    if frame.empty:
        return _check("no_open_candle", False, "no rows")
    ready = frame["available_at_ms"].to_numpy(dtype=np.int64)
    open_rows = int(np.count_nonzero(ready > int(now_ms)))
    return _check(
        "no_open_candle",
        open_rows == 0,
        "every stored candle was closed at the as-of time" if open_rows == 0 else f"{open_rows} candles still open",
    )


def _identity(frame: pd.DataFrame, *, exchange: str, market: str, symbol: str, timeframe: str) -> dict:
    if frame.empty:
        return _check("exchange_metadata", False, "no rows")
    expected = {
        "exchange": exchange,
        "market": market,
        "symbol": symbol,
        "timeframe": timeframe,
    }
    problems = []
    for column, value in expected.items():
        series = frame[column].astype(str)
        if series.nunique() != 1 or series.iloc[0] != value:
            problems.append(column)
    return _check(
        "exchange_metadata",
        not problems,
        "exchange, market, symbol, and timeframe are constant"
        if not problems
        else f"inconsistent {problems}",
    )


def _no_missing(frame: pd.DataFrame, step: int) -> dict:
    if len(frame) < 2:
        return _check("no_missing_candles", len(frame) == 1, "series is too short to span a gap" if frame.empty else "single candle")
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    span = int((opens[-1] - opens[0]) // step + 1)
    missing = span - len(opens)
    return _check(
        "no_missing_candles",
        missing == 0,
        "open times form a continuous grid" if missing == 0 else f"{missing} candles missing inside the stored range",
    )


def _bounds(frame: pd.DataFrame) -> tuple[int | None, int | None, int | None, float | None, float | None]:
    if frame.empty:
        return None, None, None, None, None
    return (
        int(frame["open_time_ms"].iloc[0]),
        int(frame["open_time_ms"].iloc[-1]),
        int(frame["available_at_ms"].iloc[-1]),
        float(frame["close"].iloc[0]),
        float(frame["close"].iloc[-1]),
    )


def _first_open(frame: pd.DataFrame, bad: np.ndarray) -> str:
    index = int(np.flatnonzero(bad)[0])
    return format_utc(int(frame["open_time_ms"].iloc[index]))
