"""Point-in-time joins, the Parquet store, and the quality report."""

import pandas as pd
import pytest

from data.availability import available_at_ms, interval_ms, timestamp_ms
from data.errors import DataIntegrityError
from data.ingestion.base import FetchMeta
from data.ingestion.normalize import NormalizeResult
from data.schema import INTERVAL_MS
from data_validator import validate_dataset, validate_timeframe
from feature_store import FeatureStore, align_frames, audit_alignment
from tests.candles import normalize_rows, raw_candle


def _series(start: int, timeframe: str, count: int, close: float, now_ms: int) -> pd.DataFrame:
    step = INTERVAL_MS[timeframe]
    rows = [raw_candle(start + index * step, timeframe, close) for index in range(count)]
    frame, _stats = normalize_rows(rows, timeframe, now_ms=now_ms)
    return frame


def test_higher_timeframe_join_waits_for_the_close():
    now = timestamp_ms(2024, 1, 2)
    start = timestamp_ms(2024, 1, 1)
    step = interval_ms("15m")
    base, _stats = normalize_rows(
        [raw_candle(start + index * step, "15m", 100) for index in range(17)],
        "15m",
        now_ms=now,
    )
    higher, _stats = normalize_rows(
        [
            raw_candle(timestamp_ms(2023, 12, 31, 20), "4h", 50),
            raw_candle(timestamp_ms(2024, 1, 1, 0), "4h", 100),
            raw_candle(timestamp_ms(2024, 1, 1, 4), "4h", 200),
        ],
        "4h",
        now_ms=now,
    )
    aligned, audit = align_frames(base, {"4h": higher})
    assert audit["passed"] is True
    assert audit["mismatches"] == 0

    def close_at(hour: int, minute: int) -> float:
        opened = timestamp_ms(2024, 1, 1, hour, minute)
        row = aligned.loc[aligned["open_time_ms"] == opened].iloc[0]
        return float(row["tf4h_close"])

    # 03:45 is still inside the 00:00-04:00 candle, so only the 20:00 close is known.
    assert close_at(3, 30) == 50
    # The 00:00 4h candle closes exactly as the 03:45 15m candle closes.
    assert close_at(3, 45) == 100
    # 04:15 is still inside the 04:00-08:00 candle, so 200 is not visible.
    assert close_at(4, 0) == 100
    assert int((aligned["tf4h_close"] == 200).sum()) == 0

    opened = timestamp_ms(2024, 1, 1, 3, 45)
    row = aligned.loc[aligned["open_time_ms"] == opened].iloc[0]
    assert int(row["available_at_ms"]) == timestamp_ms(2024, 1, 1, 4, 0)
    assert int(row["tf4h_open_time_ms"]) == timestamp_ms(2024, 1, 1, 0, 0)
    assert int(row["tf4h_available_at_ms"]) <= int(row["available_at_ms"])

    leaked = aligned.copy()
    leaked.loc[leaked["open_time_ms"] == opened, "tf4h_open_time_ms"] = timestamp_ms(2024, 1, 1, 4, 0)
    failed = audit_alignment(leaked, {"4h": higher}, base_timeframe="15m")
    assert failed["passed"] is False
    assert failed["mismatches"] >= 1


def test_store_round_trip_as_of_and_idempotent_upsert(tmp_path):
    now = timestamp_ms(2024, 1, 2)
    start = timestamp_ms(2024, 1, 1)
    step = interval_ms("1h")
    rows = [raw_candle(start + index * step, "1h", 100 + index) for index in range(5)]
    # One missing hour between the first and third bars, short enough to fill.
    gapped = [rows[0], rows[2], rows[3], rows[4]]
    store = FeatureStore(tmp_path)
    incoming = pd.DataFrame(gapped).drop(columns=["available_at_ms"])
    frame, stats = store.upsert(
        incoming,
        exchange="binance",
        market="usdm",
        symbol="BTCUSDT",
        timeframe="1h",
        now_ms=now,
        fetch=FetchMeta(source="test", rows=len(gapped)),
    )
    assert stats.missing_candles_filled == 1
    assert bool(frame.loc[frame["open_time_ms"] == start + step, "is_synthetic"].iloc[0]) is True

    as_of = available_at_ms(start + 2 * step, "1h")
    visible = store.read("binance", "usdm", "BTCUSDT", "1h", as_of_ms=as_of)
    assert list(visible["open_time_ms"]) == [start, start + step, start + 2 * step]
    hidden = store.read("binance", "usdm", "BTCUSDT", "1h")
    assert len(hidden) > len(visible)

    again, again_stats = store.upsert(
        incoming,
        exchange="binance",
        market="usdm",
        symbol="BTCUSDT",
        timeframe="1h",
        now_ms=now,
        fetch=FetchMeta(source="test", rows=len(gapped)),
    )
    assert list(again["open_time_ms"]) == list(frame["open_time_ms"])
    assert int(again["is_synthetic"].sum()) == int(frame["is_synthetic"].sum())
    assert again_stats.rows_out == stats.rows_out
    meta = store.read_metadata("binance", "usdm", "BTCUSDT", "1h")
    assert meta is not None
    assert len(meta["fetches"]) == 2
    assert meta["availability_rule"]


def test_write_rejects_a_clock_that_leaks_the_close(tmp_path):
    now = timestamp_ms(2024, 1, 2)
    frame, _stats = normalize_rows([raw_candle(timestamp_ms(2024, 1, 1), "1h", 100)], "1h", now_ms=now)
    frame = frame.copy()
    frame["available_at_ms"] = frame["available_at_ms"] - 1
    store = FeatureStore(tmp_path)
    with pytest.raises(DataIntegrityError):
        store.write_candles(
            frame,
            NormalizeResult(rows_out=1),
            exchange="binance",
            market="usdm",
            symbol="BTCUSDT",
            timeframe="1h",
        )


def test_validator_fails_broken_ohlc_and_passes_a_closed_grid():
    now = timestamp_ms(2024, 1, 2)
    start = timestamp_ms(2024, 1, 1)
    base = _series(start, "15m", 16, 100, now)
    higher = _series(start, "1h", 4, 100, now)
    broken = base.copy()
    broken.loc[0, "high"] = broken.loc[0, "low"] - 1
    failed = validate_timeframe(
        broken,
        timeframe="15m",
        symbol="BTCUSDT",
        exchange="binance",
        market="usdm",
        now_ms=now,
    )
    assert failed["passed"] is False
    assert any(check["name"] == "ohlc_relationships" and not check["passed"] for check in failed["checks"])

    report = validate_dataset(
        {"15m": base, "1h": higher},
        now_ms=now,
        exchange="binance",
        market="usdm",
        symbol="BTCUSDT",
        live_rest={"attempted": False, "ok": False, "rows": 0, "detail": "not requested"},
    )
    assert report["passed"] is True
    assert report["alignment"]["passed"] is True
    assert report["alignment"]["higher"]["1h"]["mismatches"] == 0

