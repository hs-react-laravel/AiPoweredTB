"""Archive parsing, archive selection, and REST pagination."""

import hashlib

import pytest

from data.availability import interval_ms, timestamp_ms
from data.errors import DataIntegrityError
from data.ingestion.rest import BinanceRestAdapter
from data.ingestion.vision import (
    Archive,
    parse_archive_name,
    parse_checksum,
    parse_kline_csv,
    parse_list_bucket,
    select_archives,
    verify_zip,
)


def test_checksum_round_trip_and_mismatch():
    blob = b"abc"
    digest = hashlib.sha256(blob).hexdigest()
    assert parse_checksum(f"{digest}  BTCUSDT-15m-2024-06.zip\n") == digest
    verify_zip(blob, f"{digest}  BTCUSDT-15m-2024-06.zip\n", "BTCUSDT-15m-2024-06.zip")
    with pytest.raises(DataIntegrityError):
        verify_zip(blob, f"{'00' * 32}  BTCUSDT-15m-2024-06.zip\n", "BTCUSDT-15m-2024-06.zip")


def test_kline_csv_header_microseconds_and_headerless():
    open_ms = 1_577_836_800_000
    step = interval_ms("15m")
    close_ms = open_ms + step - 1
    header = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
        "taker_buy_volume,taker_buy_quote_volume,ignore\n"
        f"{open_ms * 1000},1,2,0.5,1.5,3,{close_ms * 1000},4,5,0.2,0.3,0\n"
    )
    frame = parse_kline_csv(
        header,
        timeframe="15m",
        exchange="binance",
        market="usdm",
        symbol="BTCUSDT",
        source="header.csv",
    )
    assert int(frame.iloc[0]["open_time_ms"]) == open_ms
    assert int(frame.iloc[0]["close_time_ms"]) == close_ms
    assert int(frame.iloc[0]["available_at_ms"]) == open_ms + step
    assert frame.iloc[0]["close"] == 1.5

    naked = f"{open_ms},7171.43,7225,7171.10,7210.24,10,{close_ms},20,7,4,8,0\n"
    naked_frame = parse_kline_csv(
        naked,
        timeframe="15m",
        exchange="binance",
        market="usdm",
        symbol="BTCUSDT",
        source="naked.csv",
    )
    assert len(naked_frame) == 1
    assert naked_frame.iloc[0]["high"] == 7225


def test_list_bucket_and_archive_windows():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <IsTruncated>true</IsTruncated>
  <NextContinuationToken>abc+def</NextContinuationToken>
  <Contents><Key>data/futures/um/monthly/klines/BTCUSDT/15m/BTCUSDT-15m-2020-01.zip</Key></Contents>
  <Contents><Key>data/futures/um/monthly/klines/BTCUSDT/15m/BTCUSDT-15m-2020-01.zip.CHECKSUM</Key></Contents>
</ListBucketResult>
"""
    keys, token, truncated = parse_list_bucket(xml)
    assert truncated is True
    assert token == "abc+def"
    assert [key for key in keys if key.endswith(".zip")] == [
        "data/futures/um/monthly/klines/BTCUSDT/15m/BTCUSDT-15m-2020-01.zip"
    ]

    monthly = parse_archive_name(
        "BTCUSDT-15m-2020-01.zip",
        symbol="BTCUSDT",
        timeframe="15m",
        key="data/futures/um/monthly/klines/BTCUSDT/15m/BTCUSDT-15m-2020-01.zip",
    )
    assert monthly is not None
    assert monthly.start_ms == timestamp_ms(2020, 1, 1)
    assert monthly.end_ms == timestamp_ms(2020, 2, 1)
    assert monthly.frequency == "monthly"


def test_select_archives_prefers_monthly_and_incremental_tail():
    january = Archive("jan.zip", "u", "monthly", timestamp_ms(2020, 1, 1), timestamp_ms(2020, 2, 1))
    inside = Archive("day.zip", "u", "daily", timestamp_ms(2020, 1, 15), timestamp_ms(2020, 1, 16))
    before = Archive("pre.zip", "u", "daily", timestamp_ms(2019, 12, 31), timestamp_ms(2020, 1, 1))
    selected = select_archives([january, inside, before], start_ms=None, end_ms=None, since_open_ms=None)
    names = [archive.name for archive in selected]
    assert names == ["pre.zip", "jan.zip"]

    november = Archive("nov.zip", "u", "monthly", timestamp_ms(2026, 11, 1), timestamp_ms(2026, 12, 1))
    december_11 = Archive("d11.zip", "u", "daily", timestamp_ms(2026, 12, 11), timestamp_ms(2026, 12, 12))
    december_12 = Archive("d12.zip", "u", "daily", timestamp_ms(2026, 12, 12), timestamp_ms(2026, 12, 13))
    since = timestamp_ms(2026, 12, 12, 23, 45)
    tail = select_archives(
        [november, december_11, december_12],
        start_ms=None,
        end_ms=None,
        since_open_ms=since,
    )
    assert [archive.name for archive in tail] == ["d12.zip"]


def test_rest_pages_drop_the_forming_candle():
    start = timestamp_ms(2024, 1, 1)
    step = interval_ms("1h")
    klines = []
    for index in range(4):
        open_ms = start + index * step
        klines.append(
            [open_ms, "10", "11", "9", "10.5", "1", open_ms + step - 1, "2", 3, "0.4", "0.5", "0"]
        )
    calls: list[dict] = []

    def getter(path, params):
        calls.append(dict(params))
        cursor = int(params["startTime"])
        limit = int(params["limit"])
        return [row for row in klines if int(row[0]) >= cursor][:limit]

    adapter = BinanceRestAdapter(getter=getter, pause_s=0, page_limit=2)
    frame, meta = adapter.fetch_historical("BTCUSDT", "1h", start_ms=start, end_ms=start + 3 * step)
    assert meta.pages == 3
    assert len(frame) == 3
    assert int(frame.iloc[-1]["open_time_ms"]) == start + 2 * step
    assert calls[1]["startTime"] == start + 2 * step
    assert path_was_klines(calls)
    assert "BTCUSDT" == calls[0]["symbol"]


def path_was_klines(calls: list[dict]) -> bool:
    return all("symbol" in call for call in calls)
