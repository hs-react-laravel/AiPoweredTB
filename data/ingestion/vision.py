"""Historical and incremental candles from Binance Vision archives.

Monthly zip files are the backfill. Daily zip files cover days that do not
have a monthly file yet (the current month, and late 2019 for USD-M). Each
zip is checked against its published SHA-256 sidecar before it is parsed.

The public REST API is a separate adapter. From networks where Binance
returns HTTP 451, Vision is the source that can actually build the dataset.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import urllib.parse
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree

import pandas as pd

from data.availability import interval_ms, timestamp_ms, to_epoch_ms
from data.errors import DataError, DataIntegrityError
from data.ingestion.base import FetchMeta
from data.ingestion.http import get_bytes, get_text
from data.schema import (
    VISION_SOURCE,
    empty_candles,
    require_market,
    require_symbol,
    require_timeframe,
)

S3_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION_URL = "https://data.binance.vision"
_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_MARKET_ROOT = {
    "usdm": "data/futures/um",
    "spot": "data/spot",
}
_DAILY_NAME = re.compile(
    r"^(?P<symbol>[A-Z0-9]+)-(?P<tf>\d+[mhdw])-(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})\.zip$"
)
_MONTHLY_NAME = re.compile(
    r"^(?P<symbol>[A-Z0-9]+)-(?P<tf>\d+[mhdw])-(?P<year>\d{4})-(?P<month>\d{2})\.zip$"
)
_HEADER_NAMES = frozenset({"open_time", "open time"})

Progress = Callable[[str], None]


@dataclass(frozen=True)
class Archive:
    name: str
    url: str
    frequency: str
    start_ms: int
    end_ms: int


def parse_checksum(text: str) -> str:
    token = text.strip().split()[0].lower() if text.strip() else ""
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise DataIntegrityError(f"unexpected checksum file: {text[:80]!r}")
    return token


def verify_zip(blob: bytes, checksum_text: str, filename: str) -> None:
    expected = parse_checksum(checksum_text)
    actual = hashlib.sha256(blob).hexdigest()
    if actual != expected:
        raise DataIntegrityError(f"checksum mismatch for {filename}")


def parse_list_bucket(xml_text: str) -> tuple[list[str], str | None, bool]:
    root = ElementTree.fromstring(xml_text)
    keys = [node.text for node in root.findall("s3:Contents/s3:Key", _S3_NS) if node.text]
    token_node = root.find("s3:NextContinuationToken", _S3_NS)
    truncated_text = root.findtext("s3:IsTruncated", default="false", namespaces=_S3_NS) or "false"
    token = token_node.text if token_node is not None and token_node.text else None
    return keys, token, truncated_text.lower() == "true"


def parse_archive_name(name: str, *, symbol: str, timeframe: str, key: str) -> Archive | None:
    daily = _DAILY_NAME.match(name)
    if daily:
        if daily.group("symbol") != symbol or daily.group("tf") != timeframe:
            return None
        year, month, day = (int(daily.group(part)) for part in ("year", "month", "day"))
        start_ms, end_ms = _day_span(year, month, day)
        return Archive(name, _object_url(key), "daily", start_ms, end_ms)
    monthly = _MONTHLY_NAME.match(name)
    if monthly:
        if monthly.group("symbol") != symbol or monthly.group("tf") != timeframe:
            return None
        year, month = int(monthly.group("year")), int(monthly.group("month"))
        start_ms, end_ms = _month_span(year, month)
        return Archive(name, _object_url(key), "monthly", start_ms, end_ms)
    return None


def select_archives(
    archives: Sequence[Archive],
    *,
    start_ms: int | None,
    end_ms: int | None,
    since_open_ms: int | None,
) -> list[Archive]:
    """Pick the files that can contain candles in the requested window.

    A monthly file replaces the daily files inside that month so the same
    candle is not downloaded twice. Incremental catch-up keeps only archives
    that end after the last stored open.
    """

    chosen: list[Archive] = []
    for archive in archives:
        if since_open_ms is not None and archive.end_ms <= since_open_ms:
            continue
        if start_ms is not None and archive.end_ms <= start_ms:
            continue
        if end_ms is not None and archive.start_ms >= end_ms:
            continue
        chosen.append(archive)
    monthly = [archive for archive in chosen if archive.frequency == "monthly"]
    pruned = [
        archive
        for archive in chosen
        if archive.frequency == "monthly" or not _covered_by_monthly(archive, monthly)
    ]
    pruned.sort(key=lambda archive: (archive.start_ms, 0 if archive.frequency == "monthly" else 1))
    return pruned


def parse_kline_csv(
    text: str,
    *,
    timeframe: str,
    exchange: str,
    market: str,
    symbol: str,
    source: str,
) -> pd.DataFrame:
    """Parse a Vision kline CSV, with or without a header, into candle columns."""

    step = interval_ms(timeframe)
    columns: dict[str, list[object]] = {
        "open_time_ms": [],
        "close_time_ms": [],
        "available_at_ms": [],
        "open": [],
        "high": [],
        "low": [],
        "close": [],
        "volume": [],
        "quote_volume": [],
        "trade_count": [],
        "taker_buy_base_volume": [],
        "taker_buy_quote_volume": [],
        "is_synthetic": [],
        "exchange": [],
        "market": [],
        "symbol": [],
        "timeframe": [],
    }
    for raw in _csv_rows(text):
        if len(raw) < 11:
            raise DataIntegrityError(f"{source} row has {len(raw)} fields")
        try:
            open_ms = to_epoch_ms(int(raw[0]))
            close_ms = to_epoch_ms(int(raw[6]))
            prices = [float(raw[index]) for index in (1, 2, 3, 4, 5, 7, 9, 10)]
            trades = int(raw[8])
        except ValueError as exc:
            raise DataIntegrityError(f"{source} has a non-numeric kline row") from exc
        columns["open_time_ms"].append(open_ms)
        columns["close_time_ms"].append(close_ms)
        columns["available_at_ms"].append(open_ms + step)
        columns["open"].append(prices[0])
        columns["high"].append(prices[1])
        columns["low"].append(prices[2])
        columns["close"].append(prices[3])
        columns["volume"].append(prices[4])
        columns["quote_volume"].append(prices[5])
        columns["trade_count"].append(trades)
        columns["taker_buy_base_volume"].append(prices[6])
        columns["taker_buy_quote_volume"].append(prices[7])
        columns["is_synthetic"].append(False)
        columns["exchange"].append(exchange)
        columns["market"].append(market)
        columns["symbol"].append(symbol)
        columns["timeframe"].append(timeframe)
    if not columns["open_time_ms"]:
        return empty_candles()
    return pd.DataFrame(columns)


class BinanceVisionAdapter:
    """Reads USD-M or spot kline archives for one Binance symbol."""

    exchange = "binance"

    def __init__(self, market: str = "usdm", *, workers: int = 6, on_progress: Progress | None = None) -> None:
        self.market = require_market(market)
        self.workers = workers
        self.on_progress = on_progress
        self._listed: dict[str, list[str]] = {}

    def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> tuple[pd.DataFrame, FetchMeta]:
        return self._fetch(symbol, timeframe, start_ms=start_ms, end_ms=end_ms, since_open_ms=None)

    def fetch_incremental(
        self,
        symbol: str,
        timeframe: str,
        since_open_ms: int,
        end_ms: int | None = None,
    ) -> tuple[pd.DataFrame, FetchMeta]:
        return self._fetch(
            symbol,
            timeframe,
            start_ms=None,
            end_ms=end_ms,
            since_open_ms=int(since_open_ms),
        )

    def _fetch(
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
        archives = self._archives(symbol, timeframe)
        selected = select_archives(
            archives,
            start_ms=start_ms,
            end_ms=end_ms,
            since_open_ms=since_open_ms,
        )
        if self.on_progress:
            self.on_progress(f"{symbol} {timeframe}: downloading {len(selected)} archives")
        frames = self._download_all(selected, symbol=symbol, timeframe=timeframe)
        combined = _concat(frames)
        combined = _apply_window(combined, start_ms=start_ms, end_ms=end_ms, since_open_ms=since_open_ms)
        meta = FetchMeta(
            source=VISION_SOURCE,
            rows=int(len(combined)),
            archives=len(selected),
            monthly_archives=sum(1 for archive in selected if archive.frequency == "monthly"),
            daily_archives=sum(1 for archive in selected if archive.frequency == "daily"),
            checksums_verified=len(selected),
            first_archive=selected[0].name if selected else None,
            last_archive=selected[-1].name if selected else None,
        )
        if self.on_progress:
            self.on_progress(f"{symbol} {timeframe}: {meta.rows} archive rows")
        return combined, meta

    def _archives(self, symbol: str, timeframe: str) -> list[Archive]:
        found: list[Archive] = []
        for frequency in ("monthly", "daily"):
            prefix = f"{_MARKET_ROOT[self.market]}/{frequency}/klines/{symbol}/{timeframe}/"
            for key in self._list_zips(prefix):
                archive = parse_archive_name(key.rsplit("/", 1)[-1], symbol=symbol, timeframe=timeframe, key=key)
                if archive is not None:
                    found.append(archive)
        if not found:
            raise DataError(f"no Binance Vision archives for {self.market} {symbol} {timeframe}")
        return found

    def _list_zips(self, prefix: str) -> list[str]:
        cached = self._listed.get(prefix)
        if cached is not None:
            return cached
        keys: list[str] = []
        token: str | None = None
        while True:
            params: dict[str, str] = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if token:
                params["continuation-token"] = token
            xml_text = get_text(S3_URL + "?" + urllib.parse.urlencode(params))
            page, token, truncated = parse_list_bucket(xml_text)
            keys.extend(key for key in page if key.endswith(".zip"))
            if not truncated:
                break
            if not token:
                raise DataIntegrityError(f"truncated listing for {prefix} without a continuation token")
        self._listed[prefix] = keys
        return keys

    def _download_all(self, archives: Sequence[Archive], *, symbol: str, timeframe: str) -> list[pd.DataFrame]:
        if not archives:
            return []
        frames: list[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [
                pool.submit(_load_archive, archive, exchange=self.exchange, market=self.market, symbol=symbol, timeframe=timeframe)
                for archive in archives
            ]
            total = len(futures)
            for done, future in enumerate(as_completed(futures), start=1):
                frames.append(future.result())
                if self.on_progress and (done % 25 == 0 or done == total):
                    self.on_progress(f"{symbol} {timeframe}: {done}/{total} archives verified")
        return frames


def _load_archive(
    archive: Archive,
    *,
    exchange: str,
    market: str,
    symbol: str,
    timeframe: str,
) -> pd.DataFrame:
    blob = get_bytes(archive.url)
    checksum = get_text(archive.url + ".CHECKSUM")
    verify_zip(blob, checksum, archive.name)
    with zipfile.ZipFile(io.BytesIO(blob)) as bundle:
        names = [name for name in bundle.namelist() if name.endswith(".csv")]
        if len(names) != 1:
            raise DataIntegrityError(f"{archive.name} contains {names or 'no csv'}")
        text = bundle.read(names[0]).decode("utf-8-sig")
    return parse_kline_csv(
        text,
        timeframe=timeframe,
        exchange=exchange,
        market=market,
        symbol=symbol,
        source=archive.name,
    )


def _object_url(key: str) -> str:
    return VISION_URL + "/" + key


def _month_span(year: int, month: int) -> tuple[int, int]:
    start_ms = timestamp_ms(year, month, 1)
    if month == 12:
        end_ms = timestamp_ms(year + 1, 1, 1)
    else:
        end_ms = timestamp_ms(year, month + 1, 1)
    return start_ms, end_ms


def _day_span(year: int, month: int, day: int) -> tuple[int, int]:
    start = datetime(year, month, day, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def _covered_by_monthly(archive: Archive, monthly: Sequence[Archive]) -> bool:
    return any(month.start_ms <= archive.start_ms and archive.end_ms <= month.end_ms for month in monthly)


def _csv_rows(text: str):
    header_pending = True
    for raw in csv.reader(io.StringIO(text)):
        if not raw or not raw[0].strip():
            continue
        if header_pending:
            header_pending = False
            if raw[0].strip().lower() in _HEADER_NAMES:
                continue
        yield raw


def _concat(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    useful = [frame for frame in frames if not frame.empty]
    if not useful:
        return empty_candles()
    return pd.concat(useful, ignore_index=True)


def _apply_window(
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
    return frame.loc[mask].reset_index(drop=True)
