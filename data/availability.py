"""Candle-close availability.

Decisions are timed at the close of a base candle. A candle, including one
from a higher timeframe, is visible only once its full interval has elapsed.
Joining a higher timeframe on its open time leaks the future close into
earlier base bars; joining on ``available_at_ms`` does not.

Example. A 4h candle opens 00:00 and closes 04:00. The 15m bar that closes
at 03:45 may use the 4h candle that closed at 00:00. It may not use the
4h candle that opened at 00:00, because that close is not known until 04:00.
The 15m bar that closes at 04:00 may use it.
"""

from __future__ import annotations

from datetime import datetime, timezone

from data.schema import INTERVAL_MS, require_timeframe

_US_PER_MS = 1000
_MICROS_THRESHOLD = 10**14


def to_epoch_ms(value: int) -> int:
    """Accept exchange milliseconds or microseconds and return milliseconds."""

    value = int(value)
    if value >= _MICROS_THRESHOLD:
        return value // _US_PER_MS
    return value


def interval_ms(timeframe: str) -> int:
    return INTERVAL_MS[require_timeframe(timeframe)]


def available_at_ms(open_time_ms: int, timeframe: str) -> int:
    """First instant ``open_time_ms`` may be read. Equal to its close."""

    return int(open_time_ms) + interval_ms(timeframe)


def exchange_close_time_ms(open_time_ms: int, timeframe: str) -> int:
    """Binance inclusive close time: one millisecond before the next open."""

    return available_at_ms(open_time_ms, timeframe) - 1


def is_aligned(open_time_ms: int, timeframe: str) -> bool:
    return int(open_time_ms) % interval_ms(timeframe) == 0


def is_available(open_time_ms: int, timeframe: str, as_of_ms: int) -> bool:
    """True when the candle has closed at or before ``as_of_ms``."""

    return available_at_ms(open_time_ms, timeframe) <= int(as_of_ms)


def latest_closed_open(timeframe: str, as_of_ms: int) -> int | None:
    """Open time of the newest candle of ``timeframe`` that has closed by ``as_of_ms``."""

    step = interval_ms(timeframe)
    as_of = int(as_of_ms)
    if as_of < step:
        return None
    return ((as_of - step) // step) * step


def format_utc(epoch_ms: int) -> str:
    return datetime.fromtimestamp(int(epoch_ms) / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    moment = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    return int(moment.timestamp() * 1000)
