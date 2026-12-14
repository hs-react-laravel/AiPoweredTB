"""Market-data types, candle-close rules, and ingestion adapters."""

from data.availability import available_at_ms, is_available, latest_closed_open
from data.schema import AVAILABILITY_RULE, SUPPORTED_SYMBOLS, SUPPORTED_TIMEFRAMES

__all__ = [
    "AVAILABILITY_RULE",
    "SUPPORTED_SYMBOLS",
    "SUPPORTED_TIMEFRAMES",
    "available_at_ms",
    "is_available",
    "latest_closed_open",
]
