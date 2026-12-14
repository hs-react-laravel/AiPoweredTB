"""Adapter contract for historical backfill and incremental catch-up."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class FetchMeta:
    """What an adapter read, so the quality report can name its sources."""

    source: str
    rows: int
    archives: int = 0
    monthly_archives: int = 0
    daily_archives: int = 0
    checksums_verified: int = 0
    pages: int = 0
    first_archive: str | None = None
    last_archive: str | None = None

    def to_dict(self) -> dict[str, int | str | None]:
        return {
            "source": self.source,
            "rows": self.rows,
            "archives": self.archives,
            "monthly_archives": self.monthly_archives,
            "daily_archives": self.daily_archives,
            "checksums_verified": self.checksums_verified,
            "pages": self.pages,
            "first_archive": self.first_archive,
            "last_archive": self.last_archive,
        }


class HistoricalIncrementalAdapter(Protocol):
    """One venue that can backfill history and append bars after a stored open."""

    exchange: str
    market: str

    def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int | None = None,
        end_ms: int | None = None,
    ) -> tuple[pd.DataFrame, FetchMeta]:
        """Closed candles with ``open_time_ms`` in ``[start_ms, end)`` by close time.

        ``end_ms`` is an availability cutoff: a candle is included when it
        opened at or after ``start_ms`` and its close (``available_at_ms``)
        is at or before ``end_ms``.
        """

    def fetch_incremental(
        self,
        symbol: str,
        timeframe: str,
        since_open_ms: int,
        end_ms: int | None = None,
    ) -> tuple[pd.DataFrame, FetchMeta]:
        """Closed candles whose open time is strictly after ``since_open_ms``."""
