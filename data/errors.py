"""Errors raised while loading or checking market data."""


class DataError(Exception):
    """The dataset could not be loaded or written safely."""


class DataIntegrityError(DataError):
    """Archive bytes, checksums, or candle clocks do not match the contract."""


class ArchiveNotFound(DataError):
    """The archive URL is not published (HTTP 404)."""


class DataSourceUnavailable(DataError):
    """The exchange endpoint refused the request (for example HTTP 451)."""

    def __init__(self, source: str, status: int, detail: str) -> None:
        self.source = source
        self.status = status
        self.detail = detail
        super().__init__(f"{source} unavailable (HTTP {status}): {detail}")


class UnsupportedSeries(DataError):
    """Symbol, market, or timeframe is outside the enabled set."""


class LookaheadError(DataError):
    """A higher-timeframe value would be visible before that candle closed."""
