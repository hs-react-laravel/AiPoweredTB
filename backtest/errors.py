"""Errors raised while preparing or running a backtest."""

from data.errors import DataError


class BacktestError(DataError):
    """The candles, the costs, or a signal cannot be simulated."""
