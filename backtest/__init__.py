"""SmartBS Backtester v1: events, fills, and the RollE baseline."""

from backtest.costs import CostModel
from backtest.engine import BACKTESTER_VERSION, Backtester, BacktestResult
from backtest.errors import BacktestError
from backtest.strategies import RollE

__all__ = [
    "BACKTESTER_VERSION",
    "BacktestError",
    "BacktestResult",
    "Backtester",
    "CostModel",
    "RollE",
]
