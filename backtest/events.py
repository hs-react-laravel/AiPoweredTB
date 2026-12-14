"""Events the backtester records, in simulation order.

An entry is stamped at the fill bar's open. An intrabar exit is stamped at
that bar's close: the path inside the bar is not observed, only the OHLC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Side = Literal["long", "short"]


@dataclass(frozen=True)
class Bar:
    """One closed candle."""

    open_time_ms: int
    available_at_ms: int
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class Signal:
    """A decision made at a bar close. The fill, if any, is the next open."""

    side: Side
    stop_distance: float
    target_r: float
    partial_fraction: float = 0.0
    partial_r: float = 1.0
    name: str = ""

    def validate(self) -> None:
        from backtest.errors import BacktestError

        if self.side not in ("long", "short"):
            raise BacktestError("signal side must be long or short")
        if self.stop_distance <= 0 or not _finite(self.stop_distance):
            raise BacktestError("stop_distance must be a positive price distance")
        if self.target_r <= 0 or not _finite(self.target_r):
            raise BacktestError("target_r must be positive")
        if not 0 <= self.partial_fraction < 1 or not _finite(self.partial_fraction):
            raise BacktestError("partial_fraction must be in [0, 1)")
        if self.partial_r <= 0 or not _finite(self.partial_r):
            raise BacktestError("partial_r must be positive")


@dataclass(frozen=True)
class MarketEvent:
    time_ms: int
    open_time_ms: int
    open: float
    high: float
    low: float
    close: float
    kind: str = "market"


@dataclass(frozen=True)
class SignalEvent:
    time_ms: int
    side: str
    stop_distance: float
    target_r: float
    name: str
    kind: str = "signal"


@dataclass(frozen=True)
class OrderEvent:
    time_ms: int
    side: str
    stop_distance: float
    kind: str = "order"


@dataclass(frozen=True)
class FillEvent:
    time_ms: int
    side: str
    action: str
    qty: float
    price: float
    fee: float
    reason: str
    kind: str = "fill"


@dataclass(frozen=True)
class FundingEvent:
    time_ms: int
    cashflow: float
    kind: str = "funding"


@dataclass(frozen=True)
class ExpireEvent:
    time_ms: int
    side: str
    kind: str = "expire"


def _finite(value: float) -> bool:
    return value == value and abs(value) != float("inf")
