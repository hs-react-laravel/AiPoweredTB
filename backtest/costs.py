"""Spread, commission, slippage, and funding.

``spread_bps`` is the full bid-ask width. Each fill pays half of it, plus
``slippage_bps``, on the adverse side: buys print higher, sells print lower.
Commission is charged on the filled notional. Funding is the USDM rate
applied to positions still open at the close of a bar whose interval
contains a funding instant (00:00, 08:00, and 16:00 UTC when the interval
is eight hours). A long pays a positive rate and a short receives it.
"""

from __future__ import annotations

from dataclasses import dataclass

from backtest.errors import BacktestError

_AMBIGUITY = frozenset({"worst", "best", "open_proximity"})


@dataclass(frozen=True)
class CostModel:
    """Execution assumptions for one backtest."""

    spread_bps: float = 1.0
    commission_bps: float = 4.0
    slippage_bps: float = 1.0
    funding_rate: float = 0.0001
    funding_interval_ms: int = 8 * 60 * 60 * 1000
    ambiguity: str = "worst"

    def validate(self) -> None:
        for name in ("spread_bps", "commission_bps", "slippage_bps"):
            value = getattr(self, name)
            if not _finite(value) or value < 0:
                raise BacktestError(f"{name} must be a non-negative finite number")
        if not _finite(self.funding_rate):
            raise BacktestError("funding_rate must be finite")
        if isinstance(self.funding_interval_ms, bool) or not isinstance(self.funding_interval_ms, int):
            raise BacktestError("funding_interval_ms must be a positive integer")
        if self.funding_interval_ms < 1:
            raise BacktestError("funding_interval_ms must be a positive integer")
        if self.ambiguity not in _AMBIGUITY:
            raise BacktestError("ambiguity must be worst, best, or open_proximity")


def execution_price(price: float, side: str, action: str, costs: CostModel) -> float:
    """Adverse fill. ``action`` is ``entry`` or ``exit``."""

    adverse = (costs.spread_bps / 2.0 + costs.slippage_bps) / 10_000.0
    paying_up = (side == "long" and action == "entry") or (side == "short" and action == "exit")
    if paying_up:
        return price * (1.0 + adverse)
    return price * (1.0 - adverse)


def commission(qty: float, price: float, costs: CostModel) -> float:
    return abs(qty) * price * costs.commission_bps / 10_000.0


def mark_price(close: float, side: str, costs: CostModel) -> float:
    """Exit-side quote used for equity. Slippage is not included until a fill."""

    half = costs.spread_bps / 2.0 / 10_000.0
    if side == "long":
        return close * (1.0 - half)
    return close * (1.0 + half)


def funding_times(open_ms: int, close_ms: int, interval_ms: int) -> list[int]:
    """Funding instants in ``(open_ms, close_ms]``."""

    if close_ms <= open_ms or interval_ms < 1:
        return []
    instant = (int(open_ms) // int(interval_ms) + 1) * int(interval_ms)
    times: list[int] = []
    while instant <= close_ms:
        times.append(instant)
        instant += int(interval_ms)
    return times


def _finite(value: float) -> bool:
    return value == value and abs(value) != float("inf")
