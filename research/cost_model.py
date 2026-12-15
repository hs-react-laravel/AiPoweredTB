"""Fees, spread, slippage, and funding in return space.

The backtester fills orders on a path. This module charges the same
basis-point assumptions on a position series, which is the score used to
compare a model with a baseline before a full simulation.

Position ``1`` is long one unit of equity and ``-1`` is short one unit.
The gross bar return is ``position * forward_return``. Turnover pays
commission on the traded notional plus half the spread and the slippage.
The book starts at ``prior_position`` and, by default, flattens after the
last bar, so an open book pays its exit.

Funding uses the backtester clock. A long pays a positive rate and a short
receives it, once for each funding instant inside the bar. A non-zero
funding rate is charged only when ``open_time_ms`` and ``bar_ms`` place
those instants.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backtest.costs import CostModel
from research.errors import ResearchError, require_finite, require_int


@dataclass(frozen=True)
class CostedPath:
    """Per-bar gross return, cost pieces, and the net research return."""

    gross: np.ndarray
    traded: np.ndarray
    trading: np.ndarray
    funding: np.ndarray
    net: np.ndarray
    funding_applied: bool


def turnover_cost_rate(costs: CostModel) -> float:
    """Drag, in return units, of trading one unit of exposure."""

    costs.validate()
    return (costs.commission_bps + costs.spread_bps / 2.0 + costs.slippage_bps) / 10_000.0


def funding_events(open_time_ms: np.ndarray, bar_ms: int, costs: CostModel) -> np.ndarray:
    """Count funding instants in each bar ``(open, open + bar_ms]``."""

    costs.validate()
    opens = _time_array(open_time_ms)
    width = require_int("bar_ms", bar_ms, minimum=1)
    interval = int(costs.funding_interval_ms)
    close = opens + width
    first = (opens // interval + 1) * interval
    counts = np.zeros(opens.shape, dtype=np.int64)
    hit = first <= close
    counts[hit] = (close[hit] - first[hit]) // interval + 1
    return counts


def apply_costs(
    positions: np.ndarray,
    forward_returns: np.ndarray,
    costs: CostModel,
    *,
    prior_position: float = 0.0,
    flatten: bool = True,
    open_time_ms: np.ndarray | None = None,
    bar_ms: int | None = None,
) -> CostedPath:
    """Net return of a position series under ``costs``."""

    position = _series(positions, "positions")
    forward = _series(forward_returns, "forward_returns")
    if position.shape != forward.shape:
        raise ResearchError("positions and forward_returns must have the same length")
    if position.size == 0:
        raise ResearchError("positions must cover at least one bar")
    prior = require_finite("prior_position", prior_position)
    if type(flatten) is not bool:
        raise ResearchError("flatten must be true or false")
    if (open_time_ms is None) != (bar_ms is None):
        raise ResearchError("open_time_ms and bar_ms are passed together")
    if open_time_ms is not None:
        opens = _time_array(open_time_ms)
        if opens.shape != position.shape:
            raise ResearchError("open_time_ms must align with positions")
        require_int("bar_ms", bar_ms, minimum=1)
    rate = turnover_cost_rate(costs)

    previous = np.empty_like(position)
    previous[0] = prior
    if position.size > 1:
        previous[1:] = position[:-1]
    traded = np.abs(position - previous)
    if flatten:
        traded[-1] += abs(float(position[-1]))
    trading = traded * rate
    funding, applied = _funding(position, costs, open_time_ms, bar_ms)
    gross = position * forward
    return CostedPath(
        gross=gross,
        traded=traded,
        trading=trading,
        funding=funding,
        net=gross - trading - funding,
        funding_applied=applied,
    )


def _funding(
    position: np.ndarray,
    costs: CostModel,
    open_time_ms: np.ndarray | None,
    bar_ms: int | None,
) -> tuple[np.ndarray, bool]:
    if costs.funding_rate == 0.0:
        return np.zeros(position.shape, dtype=np.float64), False
    if open_time_ms is None or bar_ms is None:
        raise ResearchError("funding_rate is set; pass open_time_ms and bar_ms so each charge lands on a candle")
    opens = _time_array(open_time_ms)
    if opens.shape != position.shape:
        raise ResearchError("open_time_ms must align with positions")
    counts = funding_events(opens, bar_ms, costs)
    return position * float(costs.funding_rate) * counts.astype(np.float64), True


def _series(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ResearchError(f"{name} must be one series")
    if array.size and not np.isfinite(array).all():
        raise ResearchError(f"{name} must be finite")
    return array


def _time_array(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype == np.bool_:
        raise ResearchError("open_time_ms must be one series of candle opens")
    if np.issubdtype(array.dtype, np.floating):
        if array.size and (not np.isfinite(array).all() or np.any(array != np.floor(array))):
            raise ResearchError("open_time_ms must be whole milliseconds")
    try:
        opens = np.array(array, dtype=np.int64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ResearchError("open_time_ms must be candle open times in milliseconds") from exc
    return opens
