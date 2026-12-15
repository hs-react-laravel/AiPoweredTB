"""Scores for a position series after transaction costs.

Hit rate is the share of bars where the position and the forward return
have the same sign, among bars where both are non-zero. Win rate and
expectancy use the net return. Expectancy is ``win_rate * avg_win +
loss_rate * avg_loss``. Breakeven bars stay in the count and in neither
average. With no losses the loss term is zero.

Sharpe uses the sample standard deviation. With fewer than two bars it is
undefined. A zero deviation is zero when the mean is zero, and infinite
otherwise. ``bars_per_year`` scales the per-bar Sharpe by the square root
of that count. Max drawdown is the deepest decline of compounded equity
from a starting wealth of 1.
"""

from __future__ import annotations

import math

import numpy as np

from backtest.costs import CostModel
from research.cost_model import apply_costs
from research.errors import ResearchError, require_int


def evaluate(
    positions: np.ndarray,
    forward_returns: np.ndarray,
    costs: CostModel,
    *,
    prior_position: float = 0.0,
    flatten: bool = True,
    open_time_ms: np.ndarray | None = None,
    bar_ms: int | None = None,
    bars_per_year: int | None = None,
) -> dict:
    """Score one position series on one block of forward returns."""

    path = apply_costs(
        positions,
        forward_returns,
        costs,
        prior_position=prior_position,
        flatten=flatten,
        open_time_ms=open_time_ms,
        bar_ms=bar_ms,
    )
    annualize = None if bars_per_year is None else require_int("bars_per_year", bars_per_year, minimum=1)
    net = path.net
    position = np.asarray(positions, dtype=np.float64)
    forward = np.asarray(forward_returns, dtype=np.float64)
    wins = net[net > 0]
    losses = net[net < 0]
    count = int(net.size)
    win_rate = wins.size / count
    loss_rate = losses.size / count
    avg_win = float(wins.mean()) if wins.size else 0.0
    avg_loss = float(losses.mean()) if losses.size else 0.0
    return {
        "bars": count,
        "hit_rate": hit_rate(position, forward),
        "win_rate": win_rate,
        "mean_net": float(net.mean()),
        "mean_gross": float(path.gross.mean()),
        "total_return": total_return(net),
        "sharpe": sharpe_ratio(net, annualize),
        "annualized": annualize is not None,
        "max_drawdown": max_drawdown(net),
        "profit_factor": profit_factor(net),
        "expectancy": win_rate * avg_win + loss_rate * avg_loss,
        "turnover": float(np.sum(path.traded)),
        "cost_drag": float(np.sum(path.trading) + np.sum(path.funding)),
        "funding_applied": path.funding_applied,
    }


def hit_rate(positions: np.ndarray, forward_returns: np.ndarray) -> float:
    position = np.asarray(positions, dtype=np.float64)
    forward = np.asarray(forward_returns, dtype=np.float64)
    if position.shape != forward.shape or position.ndim != 1:
        raise ResearchError("positions and forward_returns must be the same series")
    active = (position != 0) & (forward != 0)
    if not active.any():
        return float("nan")
    return float(np.mean(np.sign(position[active]) == np.sign(forward[active])))


def sharpe_ratio(returns: np.ndarray, bars_per_year: int | None = None) -> float:
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 1:
        raise ResearchError("returns must be one series")
    if values.size < 2:
        return float("nan")
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    if std == 0.0:
        if mean == 0.0:
            return 0.0
        return math.inf if mean > 0 else -math.inf
    scale = 1.0 if bars_per_year is None else math.sqrt(bars_per_year)
    return mean / std * scale


def max_drawdown(returns: np.ndarray) -> float:
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ResearchError("returns must cover at least one bar")
    equity = np.cumprod(1.0 + values)
    curve = np.concatenate((np.array([1.0]), equity))
    peak = np.maximum.accumulate(curve)
    return float(np.min(curve / peak - 1.0))


def total_return(returns: np.ndarray) -> float:
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ResearchError("returns must cover at least one bar")
    return float(np.prod(1.0 + values) - 1.0)


def profit_factor(returns: np.ndarray) -> float:
    values = np.asarray(returns, dtype=np.float64)
    gains = float(values[values > 0].sum()) if values.size else 0.0
    losses = float(values[values < 0].sum()) if values.size else 0.0
    if losses == 0.0:
        if gains > 0.0:
            return math.inf
        return float("nan")
    return gains / abs(losses)
