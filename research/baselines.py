"""Simple position rules for the same bars a model is scored on.

Buy and hold is always long. Flat is always out. Momentum takes the sign of
the close change over ``lookback`` bars ending at the decision bar. Mean
reversion takes the opposite sign. A bar without ``lookback`` closes of
history stays flat. The signal uses closes at and before the decision bar.
The forward return is the later move the caller already aligned to that bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.costs import CostModel
from research.errors import ResearchError, require_int
from research.metrics import evaluate

RULES = ("buy_and_hold", "flat", "momentum", "mean_reversion")

COLUMNS = (
    "name",
    "bars",
    "hit_rate",
    "win_rate",
    "mean_net",
    "mean_gross",
    "total_return",
    "sharpe",
    "annualized",
    "max_drawdown",
    "profit_factor",
    "expectancy",
    "turnover",
    "cost_drag",
    "funding_applied",
)


def baseline_positions(close: np.ndarray, indices: np.ndarray, lookback: int = 1) -> dict[str, np.ndarray]:
    """Positions of each simple rule, aligned to ``indices``."""

    prices = _close(close)
    bars = _indices(indices, prices.size)
    window = require_int("lookback", lookback, minimum=1)
    momentum = _momentum(prices, bars, window)
    count = bars.size
    return {
        "buy_and_hold": np.ones(count, dtype=np.float64),
        "flat": np.zeros(count, dtype=np.float64),
        "momentum": momentum,
        "mean_reversion": -momentum,
    }


def compare_baselines(
    model: str,
    positions: np.ndarray,
    forward_returns: np.ndarray,
    close: np.ndarray,
    indices: np.ndarray,
    costs: CostModel,
    *,
    lookback: int = 1,
    prior_position: float = 0.0,
    flatten: bool = True,
    open_time_ms: np.ndarray | None = None,
    bar_ms: int | None = None,
    bars_per_year: int | None = None,
) -> pd.DataFrame:
    """Score ``model`` and the simple rules on one shared block."""

    if not isinstance(model, str) or not model.strip():
        raise ResearchError("model name must be a non-empty string")
    if model in RULES:
        raise ResearchError("model name must differ from the simple rules")
    signal = np.asarray(positions, dtype=np.float64)
    book = baseline_positions(close, indices, lookback)
    if signal.ndim != 1 or signal.shape != book["flat"].shape:
        raise ResearchError("model positions must align with the evaluation bars")
    if signal.size and not np.isfinite(signal).all():
        raise ResearchError("model positions must be finite")
    ordered = {model: signal, **book}
    rows = []
    for name, held in ordered.items():
        stats = evaluate(
            held,
            forward_returns,
            costs,
            prior_position=prior_position,
            flatten=flatten,
            open_time_ms=open_time_ms,
            bar_ms=bar_ms,
            bars_per_year=bars_per_year,
        )
        rows.append({"name": name, **stats})
    return pd.DataFrame(rows, columns=list(COLUMNS))


def _momentum(close: np.ndarray, indices: np.ndarray, lookback: int) -> np.ndarray:
    positions = np.zeros(indices.shape, dtype=np.float64)
    ready = indices >= lookback
    if not ready.any():
        return positions
    chosen = indices[ready]
    delta = close[chosen] - close[chosen - lookback]
    if not np.isfinite(delta).all():
        raise ResearchError("momentum needs a finite close on the lookback window")
    positions[ready] = np.sign(delta)
    return positions


def _close(close: np.ndarray) -> np.ndarray:
    prices = np.asarray(close, dtype=np.float64)
    if prices.ndim != 1 or prices.size == 0:
        raise ResearchError("close must be one price series")
    if not np.isfinite(prices).all():
        raise ResearchError("close must be finite")
    return prices


def _indices(indices: np.ndarray, n_prices: int) -> np.ndarray:
    array = np.asarray(indices)
    if array.ndim != 1 or array.dtype == np.bool_ or array.size == 0:
        raise ResearchError("indices must be one non-empty series of bars")
    try:
        bars = np.array(array, dtype=np.int64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ResearchError("indices must be one series of bars") from exc
    if np.any(bars < 0) or np.any(bars >= n_prices):
        raise ResearchError("indices must lie inside the close series")
    if bars.size > 1 and np.any(np.diff(bars) <= 0):
        raise ResearchError("indices must be strictly increasing")
    return bars
