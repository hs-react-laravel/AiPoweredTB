"""Market-regime and swing-maturity columns for the next-swing classifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CHART_REGIME_NAMES = (
    "bull_trending",
    "bear_trending",
    "low_volatility_range",
    "high_volatility_range",
)

REGIME_COLUMNS = tuple(f"p_{name}" for name in CHART_REGIME_NAMES)
_MATURITY_ROLL = 96

MATURITY_COLUMNS = (
    "swing_age_ratio",
    "leg_atr_roll_z",
    "trend_continuation_score",
    "retracement_x_leg",
    "exhaustion_score",
)

ENRICHED_COLUMNS = REGIME_COLUMNS + MATURITY_COLUMNS


def regime_matrix(
    candles: pd.DataFrame,
    regime_path: str | Path | None,
) -> np.ndarray:
    """Filtered chart-regime probabilities, one row per candle.

    When no detector is available, each row is uniform so inference stays finite.
    """

    count = len(candles)
    neutral = 1.0 / len(CHART_REGIME_NAMES)
    fallback = np.full((count, len(CHART_REGIME_NAMES)), neutral, dtype=np.float64)
    if regime_path is None:
        return fallback
    path = Path(regime_path)
    if not (path / "regime.json").is_file():
        return fallback
    try:
        from ml.regime_detector import RegimeDetector
    except ModuleNotFoundError:
        return fallback

    scored = RegimeDetector.load(path).predict(candles)
    aligned = scored.set_index("open_time_ms")
    order = candles["open_time_ms"].to_numpy(dtype=np.int64)
    matrix = np.full((count, len(REGIME_COLUMNS)), np.nan, dtype=np.float64)
    for slot, column in enumerate(REGIME_COLUMNS):
        if column not in aligned.columns:
            continue
        values = aligned[column].reindex(order).to_numpy(dtype=np.float64)
        matrix[:, slot] = values
    missing = ~np.isfinite(matrix).all(axis=1)
    if missing.any():
        matrix[missing] = neutral
    return matrix


def attach_regime_columns(frame: pd.DataFrame, matrix: np.ndarray) -> pd.DataFrame:
    """Add ``REGIME_COLUMNS`` aligned to ``frame`` row order."""

    if matrix.shape[0] != len(frame):
        raise ValueError("regime matrix rows must match the feature frame")
    if matrix.shape[1] != len(REGIME_COLUMNS):
        raise ValueError("regime matrix column count does not match REGIME_COLUMNS")
    out = frame.copy()
    for slot, name in enumerate(REGIME_COLUMNS):
        out[name] = matrix[:, slot]
    return out


def add_maturity_features(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Point-in-time swing maturity relative to the scale coverage horizon."""

    if horizon < 1:
        raise ValueError("horizon must be positive")
    out = frame.copy()
    bars = out["bars_since_swing"].to_numpy(dtype=np.float64)
    leg = out["leg_atr"].to_numpy(dtype=np.float64)
    side = out["structure_side"].to_numpy(dtype=np.float64)
    direction = out["last_direction"].to_numpy(dtype=np.float64)
    retracement = out["structure_retracement"].to_numpy(dtype=np.float64)
    has_swing = out["has_swing"].to_numpy(dtype=np.float64)

    out["swing_age_ratio"] = np.clip(bars / float(horizon), 0.0, 8.0)
    roll_mean = pd.Series(leg).rolling(_MATURITY_ROLL, min_periods=max(8, _MATURITY_ROLL // 4)).mean()
    roll_std = pd.Series(leg).rolling(_MATURITY_ROLL, min_periods=max(8, _MATURITY_ROLL // 4)).std(ddof=0)
    z = (leg - roll_mean.to_numpy(dtype=np.float64)) / np.maximum(roll_std.to_numpy(dtype=np.float64), 1e-6)
    z[~np.isfinite(z)] = 0.0
    out["leg_atr_roll_z"] = z
    out["trend_continuation_score"] = side * direction
    retracement_x_leg = retracement * leg
    retracement_x_leg[~np.isfinite(retracement_x_leg)] = 0.0
    out["retracement_x_leg"] = retracement_x_leg
    exhaustion = out["swing_age_ratio"].to_numpy(dtype=np.float64) * out["leg_atr_roll_z"].to_numpy(dtype=np.float64)
    exhaustion[has_swing < 0.5] = 0.0
    out["exhaustion_score"] = exhaustion
    return out