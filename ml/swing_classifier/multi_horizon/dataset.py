"""Dataset helpers for multi-horizon training rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.swing_classifier.multi_horizon.labels import (
    attach_confirm_bars,
    build_horizon_target,
    observation_window_mask,
)


SHARED_HORIZON_FEATURE_COLUMNS = (
    "horizon_bars",
    "horizon_normalized",
    "horizon_vs_median_duration",
    "horizon_vs_active_leg_age",
)


def labeled_event_rows(
    labeled: pd.DataFrame,
    next_confirm: np.ndarray,
    next_type: np.ndarray,
    horizons: tuple[int, ...],
    series_length: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Attach ``confirm_bars`` and a boolean mask of rows with full observation through ``max(horizons)``."""

    frame = labeled.copy()
    bar = frame["bar_index"].to_numpy(dtype=np.int64)
    confirm_bars, _named = attach_confirm_bars(bar, next_confirm, next_type)
    frame["confirm_bars"] = confirm_bars
    max_horizon = max(int(value) for value in horizons)
    observe = observation_window_mask(bar, max_horizon, series_length)
    labeled_ok = frame["label"].astype(str).to_numpy(dtype=object) != ""
    valid = observe & labeled_ok
    return frame, valid


def horizon_features(
    horizon: int,
    *,
    reference_horizon: int,
    median_duration: float,
    active_leg_age: np.ndarray,
) -> pd.DataFrame:
    """Additional inputs for the shared horizon-conditioned classifier."""

    bars = np.full(active_leg_age.shape[0], float(horizon), dtype=np.float64)
    ref = max(float(reference_horizon), 1.0)
    median = max(float(median_duration), 1.0)
    return pd.DataFrame(
        {
            "horizon_bars": bars,
            "horizon_normalized": bars / ref,
            "horizon_vs_median_duration": bars / median,
            "horizon_vs_active_leg_age": bars / np.maximum(active_leg_age.astype(np.float64), 1.0),
        }
    )


def targets_for_horizons(confirm_bars: np.ndarray, horizons: tuple[int, ...]) -> dict[int, np.ndarray]:
    return {int(h): build_horizon_target(confirm_bars, h) for h in horizons}


def expand_shared_rows(
    frame: pd.DataFrame,
    mask: np.ndarray,
    horizons: tuple[int, ...],
    confirm_bars: np.ndarray,
    *,
    reference_horizon: int,
    median_duration: float,
    feature_names: tuple[str, ...],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Four correlated rows per decision point (experiment 1.1.6-B)."""

    subset = frame.loc[mask].reset_index(drop=True)
    bars = subset["confirm_bars"].to_numpy(dtype=np.int64)
    targets = targets_for_horizons(bars, horizons)
    leg_age = subset.get("bars_since_swing", pd.Series(np.ones(len(subset)))).to_numpy(dtype=np.float64)
    expanded_parts: list[pd.DataFrame] = []
    y_parts: list[np.ndarray] = []
    group_parts: list[np.ndarray] = []
    group_ids = subset["bar_index"].to_numpy(dtype=np.int64)
    weight = 1.0 / float(len(horizons))
    for horizon in horizons:
        horizon_cols = horizon_features(
            horizon,
            reference_horizon=reference_horizon,
            median_duration=median_duration,
            active_leg_age=leg_age,
        )
        block = pd.concat([subset.reset_index(drop=True), horizon_cols], axis=1)
        expanded_parts.append(block)
        y_parts.append(targets[int(horizon)])
        group_parts.append(group_ids)
    expanded = pd.concat(expanded_parts, ignore_index=True)
    y = np.concatenate(y_parts)
    groups = np.concatenate(group_parts)
    sample_weight = np.full(len(y), weight, dtype=np.float64)
    columns = tuple(feature_names) + SHARED_HORIZON_FEATURE_COLUMNS
    missing = [name for name in columns if name not in expanded.columns]
    if missing:
        raise ValueError(f"shared horizon dataset missing columns: {missing}")
    return expanded, y, groups, sample_weight