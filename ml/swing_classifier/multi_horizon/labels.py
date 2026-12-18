"""Multi-horizon binary event labels from forward confirmation distance."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.calibrate import NAMED_RELATIONS


def build_horizon_target(confirm_bars: np.ndarray, horizon: int) -> np.ndarray:
    """``1`` when a named swing confirms within ``horizon`` bars, else ``0``."""

    bars = np.asarray(confirm_bars, dtype=np.int64)
    limit = int(horizon)
    if limit < 1:
        raise ValueError("horizon must be at least 1")
    return ((bars > 0) & (bars <= limit)).astype(np.int64)


def attach_confirm_bars(
    bar_index: np.ndarray,
    next_confirm: np.ndarray,
    next_type: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row confirmation distance and whether the next event is a named swing.

    Returns ``confirm_bars`` (0 when there is no named next swing) and ``named_next``.
    """

    bar = np.asarray(bar_index, dtype=np.int64)
    confirm_at_bar = np.asarray(next_confirm, dtype=np.int64)[bar]
    ntype = np.asarray(next_type, dtype=object)[bar]
    has = confirm_at_bar >= 0
    distance = np.zeros(bar.shape[0], dtype=np.int64)
    distance[has] = confirm_at_bar[has] - bar[has]
    named = has & np.isin(ntype, list(NAMED_RELATIONS))
    confirm_bars = np.zeros(bar.shape[0], dtype=np.int64)
    confirm_bars[named] = distance[named]
    return confirm_bars, named


def observation_window_mask(bar_index: np.ndarray, max_horizon: int, series_length: int) -> np.ndarray:
    """Rows whose full ``max_horizon`` forward window lies inside the series."""

    bar = np.asarray(bar_index, dtype=np.int64)
    limit = int(max_horizon)
    return (bar + limit) < int(series_length)


def survival_observations(
    confirm_bars: np.ndarray,
    max_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Discrete-time survival labels: duration and event indicator."""

    bars = np.asarray(confirm_bars, dtype=np.int64)
    horizon = int(max_horizon)
    event = ((bars > 0) & (bars <= horizon)).astype(np.int8)
    duration = np.where(event.astype(bool), bars, horizon).astype(np.int64)
    return duration, event