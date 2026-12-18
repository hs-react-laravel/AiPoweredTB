"""Probability calibration helpers for multi-horizon event heads."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.multi_horizon.distribution import enforce_monotonic, enforce_monotonic_batch


def apply_horizon_isotonic(
    horizons: np.ndarray,
    raw_probabilities: np.ndarray,
    *,
    per_row: bool = True,
) -> np.ndarray:
    """Return monotonic cumulative probabilities for one vector or a batch."""

    raw = np.clip(np.asarray(raw_probabilities, dtype=np.float64), 0.0, 1.0)
    if not per_row or raw.ndim == 1:
        return enforce_monotonic(horizons, raw)
    return enforce_monotonic_batch(horizons, raw)