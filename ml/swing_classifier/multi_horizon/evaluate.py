"""Evaluation metrics for multi-horizon event models."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.hierarchical_evaluate import _binary_metrics
from ml.swing_classifier.multi_horizon.distribution import monotonic_violation_rate


def evaluate_horizon_probabilities(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    horizons: np.ndarray | None = None,
    raw_probabilities: np.ndarray | None = None,
) -> dict:
    """Binary event metrics at one horizon, plus monotonic diagnostics when given a curve."""

    metrics = dict(_binary_metrics(y_true, y_prob))
    metrics["brier"] = float(np.mean((y_prob - y_true) ** 2))
    if horizons is not None and raw_probabilities is not None:
        metrics["monotonic_violation_rate_raw"] = monotonic_violation_rate(horizons, raw_probabilities)
        metrics["monotonic_violation_rate_corrected"] = monotonic_violation_rate(horizons, y_prob)
    return metrics


def evaluate_horizon_grid(
    horizons: tuple[int, ...],
    y_true_by_horizon: dict[int, np.ndarray],
    y_prob_by_horizon: dict[int, np.ndarray],
    *,
    raw_prob_by_horizon: dict[int, np.ndarray] | None = None,
) -> list[dict]:
    """One metrics dict per horizon for experiment comparison tables."""

    axis = np.asarray(horizons, dtype=float)
    rows: list[dict] = []
    for horizon in horizons:
        actual = y_true_by_horizon[horizon]
        prob = y_prob_by_horizon[horizon]
        raw = raw_prob_by_horizon.get(horizon) if raw_prob_by_horizon else None
        row = evaluate_horizon_probabilities(
            actual,
            prob,
            horizons=axis if raw is not None else None,
            raw_probabilities=np.asarray([raw_prob_by_horizon[h] for h in horizons]) if raw is not None else None,
        )
        row["horizon"] = int(horizon)
        rows.append(row)
    return rows