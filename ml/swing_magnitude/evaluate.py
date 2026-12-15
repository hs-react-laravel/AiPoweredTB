from __future__ import annotations

import numpy as np

from ml.structure_forecast.dataset import (
    QUANTILES,
    feature_matrix,
)


def pivot_groups(frame):
    bars = frame["pivot_bars"].to_numpy(dtype=float)

    return {
        "all": np.isfinite(bars),
        "existing": bars <= 0,
        "future": bars > 0,
        "future_4": bars >= 4,
        "future_16": bars >= 16,
        "future_32": bars >= 32,
    }


def evaluate_pivot_groups(
    model,
    frame,
    target,
    baseline,
    minimum_samples=30,
):
    result = {}

    for name, mask in pivot_groups(frame).items():
        subset = frame.loc[mask]

        if len(subset) < minimum_samples:
            result[name] = {
                "samples": int(len(subset)),
                "status": "insufficient_samples",
            }
            continue

        x = feature_matrix(subset)
        y = subset[target].to_numpy(dtype=float)

        metrics = model.evaluate(x, y, baseline)

        metrics["unique_events"] = int(
            subset["event_id"].nunique()
        )

        result[name] = metrics

    return result