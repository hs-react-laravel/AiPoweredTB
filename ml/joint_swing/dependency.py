"""Magnitude-duration dependency fit on OOF event rows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def fit_magnitude_duration_dependency(
    frame: pd.DataFrame,
    *,
    exclude_partitions: tuple[str, ...] = ("test",),
) -> dict:
    subset = frame
    if "partition" in frame.columns and exclude_partitions:
        subset = frame.loc[~frame["partition"].isin(exclude_partitions)]

    events = subset.loc[
        subset["realized_family"].isin(("HIGH", "LOW"))
        & np.isfinite(subset["realized_pivot_bars"])
    ].copy()
    if len(events) < 30:
        return {
            "supported": False,
            "reason": "insufficient_event_rows",
            "samples": int(len(events)),
        }

    magnitude = []
    duration = []
    for _, row in events.iterrows():
        if row["realized_family"] == "HIGH":
            mag = row["pred_delta_q50_high"]
        else:
            mag = abs(row["pred_delta_q50_low"])
        magnitude.append(float(mag))
        duration.append(float(row["realized_pivot_bars"]))

    x = np.asarray(magnitude, dtype=float)
    y = np.asarray(duration, dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return {"supported": False, "reason": "nonfinite_values"}

    slope, intercept = np.polyfit(x, y, deg=1)
    correlation = float(np.corrcoef(x, y)[0, 1])
    return {
        "supported": True,
        "samples": int(len(events)),
        "linear_slope": float(slope),
        "linear_intercept": float(intercept),
        "correlation": correlation,
    }


def adjust_duration_quantiles(
    pivot_quantiles: dict[str, float],
    *,
    magnitude_atr: float,
    dependency: dict,
) -> dict[str, float]:
    if not dependency.get("supported"):
        return pivot_quantiles
    expected = (
        dependency["linear_slope"] * magnitude_atr
        + dependency["linear_intercept"]
    )
    current = pivot_quantiles.get("q50", expected)
    shift = expected - current
    return {
        key: float(value + shift)
        for key, value in pivot_quantiles.items()
    }


def save_dependency(model: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


def load_dependency(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))