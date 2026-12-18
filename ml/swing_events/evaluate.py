"""Summaries for event detection and prediction sampling."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from ml.swing_events.config import EVENT_E6, EVENT_LABELS, EVENT_NAMES, EventConfig, DEFAULT_CONFIG
from ml.swing_events.detector import event_column
from ml.swing_events.sampler import sample_prediction_bars


def event_counts(frame: pd.DataFrame, config: EventConfig | None = None) -> dict[str, int]:
    """Raw event firings before deduplication (E6 excluded)."""

    config = config or DEFAULT_CONFIG
    counts: dict[str, int] = {}
    for event_id in EVENT_NAMES:
        if event_id == EVENT_E6:
            continue
        column = event_column(event_id)
        if column not in frame.columns:
            counts[event_id] = 0
            continue
        counts[event_id] = int(frame[column].fillna(False).astype(bool).sum())
    return counts


def summarize_sampling(
    frame: pd.DataFrame,
    config: EventConfig | None = None,
) -> dict[str, object]:
    """Build a report from a structure feature frame for one scale."""

    config = config or DEFAULT_CONFIG
    sampled = sample_prediction_bars(frame, config)
    mask = sampled["predict_bar"].to_numpy(dtype=bool)
    primary = sampled.loc[mask, "prediction_event"].to_numpy(dtype=object)
    primary_counter = Counter(primary)
    indices = np.flatnonzero(mask)
    if indices.size > 1:
        median_spacing = float(np.median(np.diff(indices)))
    else:
        median_spacing = None

    multi = 0
    if mask.any():
        tags = sampled.loc[mask, "prediction_events"].to_numpy(dtype=object)
        multi = int(sum(1 for tag in tags if tag and "," in str(tag)))

    return {
        "bars": len(sampled),
        "prediction_bars": int(mask.sum()),
        "prediction_rate": float(mask.mean()) if len(sampled) else 0.0,
        "raw_event_counts": event_counts(sampled, config),
        "primary_event_counts": {
            event_id: int(primary_counter.get(event_id, 0)) for event_id in EVENT_NAMES
        },
        "primary_event_labels": {
            EVENT_LABELS[event_id]: int(primary_counter.get(event_id, 0)) for event_id in EVENT_NAMES
        },
        "multi_event_bars": multi,
        "median_spacing_bars": median_spacing,
        "refresh_only_predictions": int(sampled.loc[mask, "prediction_refresh_only"].sum()) if mask.any() else 0,
        "config": {
            "retracement_threshold": config.retracement_threshold,
            "max_refresh_bars": config.max_refresh_bars,
            "require_ready": config.require_ready,
            "enabled": list(config.enabled),
        },
    }