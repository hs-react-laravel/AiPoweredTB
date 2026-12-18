"""Select at most one prediction bar per candle per swing scale."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.swing_events.config import (
    EVENT_E6,
    EVENT_NAMES,
    EVENT_PRIORITY,
    EventConfig,
    DEFAULT_CONFIG,
)
from ml.swing_events.detector import detect_events, event_column, fired_event_ids, primary_event_id


def attach_prediction_sampling(
    frame: pd.DataFrame,
    config: EventConfig | None,
) -> pd.DataFrame:
    """Apply E1–E6 sampling, or mark every ``ready`` row when ``config`` is None."""

    if config is None:
        out = frame.copy()
        ready = out["ready"].fillna(False).to_numpy(dtype=bool) if "ready" in out.columns else np.ones(len(out), dtype=bool)
        out["predict_bar"] = ready
        out["prediction_event"] = ""
        out["prediction_events"] = ""
        out["prediction_refresh_only"] = False
        return out
    return sample_prediction_bars(frame, config)


def sample_prediction_bars(
    frame: pd.DataFrame,
    config: EventConfig | None = None,
) -> pd.DataFrame:
    """Detect events, apply E6 refresh, and deduplicate to one row per triggering bar."""

    config = config or DEFAULT_CONFIG
    enriched = detect_events(frame, config)
    count = len(enriched)
    predict = np.zeros(count, dtype=bool)
    primary = np.array([""] * count, dtype=object)
    all_tags = np.array([""] * count, dtype=object)
    refresh_only = np.zeros(count, dtype=bool)

    bars_since_sample = 0
    ready = enriched["ready"].to_numpy(dtype=bool) if config.require_ready and "ready" in enriched.columns else np.ones(count, dtype=bool)

    for index in range(count):
        if not ready[index]:
            continue

        row = enriched.iloc[index]
        fired = list(fired_event_ids(row, config))
        bars_since_sample += 1
        if config.is_enabled(EVENT_E6) and bars_since_sample >= config.max_refresh_bars:
            if EVENT_E6 not in fired:
                fired.append(EVENT_E6)

        if not fired:
            continue

        winner = primary_event_id(tuple(fired))
        if winner is None:
            continue

        predict[index] = True
        primary[index] = winner
        ordered = sorted(fired, key=lambda event_id: EVENT_PRIORITY[event_id])
        all_tags[index] = ",".join(ordered)
        refresh_only[index] = winner == EVENT_E6 and len(ordered) == 1
        bars_since_sample = 0

    out = enriched.copy()
    out["predict_bar"] = predict
    out["prediction_event"] = primary
    out["prediction_events"] = all_tags
    out["prediction_refresh_only"] = refresh_only
    return out


def prediction_sample_mask(frame: pd.DataFrame) -> np.ndarray:
    """True for rows selected for prediction; all rows when sampling is disabled."""

    count = len(frame)
    if "predict_bar" not in frame.columns:
        return np.ones(count, dtype=bool)
    return frame["predict_bar"].fillna(False).to_numpy(dtype=bool)


def prediction_mask(frame: pd.DataFrame) -> np.ndarray:
    if "predict_bar" not in frame.columns:
        raise ValueError("frame has not been sampled; call sample_prediction_bars first")
    return frame["predict_bar"].to_numpy(dtype=bool)


def attach_event_flags(frame: pd.DataFrame, config: EventConfig | None = None) -> pd.DataFrame:
    """Detect events only, without sampling or deduplication."""

    return detect_events(frame, config)