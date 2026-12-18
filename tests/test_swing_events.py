"""Swing prediction event detection and sampling."""

import numpy as np
import pandas as pd
import pytest

from ml.swing_events import (
    EVENT_E1,
    EVENT_E2,
    EVENT_E5,
    EVENT_E6,
    EventConfig,
    detect_events,
    event_column,
    sample_prediction_bars,
)


def _structure_frame(rows: list[dict]) -> pd.DataFrame:
    base = {
        "bars_since_swing": 1.0,
        "structure_bos": 0.0,
        "structure_choch": 0.0,
        "structure_side": 1.0,
        "structure_retracement": 0.0,
        "has_swing": 1.0,
        "last_relation": "HL",
        "ready": True,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def test_detect_swing_confirmation_on_zero_bars_since():
    frame = _structure_frame([{"bars_since_swing": 0.0}, {"bars_since_swing": 2.0}])
    out = detect_events(frame)
    assert out[event_column(EVENT_E1)].tolist() == [True, False]


def test_detect_retracement_crossing():
    frame = _structure_frame(
        [
            {"structure_retracement": 0.2},
            {"structure_retracement": 0.55},
        ]
    )
    out = detect_events(frame, EventConfig(retracement_threshold=0.5))
    assert out[event_column(EVENT_E5)].tolist() == [False, True]


def test_deduplicate_same_candle_prefers_confirmation():
    frame = _structure_frame(
        [
            {
                "bars_since_swing": 0.0,
                "structure_bos": 1.0,
            }
        ]
    )
    sampled = sample_prediction_bars(frame)
    assert sampled["predict_bar"].sum() == 1
    assert sampled["prediction_event"].iloc[0] == EVENT_E1
    assert EVENT_E2 in sampled["prediction_events"].iloc[0]


def test_periodic_refresh_after_quiet_run():
    config = EventConfig(max_refresh_bars=3, enabled=(EVENT_E1, EVENT_E6))
    frame = _structure_frame(
        [
            {"bars_since_swing": 2.0},
            {"bars_since_swing": 3.0},
            {"bars_since_swing": 4.0},
        ]
    )
    sampled = sample_prediction_bars(frame, config)
    assert sampled["predict_bar"].tolist() == [False, False, True]
    assert sampled["prediction_event"].iloc[2] == EVENT_E6


def test_require_ready_skips_bars():
    config = EventConfig(max_refresh_bars=2, enabled=(EVENT_E6,))
    frame = _structure_frame(
        [
            {"ready": False},
            {"ready": True},
            {"ready": True},
        ]
    )
    sampled = sample_prediction_bars(frame, config)
    assert sampled["predict_bar"].tolist() == [False, False, True]