"""Historical swing sequence features for the classifier."""

import numpy as np
import pandas as pd
import pytest

from features.indicators import atr as wilder_atr
from features.spec import FeatureParams
from ml.swing_classifier.features_contract import classifier_feature_columns
from ml.swing_classifier.swing_history import SWING_HISTORY_COLUMNS, swing_history_from_swings
from ml.swing_classifier.train import SwingParams, point_in_time
from structure.directional_change import DirectionalChange


def _trending_candles(n: int, *, up: bool) -> pd.DataFrame:
    step = 900_000
    opens = 1_700_000_000_000 + np.arange(n) * step
    close = 100.0 + np.arange(n) * (0.6 if up else -0.6)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.3
    low = np.minimum(open_, close) - 0.3
    return pd.DataFrame(
        {
            "open_time_ms": opens,
            "available_at_ms": opens + step,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": 1.0,
        }
    )


def test_history_columns_align_to_bars():
    candles = _trending_candles(150, up=True)
    atr_values = wilder_atr(
        candles["high"].to_numpy(),
        candles["low"].to_numpy(),
        candles["close"].to_numpy(),
        14,
    )
    swings = DirectionalChange(1.0, "micro").detect(candles, atr_values)
    assert swings
    history = swing_history_from_swings(len(candles), swings, atr_values)
    assert len(history[SWING_HISTORY_COLUMNS[0]]) == len(candles)
    tail = history["hh_ratio_10"][-1]
    assert np.isfinite(tail)


def test_relation_lags_encode_named_swings():
    candles = _trending_candles(200, up=False)
    atr_values = wilder_atr(
        candles["high"].to_numpy(),
        candles["low"].to_numpy(),
        candles["close"].to_numpy(),
        14,
    )
    swings = DirectionalChange(1.0, "micro").detect(candles, atr_values)
    history = swing_history_from_swings(len(candles), swings, atr_values)
    last_lag2 = history["swing_relation_lag_2"][-1]
    assert last_lag2 >= 0.0


def test_point_in_time_includes_history_when_enabled():
    candles = _trending_candles(220, up=True)
    params = SwingParams(swing_history_features=True)
    frame = point_in_time(
        candles,
        FeatureParams(norm_window=20, swing_left=1, swing_right=1),
        "micro",
        swing_params=params,
    )
    for name in SWING_HISTORY_COLUMNS:
        assert name in frame.columns
    assert all(name in classifier_feature_columns(params) for name in SWING_HISTORY_COLUMNS)


def test_experiment_113_resolves():
    from ml.swing_classifier.experiments import swing_params_for_experiment

    params, _days = swing_params_for_experiment("1.1.3")
    assert params.swing_history_features is True
    assert "swing_relation_lag_2" in classifier_feature_columns(params)