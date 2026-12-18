"""Multi-scale structural context features."""

import numpy as np
import pandas as pd

from features.indicators import atr as wilder_atr
from features.spec import FeatureParams
from ml.swing_classifier.experiments import swing_params_for_experiment
from ml.swing_classifier.features_contract import classifier_feature_columns
from ml.swing_classifier.multi_scale_context import MULTI_SCALE_COLUMNS
from ml.swing_classifier.train import SwingParams, point_in_time, swing_clock, _structure_columns
from ml.swing_classifier.multi_scale_context import build_scale_runtimes


def _trending_candles(n: int) -> pd.DataFrame:
    step = 900_000
    opens = 1_700_000_000_000 + np.arange(n) * step
    close = 100.0 + np.sin(np.linspace(0, 8, n)) * 5.0 + np.arange(n) * 0.1
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.4
    low = np.minimum(open_, close) - 0.4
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


def test_build_runtimes_for_all_scales():
    candles = _trending_candles(180)
    atr_values = wilder_atr(
        candles["high"].to_numpy(),
        candles["low"].to_numpy(),
        candles["close"].to_numpy(),
        14,
    )
    runtimes = build_scale_runtimes(
        candles,
        atr_values,
        swing_clock_fn=swing_clock,
        structure_columns_fn=_structure_columns,
        active_development=True,
    )
    assert set(runtimes) == {"micro", "intermediate", "major"}
    assert len(runtimes["micro"].structure_side) == len(candles)


def test_point_in_time_attaches_multi_scale_columns():
    candles = _trending_candles(220)
    params = SwingParams(
        active_development=True,
        swing_history_features=True,
        multi_scale_context=True,
    )
    frame = point_in_time(candles, FeatureParams(norm_window=20, swing_left=1, swing_right=1), "micro", swing_params=params)
    for name in MULTI_SCALE_COLUMNS:
        assert name in frame.columns
        assert np.isfinite(frame[name].to_numpy(dtype=np.float64)[-1]) or name.startswith("distance")


def test_experiment_114_manifest():
    params, _ = swing_params_for_experiment("1.1.4")
    assert params.multi_scale_context is True
    assert "micro_major_agreement" in classifier_feature_columns(params)