"""Active swing development features."""

import numpy as np
import pandas as pd

from structure.active_development import ACTIVE_DEVELOPMENT_COLUMNS, active_development_columns
from structure.directional_change import DirectionalChange
from features.indicators import atr as wilder_atr


def _trending_candles(n: int, *, up: bool) -> pd.DataFrame:
    step = 900_000
    opens = 1_700_000_000_000 + np.arange(n) * step
    close = 100.0 + np.arange(n) * (0.5 if up else -0.5)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.2
    low = np.minimum(open_, close) - 0.2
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


def test_active_leg_grows_on_uptrend():
    candles = _trending_candles(80, up=True)
    ranges = wilder_atr(
        candles["high"].to_numpy(),
        candles["low"].to_numpy(),
        candles["close"].to_numpy(),
        14,
    )
    features = active_development_columns(
        candles["high"].to_numpy(),
        candles["low"].to_numpy(),
        candles["close"].to_numpy(),
        ranges,
        atr_multiple=1.0,
    )
    tail = features["active_leg_atr"][-10:]
    assert tail[-1] > tail[0]
    assert features["active_leg_age"][-1] > features["active_leg_age"][10]


def test_features_align_with_directional_change_scale():
    candles = _trending_candles(120, up=False)
    ranges = wilder_atr(
        candles["high"].to_numpy(),
        candles["low"].to_numpy(),
        candles["close"].to_numpy(),
        14,
    )
    dc = DirectionalChange(1.0, "micro")
    swings = dc.detect(candles, ranges)
    assert swings
    features = active_development_columns(
        candles["high"].to_numpy(),
        candles["low"].to_numpy(),
        candles["close"].to_numpy(),
        ranges,
        atr_multiple=1.0,
    )
    assert len(features[ACTIVE_DEVELOPMENT_COLUMNS[0]]) == len(candles)
    assert np.isfinite(features["confirmation_progress"]).all()


def test_point_in_time_includes_active_columns():
    from features.spec import FeatureParams
    from ml.swing_classifier.train import point_in_time
    from ml.swing_classifier.predict import FEATURE_COLUMNS

    candles = _trending_candles(200, up=True)
    frame = point_in_time(candles, FeatureParams(norm_window=20, swing_left=1, swing_right=1), "micro")
    for name in (
        "active_leg_atr",
        "same_side_breakout",
        "confirmation_progress",
    ):
        assert name in frame.columns
        assert name in FEATURE_COLUMNS