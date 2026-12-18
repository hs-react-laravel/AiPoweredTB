"""Regime, maturity, and hierarchical swing-probability helpers."""

import numpy as np
import pytest

from ml.swing_classifier.calibrate import CLASS_INDEX
from ml.swing_classifier.features import add_maturity_features
from ml.swing_classifier.hierarchical import combine_hierarchical


def test_combine_hierarchical_respects_direction():
    event = np.array([[0.2, 0.8]])
    shape = np.array([[0.3, 0.7]])
    after_high = combine_hierarchical(event, shape, np.array([1.0]))
    assert after_high[0, CLASS_INDEX["no_swing"]] == pytest.approx(0.2)
    assert after_high[0, CLASS_INDEX["LL"]] == pytest.approx(0.8 * 0.7)
    assert after_high[0, CLASS_INDEX["HL"]] == pytest.approx(0.8 * 0.3)
    assert after_high[0, CLASS_INDEX["HH"]] == pytest.approx(0.0)

    after_low = combine_hierarchical(event, shape, np.array([-1.0]))
    assert after_low[0, CLASS_INDEX["HH"]] == pytest.approx(0.8 * 0.7)
    assert after_low[0, CLASS_INDEX["LH"]] == pytest.approx(0.8 * 0.3)


def test_maturity_features_use_horizon():
    frame = add_maturity_features(
        _frame_with_structure(bars_since=18.0, leg_atr=2.0),
        horizon=9,
    )
    assert frame["swing_age_ratio"].iloc[0] == pytest.approx(2.0)


def _frame_with_structure(bars_since: float, leg_atr: float) -> "pd.DataFrame":
    import pandas as pd

    return pd.DataFrame(
        {
            "bars_since_swing": [bars_since],
            "leg_atr": [leg_atr],
            "structure_side": [1.0],
            "last_direction": [1.0],
            "structure_retracement": [0.4],
            "has_swing": [1.0],
        }
    )