"""Chronological split grouping for shared multi-horizon rows."""

import numpy as np
import pandas as pd

from ml.swing_classifier.multi_horizon.dataset import expand_shared_rows


def test_shared_expansion_keeps_decision_bar_group_id():
    frame = pd.DataFrame(
        {
            "bar_index": [10, 20, 30],
            "confirm_bars": [2, 0, 8],
            "bars_since_swing": [1.0, 2.0, 3.0],
            "x": [0.0, 1.0, 2.0],
        }
    )
    mask_fit = np.array([True, True, False])
    expanded, _y, groups, _w = expand_shared_rows(
        frame,
        mask_fit,
        (3, 6),
        frame["confirm_bars"].to_numpy(),
        reference_horizon=9,
        median_duration=5.0,
        feature_names=("x",),
    )
    assert set(groups.tolist()) == {10, 20}
    assert len(groups) == 4
    # Each group contributes the same static features across horizons.
    assert expanded.loc[expanded["bar_index"] == 10, "x"].nunique() == 1