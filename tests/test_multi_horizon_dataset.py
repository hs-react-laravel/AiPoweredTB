import numpy as np
import pandas as pd

from ml.swing_classifier.multi_horizon.dataset import expand_shared_rows, targets_for_horizons


def test_expand_shared_rows_replicates_each_decision_point():
    frame = pd.DataFrame(
        {
            "bar_index": [100, 200],
            "confirm_bars": [5, 0],
            "bars_since_swing": [2.0, 3.0],
            "feat": [1.0, 2.0],
        }
    )
    mask = np.array([True, True])
    expanded, y, groups, weights = expand_shared_rows(
        frame,
        mask,
        (3, 6),
        frame["confirm_bars"].to_numpy(),
        reference_horizon=9,
        median_duration=6.0,
        feature_names=("feat",),
    )
    assert len(expanded) == 4
    assert groups.tolist() == [100, 200, 100, 200]
    assert np.allclose(weights, 0.5)
    assert y.tolist() == [0, 0, 1, 0]


def test_targets_for_horizons():
    confirm = np.array([7], dtype=np.int64)
    targets = targets_for_horizons(confirm, (3, 6, 9))
    assert targets[3][0] == 0
    assert targets[6][0] == 0
    assert targets[9][0] == 1