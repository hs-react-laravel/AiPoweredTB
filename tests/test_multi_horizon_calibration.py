import numpy as np

from ml.swing_classifier.multi_horizon.calibrate import apply_horizon_isotonic
from ml.swing_classifier.multi_horizon.distribution import monotonic_violation_rate


def test_batch_isotonic_correction_per_row():
    horizons = np.array([3.0, 6.0, 9.0])
    raw = np.array(
        [
            [0.2, 0.5, 0.4],
            [0.1, 0.15, 0.8],
        ]
    )
    corrected = apply_horizon_isotonic(horizons, raw, per_row=True)
    assert corrected.shape == raw.shape
    assert monotonic_violation_rate(horizons, corrected) == 0.0