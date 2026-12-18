import numpy as np

from ml.swing_classifier.multi_horizon.distribution import (
    cumulative_at_horizons,
    enforce_monotonic,
    hazard_to_distribution,
    monotonic_violation_rate,
)


def test_enforce_monotonic_fixes_dip():
    horizons = np.array([3.0, 6.0, 9.0, 15.0])
    raw = np.array([0.30, 0.65, 0.52, 0.91])
    corrected = enforce_monotonic(horizons, raw)
    assert corrected[0] == 0.30
    assert corrected[-1] == 0.91
    assert corrected[2] >= corrected[1] - 1e-9
    assert monotonic_violation_rate(horizons, corrected) == 0.0


def test_hazard_to_distribution_cumulative_is_non_decreasing():
    hazard = np.array([0.1, 0.2, 0.05, 0.4])
    dist = hazard_to_distribution(hazard)
    cumulative = dist["cumulative"]
    assert np.all(cumulative[1:] + 1e-12 >= cumulative[:-1])
    assert np.isclose(cumulative[-1], 1.0 - dist["survival"][-1])


def test_cumulative_at_horizons():
    cumulative_steps = np.array([0.1, 0.25, 0.4, 0.55, 0.7])
    values = cumulative_at_horizons(cumulative_steps, np.array([2, 4, 9]))
    assert values.tolist() == [0.25, 0.55, 0.7]


def test_stack_per_row_event_by_horizon_shape():
    from ml.swing_classifier.multi_horizon.distribution import cumulative_at_horizons

    horizons = np.array([3, 6, 9])
    step_cumulative = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]] * 2)
    matrix = np.stack([cumulative_at_horizons(row, horizons) for row in step_cumulative], axis=0)
    assert matrix.shape == (2, 3)