import numpy as np

from ml.swing_classifier.multi_horizon.labels import (
    attach_confirm_bars,
    build_horizon_target,
    observation_window_mask,
    survival_observations,
)


def test_build_horizon_target_matches_confirm_bars():
    confirm = np.array([0, 7, 0, 12], dtype=np.int64)
    assert build_horizon_target(confirm, 3).tolist() == [0, 0, 0, 0]
    assert build_horizon_target(confirm, 6).tolist() == [0, 0, 0, 0]
    assert build_horizon_target(confirm, 9).tolist() == [0, 1, 0, 0]
    assert build_horizon_target(confirm, 15).tolist() == [0, 1, 0, 1]


def test_attach_confirm_bars_indexes_by_bar_position():
    next_confirm = np.arange(40, dtype=np.int64) + 10
    next_type = np.array(["HH"] * 40, dtype=object)
    next_type[15] = "no_swing"
    bar_index = np.array([0, 5, 15, 25], dtype=np.int64)
    confirm_bars, named = attach_confirm_bars(bar_index, next_confirm, next_type)
    assert confirm_bars.tolist() == [10, 10, 0, 10]
    assert named.tolist() == [True, True, False, True]


def test_observation_window_drops_tail_rows():
    bar = np.arange(10, dtype=np.int64)
    mask = observation_window_mask(bar, 4, series_length=10)
    assert mask.tolist() == [True] * 6 + [False] * 4


def test_survival_observations_censor_at_horizon():
    duration, event = survival_observations(np.array([0, 5, 9]), max_horizon=8)
    assert duration.tolist() == [8, 5, 8]
    assert event.tolist() == [0, 1, 0]