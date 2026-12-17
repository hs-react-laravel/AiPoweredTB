
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.swing_duration.dataset import (
    attach_duration_targets,
    duration_masks,
    event_balanced_weights,
)


@pytest.fixture
def sample_frame():

    return pd.DataFrame({
        "bar_index": [10, 11, 12, 17, 20],

        "ready": [
            True, True, True, True, True
        ],

        "event": [1, 1, 0, 0, 0],

        "event_id": [
            18, 18, -1, -1, -1
        ],

        "event_direction": [
            1, 1, np.nan, np.nan, np.nan
        ],

        "pivot_bars": [
            5, -2, np.nan, np.nan, np.nan
        ],

        "confirm_bars": [
            8, 7, np.nan, np.nan, np.nan
        ],

        "observed_bars": [
            8, 7, 9, 3, 0
        ],

        "label_end": [
            18, 18, 21, 20, 20
        ],

        "pivot_is_future": [
            True, False, False, False, False
        ],

        "pivot_is_existing": [
            False, True, False, False, False
        ],
    })


def test_future_pivot_duration(sample_frame):

    result = attach_duration_targets(
        sample_frame, horizon=9
    )

    assert result.loc[
        0, "target_pivot_duration"
    ] == 5

    assert bool(result.loc[
        0, "pivot_duration_ready"
    ])


def test_existing_pivot_excluded(sample_frame):

    result = attach_duration_targets(
        sample_frame, horizon=9
    )

    assert np.isnan(result.loc[
        1, "target_pivot_duration"
    ])

    assert not bool(result.loc[
        1, "pivot_duration_ready"
    ])


def test_confirmation_duration(sample_frame):

    result = attach_duration_targets(
        sample_frame, horizon=9
    )

    assert result.loc[
        0, "target_confirm_duration"
    ] == 8

    assert result.loc[
        1, "target_confirm_duration"
    ] == 7

    assert result[
        "confirm_duration_ready"
    ].sum() == 2


def test_horizon_censoring(sample_frame):

    result = attach_duration_targets(
        sample_frame, horizon=9
    )

    assert result.loc[
        2, "survival_duration"
    ] == 9

    assert result.loc[
        2, "survival_event"
    ] == 0

    assert bool(result.loc[
        2, "is_horizon_censored"
    ])

    assert bool(result.loc[
        2, "horizon_outcome_known"
    ])


def test_tail_censoring(sample_frame):

    result = attach_duration_targets(
        sample_frame, horizon=9
    )

    assert result.loc[
        3, "survival_duration"
    ] == 3

    assert bool(result.loc[
        3, "is_tail_censored"
    ])

    assert not bool(result.loc[
        3, "horizon_outcome_known"
    ])


def test_zero_followup_excluded(sample_frame):

    result = attach_duration_targets(
        sample_frame, horizon=9
    )

    assert not bool(result.loc[
        4, "survival_ready"
    ])


def test_invalid_confirmation(sample_frame):

    sample_frame.loc[
        0, "confirm_bars"
    ] = 0

    with pytest.raises(
        ValueError,
        match="Invalid event duration"
    ):
        attach_duration_targets(
            sample_frame, horizon=9
        )


def test_invalid_pivot_order(sample_frame):

    sample_frame.loc[
        0, "pivot_bars"
    ] = 9

    with pytest.raises(
        ValueError,
        match="Invalid event duration"
    ):
        attach_duration_targets(
            sample_frame, horizon=9
        )


def test_invalid_observation_duration(sample_frame):

    sample_frame.loc[
        2, "observed_bars"
    ] = 10

    with pytest.raises(
        ValueError,
        match="Invalid observed_bars"
    ):
        attach_duration_targets(
            sample_frame, horizon=9
        )


def test_invalid_label_end(sample_frame):

    sample_frame.loc[
        0, "label_end"
    ] = 19

    with pytest.raises(
        ValueError,
        match="Invalid label_end"
    ):
        attach_duration_targets(
            sample_frame, horizon=9
        )


def test_event_balanced_weights():

    frame = pd.DataFrame({
        "event": [1, 1, 1, 1],
        "event_id": [100, 100, 100, 200],
    })

    weights = event_balanced_weights(frame)

    assert weights.mean() == pytest.approx(1.0)

    assert weights[:3].sum() == pytest.approx(
        weights[3]
    )


def test_censored_event_weights_rejected():

    frame = pd.DataFrame({
        "event": [1, 0],
        "event_id": [100, -1],
    })

    with pytest.raises(ValueError):
        event_balanced_weights(frame)


def test_duration_split_purging():

    n = 100
    bars = np.arange(n)
    observed = np.minimum(9, n - 1 - bars)

    frame = pd.DataFrame({
        "bar_index": bars,
        "ready": True,
        "event": 0,
        "event_id": -1,
        "event_direction": np.nan,
        "pivot_bars": np.nan,
        "confirm_bars": np.nan,
        "observed_bars": observed,
        "label_end": bars + observed,
        "pivot_is_future": False,
        "pivot_is_existing": False,
    })

    result = attach_duration_targets(
        frame, horizon=9
    )

    masks = duration_masks(result)

    boundaries = {
        "train": 60,
        "validation": 70,
        "calibration": 85,
        "test": 100,
    }

    for name, stop in boundaries.items():

        selected = result.loc[
            masks[name]["survival"]
        ]

        assert not selected.empty

        assert selected[
            "label_end"
        ].lt(stop).all()

        assert selected[
            "survival_duration"
        ].gt(0).all()

        assert not masks[name]["pivot"].any()

        assert not masks[name]["confirmation"].any()
