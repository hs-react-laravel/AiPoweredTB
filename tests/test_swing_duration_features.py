
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from ml.swing_duration.features import (
    BASE_FEATURE_COLUMNS,
    DURATION_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    build_duration_features,
    attach_duration_features,
    feature_matrix,
)

from ml.swing_duration.dataset import (
    attach_duration_targets,
    duration_masks,
)


@dataclass
class MockSwing:

    pivot_index: int
    confirm_index: int
    direction: str


@pytest.fixture
def swings():

    return [
        MockSwing(10, 13, "up"),
        MockSwing(20, 24, "down"),
        MockSwing(35, 39, "up"),
        MockSwing(55, 60, "down"),
        MockSwing(70, 75, "up"),
        MockSwing(85, 90, "down"),
    ]


def test_no_features_before_first_confirmation(
    swings,
):

    frame = build_duration_features(
        101, swings
    )

    assert np.isnan(
        frame.loc[12, "dur_since_confirm"]
    )

    assert frame.loc[
        12, "dur_history_count"
    ] == 0


def test_confirmation_available_at_close(
    swings,
):

    frame = build_duration_features(
        101, swings
    )

    assert frame.loc[
        13, "dur_since_confirm"
    ] == 0

    assert frame.loc[
        13, "dur_previous_confirm_delay"
    ] == 3


def test_previous_leg_duration(swings):

    frame = build_duration_features(
        101, swings
    )

    assert frame.loc[
        24, "dur_previous_leg"
    ] == 10

    assert frame.loc[
        39, "dur_previous_leg"
    ] == 15


def test_unconfirmed_pivot_not_used(swings):

    frame = build_duration_features(
        101, swings
    )

    # Pivot 35 is not confirmed until 39.
    assert frame.loc[
        38, "dur_previous_leg"
    ] == 10

    assert frame.loc[
        39, "dur_previous_leg"
    ] == 15


def test_high_low_confirmation_age(swings):

    frame = build_duration_features(
        101, swings
    )

    assert frame.loc[
        100, "dur_since_high_confirm"
    ] == 25

    assert frame.loc[
        100, "dur_since_low_confirm"
    ] == 10


def test_historical_duration_statistics(swings):

    frame = build_duration_features(
        101, swings
    )

    row = frame.loc[100]

    assert row["dur_mean_5"] == pytest.approx(15)

    assert row["dur_median_10"] == pytest.approx(15)

    assert row["dur_min_10"] == 10

    assert row["dur_max_10"] == 20

    assert row["dur_std_10"] == pytest.approx(
        np.std([10, 15, 20, 15, 15])
    )

    assert row["dur_history_count"] == 5


def test_swing_age_ratio(swings):

    frame = build_duration_features(
        101, swings
    )

    assert frame.loc[
        100, "dur_age_ratio"
    ] == pytest.approx(1.0)


def test_confirmation_age_ratio(swings):

    frame = build_duration_features(
        101, swings
    )

    gaps = [11, 15, 21, 15, 15]

    expected = 10 / np.median(gaps)

    assert frame.loc[
        100, "dur_confirm_age_ratio"
    ] == pytest.approx(expected)


def test_prefix_invariance(swings):
    """
    Future swing events must not change
    previously calculated features.
    """

    full = build_duration_features(
        101, swings
    )

    for cutoff in [20, 38, 59, 74, 89, 100]:

        known_swings = [
            swing
            for swing in swings
            if swing.confirm_index <= cutoff
        ]

        prefix = build_duration_features(
            cutoff + 1,
            known_swings,
        )

        pd.testing.assert_frame_equal(
            full.iloc[:cutoff + 1]
            .reset_index(drop=True),
            prefix,
        )


def test_future_event_changes_do_not_leak(
    swings,
):

    original = build_duration_features(
        101, swings
    )

    modified_swings = swings[:-1] + [
        MockSwing(87, 95, "down")
    ]

    modified = build_duration_features(
        101, modified_swings
    )

    pd.testing.assert_frame_equal(
        original.iloc[:90],
        modified.iloc[:90],
    )


def test_feature_readiness(swings):

    frame = pd.DataFrame({
        "bar_index": np.arange(101),
        "ready": True,
    })

    result = attach_duration_features(
        frame,
        swings,
        min_completed_legs=5,
    )

    assert not result.loc[
        89, "duration_features_ready"
    ]

    assert result.loc[
        90, "duration_features_ready"
    ]


def test_no_swing_history():

    frame = build_duration_features(
        10, []
    )

    assert len(frame) == 10

    assert frame[
        "dur_history_count"
    ].eq(0).all()

    assert frame[
        "dur_since_confirm"
    ].isna().all()


def test_invalid_swing_indices():

    swings = [
        MockSwing(15, 10, "up")
    ]

    with pytest.raises(
        ValueError,
        match="Invalid swing indices",
    ):
        build_duration_features(
            20, swings
        )


def test_feature_whitelist():

    forbidden = {
        "event",
        "event_id",
        "event_direction",
        "pivot_index",
        "confirm_index",
        "pivot_bars",
        "confirm_bars",
        "observed_bars",
        "label_end",
        "target_pivot_duration",
        "target_confirm_duration",
        "survival_duration",
        "survival_event",
        "pivot_is_future",
        "pivot_is_existing",
    }

    assert forbidden.isdisjoint(
        FEATURE_COLUMNS
    )

    assert len(FEATURE_COLUMNS) == len(
        set(FEATURE_COLUMNS)
    )


def test_feature_matrix_shape():

    frame = pd.DataFrame(
        np.ones((3, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )

    frame["target_pivot_duration"] = 999

    matrix = feature_matrix(frame)

    assert matrix.shape == (
        3,
        len(BASE_FEATURE_COLUMNS)
        + len(DURATION_FEATURE_COLUMNS),
    )

    assert np.all(matrix == 1)


def test_duration_masks_require_feature_readiness():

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

    frame = attach_duration_targets(
        frame,
        horizon=9,
    )

    frame["duration_features_ready"] = (
        bars >= 20
    )

    masks = duration_masks(frame)

    selected = frame.loc[
        masks["train"]["survival"]
    ]

    assert not selected.empty

    assert selected[
        "bar_index"
    ].ge(20).all()
