
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.structure_forecast.dataset import (
    QUANTILES,
)

from ml.swing_duration.baseline import (
    weighted_quantiles,
    age_bucket,
    DurationBaseline,
    KaplanMeierBaseline,
)


@pytest.fixture
def sample_frame():

    return pd.DataFrame({
        "event": [1] * 8,

        "event_id": np.arange(100, 108),

        "event_direction": [
            1, 1, 1, 1,
            -1, -1, -1, -1,
        ],

        "dur_age_ratio": [
            0.2, 0.3, 1.2, 1.3,
            0.2, 0.3, 1.2, 1.3,
        ],

        "target_pivot_duration": [
            10, 12, 4, 6,
            20, 22, 8, 10,
        ],

        "target_confirm_duration": [
            12, 14, 6, 8,
            22, 24, 10, 12,
        ],
    })


def test_unweighted_quantiles():

    result = weighted_quantiles(
        [1, 2, 3, 4, 5],
        quantiles=[0.5],
    )

    assert result[0] == 3


def test_weighted_quantiles():

    result = weighted_quantiles(
        [1, 10],
        quantiles=[0.5],
        weights=[1, 9],
    )

    assert result[0] == 10


def test_invalid_weights():

    with pytest.raises(ValueError):

        weighted_quantiles(
            [1, 2],
            weights=[1, -1],
        )


def test_age_bucket():

    assert age_bucket(0.2) == 0
    assert age_bucket(0.5) == 1
    assert age_bucket(1.0) == 2
    assert age_bucket(1.5) == 3
    assert age_bucket(2.0) == 4
    assert age_bucket(np.nan) == -1


def test_global_baseline(sample_frame):

    model = DurationBaseline(
        target="pivot",
        min_events=2,
        event_balanced=False,
    ).fit(sample_frame)

    prediction, group = model.predict(
        mode="global"
    )

    assert group == "global"

    assert prediction.shape == (
        len(QUANTILES),
    )

    assert prediction[
        list(QUANTILES).index(0.5)
    ] == 10


def test_direction_baseline(sample_frame):

    model = DurationBaseline(
        target="pivot",
        min_events=2,
        event_balanced=False,
    ).fit(sample_frame)

    high, high_group = model.predict(
        direction=1,
        mode="direction",
    )

    low, low_group = model.predict(
        direction=-1,
        mode="direction",
    )

    assert high_group == "direction:1"

    assert low_group == "direction:-1"

    q50 = list(QUANTILES).index(0.5)

    assert high[q50] == 8

    assert low[q50] == 15


def test_age_conditioned_baseline(
    sample_frame,
):

    model = DurationBaseline(
        target="pivot",
        min_events=2,
        event_balanced=False,
    ).fit(sample_frame)

    young, _ = model.predict(
        age_ratio=0.2,
        mode="age",
    )

    mature, _ = model.predict(
        age_ratio=1.2,
        mode="age",
    )

    q50 = list(QUANTILES).index(0.5)

    assert young[q50] == 16

    assert mature[q50] == 7


def test_combined_baseline(sample_frame):

    model = DurationBaseline(
        target="pivot",
        min_events=2,
        event_balanced=False,
    ).fit(sample_frame)

    prediction, group = model.predict(
        direction=1,
        age_ratio=0.2,
        mode="combined",
    )

    assert group == "direction_age:1:0"

    assert prediction[
        list(QUANTILES).index(0.5)
    ] == 11


def test_sparse_group_fallback(
    sample_frame,
):

    model = DurationBaseline(
        target="pivot",
        min_events=3,
    ).fit(sample_frame)

    _, group = model.predict(
        direction=1,
        age_ratio=0.2,
        mode="combined",
    )

    assert group == "direction:1"


def test_global_fallback(sample_frame):

    model = DurationBaseline(
        target="pivot",
        min_events=5,
    ).fit(sample_frame)

    _, group = model.predict(
        direction=1,
        age_ratio=0.2,
        mode="combined",
    )

    assert group == "global"


def test_unique_event_requirement(
    sample_frame,
):

    sample_frame["event_id"] = 100

    model = DurationBaseline(
        target="pivot",
        min_events=2,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient unique",
    ):
        model.fit(sample_frame)


def test_event_balanced_baseline():

    frame = pd.DataFrame({
        "event": [1, 1, 1, 1],
        "event_id": [100, 100, 100, 200],
        "event_direction": [1, 1, 1, 1],
        "dur_age_ratio": [1, 1, 1, 1],
        "target_pivot_duration": [1, 1, 1, 9],
    })

    model = DurationBaseline(
        target="pivot",
        min_events=2,
        event_balanced=True,
    ).fit(frame)

    prediction, _ = model.predict()

    q90 = list(QUANTILES).index(0.9)

    assert prediction[q90] == 9

    assert model.groups["global"][
        "unique_events"
    ] == 2


def test_quantile_ordering(sample_frame):

    model = DurationBaseline(
        target="confirmation",
        min_events=2,
    ).fit(sample_frame)

    prediction, _ = model.predict()

    assert (
        np.diff(prediction) >= 0
    ).all()


def test_baseline_persistence(
    sample_frame,
    tmp_path,
):

    model = DurationBaseline(
        target="pivot",
        min_events=2,
    ).fit(sample_frame)

    path = tmp_path / "baseline.json"

    model.save(path)

    loaded = DurationBaseline.load(path)

    expected, expected_group = model.predict(
        direction=1,
        age_ratio=0.2,
    )

    actual, actual_group = loaded.predict(
        direction=1,
        age_ratio=0.2,
    )

    np.testing.assert_allclose(
        expected,
        actual,
    )

    assert expected_group == actual_group


def test_predict_frame_no_label_dependency(
    sample_frame,
):

    model = DurationBaseline(
        target="pivot",
        min_events=2,
    ).fit(sample_frame)

    live_frame = pd.DataFrame({
        "dur_age_ratio": [0.2, 1.2],
        "predicted_direction": [1, -1],
    })

    predictions, groups = model.predict_frame(
        live_frame,
        mode="combined",
        direction_column="predicted_direction",
    )

    assert predictions.shape == (
        2,
        len(QUANTILES),
    )

    assert len(groups) == 2


def test_kaplan_meier_basic():

    model = KaplanMeierBaseline(
        horizon=5
    ).fit(
        durations=[2, 3, 4, 5, 5],
        events=[1, 0, 1, 1, 0],
    )

    survival = model.predict_survival()

    assert survival[0] == 1.0

    assert survival[2] == pytest.approx(
        0.8
    )

    assert survival[3] == pytest.approx(
        0.8
    )

    assert survival[4] == pytest.approx(
        0.8 * 2 / 3
    )

    assert survival[5] == pytest.approx(
        0.8 * 2 / 3 * 0.5
    )


def test_survival_monotonicity():

    model = KaplanMeierBaseline(
        horizon=5
    ).fit(
        durations=[2, 3, 4, 5],
        events=[1, 0, 1, 1],
    )

    survival = model.predict_survival()

    assert (
        np.diff(survival) <= 0
    ).all()

    assert (
        (survival >= 0)
        & (survival <= 1)
    ).all()


def test_event_probability_monotonicity():

    model = KaplanMeierBaseline(
        horizon=5
    ).fit(
        durations=[2, 3, 4, 5],
        events=[1, 0, 1, 1],
    )

    probability = (
        model.predict_event_probability()
    )

    assert (
        np.diff(probability) >= 0
    ).all()


def test_all_censored():

    model = KaplanMeierBaseline(
        horizon=5
    ).fit(
        durations=[5, 5, 5],
        events=[0, 0, 0],
    )

    assert np.allclose(
        model.predict_survival(),
        1.0,
    )

    assert model.median_duration() is None


def test_all_events():

    model = KaplanMeierBaseline(
        horizon=5
    ).fit(
        durations=[2, 3, 4],
        events=[1, 1, 1],
    )

    assert model.predict_survival()[4] == 0

    assert model.predict_survival()[5] == 0

    assert model.median_duration() == 3


def test_median_not_reached():

    model = KaplanMeierBaseline(
        horizon=5
    ).fit(
        durations=[2, 5, 5, 5],
        events=[1, 0, 0, 0],
    )

    assert model.median_duration() is None


def test_unsupported_survival_tail():

    model = KaplanMeierBaseline(
        horizon=5
    ).fit(
        durations=[2, 3],
        events=[1, 0],
    )

    survival = model.predict_survival()

    assert np.isnan(survival[4])

    assert np.isnan(survival[5])


def test_invalid_survival_duration():

    with pytest.raises(ValueError):

        KaplanMeierBaseline(
            horizon=5
        ).fit(
            durations=[0, 6],
            events=[1, 0],
        )


def test_survival_report():

    model = KaplanMeierBaseline(
        horizon=5
    ).fit(
        durations=[2, 3, 5],
        events=[1, 0, 0],
    )

    report = model.report()

    assert report["samples"] == 3

    assert report["observed_events"] == 1

    assert report[
        "censored_observations"
    ] == 2

    assert len(report["survival"]) == 6
