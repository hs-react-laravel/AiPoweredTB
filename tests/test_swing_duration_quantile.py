
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.swing_duration.features import (
    FEATURE_COLUMNS,
)

from ml.swing_duration.quantile import (
    QUANTILES,
    DurationQuantileModel,
    enforce_quantile_order,
    quantile_crossing_rate,
    make_feature_matrix,
)


@pytest.fixture(scope="module")
def synthetic_frames():

    rng = np.random.default_rng(42)

    n = 400

    X = rng.normal(
        size=(n, len(FEATURE_COLUMNS))
    )

    frame = pd.DataFrame(
        X,
        columns=FEATURE_COLUMNS,
    )

    durations = np.clip(
        np.rint(
            12 + 4 * X[:, 0]
            + rng.normal(0, 1, n)
        ),
        1,
        25,
    ).astype(int)

    # Leave space between decision rows
    # to guarantee independent event IDs.
    bars = np.arange(n) * 50

    frame["bar_index"] = bars

    frame["event"] = 1

    frame["target_pivot_duration"] = (
        durations
    )

    frame["target_confirm_duration"] = (
        durations + 2
    )

    frame["label_end"] = (
        bars + durations + 2
    )

    frame["event_id"] = frame["label_end"]

    frame["pivot_is_future"] = True

    frame["pivot_is_existing"] = False

    train = frame.iloc[:300].copy()

    validation = frame.iloc[300:].copy()

    return train, validation


def make_test_model(
    target="pivot",
):

    return DurationQuantileModel(
        target=target,
        horizon=30,
        min_train_events=10,
        min_validation_events=10,
        early_stopping_rounds=5,
        params={
            "n_estimators": 30,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 5,
            "n_jobs": 1,
            "colsample_bytree": 1.0,
            "subsample": 1.0,
        },
    )


@pytest.fixture(scope="module")
def trained_model(synthetic_frames):

    train, validation = synthetic_frames

    return make_test_model().fit(
        train,
        validation,
        verbose=False,
    )


def test_quantile_ordering():

    raw = np.array([
        [5, 12, 10, 18, 16],
    ])

    result = enforce_quantile_order(
        raw,
        horizon=30,
    )

    np.testing.assert_allclose(
        result,
        [[5, 10, 12, 16, 18]],
    )


def test_duration_clipping():

    raw = np.array([
        [-5, 0, 10, 35, 50],
    ])

    result = enforce_quantile_order(
        raw,
        horizon=30,
    )

    np.testing.assert_allclose(
        result,
        [[1, 1, 10, 30, 30]],
    )


def test_crossing_rate():

    predictions = np.array([
        [1, 2, 3, 4, 5],
        [1, 3, 2, 4, 5],
    ])

    assert quantile_crossing_rate(
        predictions
    ) == pytest.approx(0.5)


def test_invalid_prediction_shape():

    with pytest.raises(ValueError):

        enforce_quantile_order(
            [[1, 2]],
            horizon=30,
        )


def test_nonfinite_predictions():

    with pytest.raises(ValueError):

        enforce_quantile_order(
            [[1, 2, np.nan, 4, 5]],
            horizon=30,
        )


def test_feature_whitelist(
    synthetic_frames,
):

    train, _ = synthetic_frames

    matrix = make_feature_matrix(train)

    assert list(matrix.columns) == list(
        FEATURE_COLUMNS
    )

    assert "event_id" not in matrix.columns

    assert (
        "target_pivot_duration"
        not in matrix.columns
    )


def test_missing_feature(
    synthetic_frames,
):

    train, _ = synthetic_frames

    invalid = train.drop(
        columns=[FEATURE_COLUMNS[0]]
    )

    with pytest.raises(
        ValueError,
        match="Missing model features",
    ):
        make_feature_matrix(invalid)


def test_nonfinite_feature(
    synthetic_frames,
):

    train, _ = synthetic_frames

    invalid = train.copy()

    invalid.loc[
        invalid.index[0],
        FEATURE_COLUMNS[0],
    ] = np.nan

    with pytest.raises(
        ValueError,
        match="Non-finite model features",
    ):
        make_feature_matrix(invalid)


def test_unfitted_model():

    model = make_test_model()

    with pytest.raises(RuntimeError):

        model.predict(
            pd.DataFrame()
        )


def test_insufficient_unique_events(
    synthetic_frames,
):

    train, validation = synthetic_frames

    train = train.copy()

    train["event_id"] = 100

    model = make_test_model()

    with pytest.raises(
        ValueError,
        match="Insufficient unique training",
    ):
        model.fit(
            train,
            validation,
            verbose=False,
        )


def test_temporal_overlap(
    synthetic_frames,
):

    train, validation = synthetic_frames

    train = train.copy()

    train["label_end"] = (
        validation["bar_index"].min()
    )

    with pytest.raises(
        ValueError,
        match="Training labels overlap",
    ):
        make_test_model().fit(
            train,
            validation,
            verbose=False,
        )


def test_event_overlap(
    synthetic_frames,
):

    train, validation = synthetic_frames

    validation = validation.copy()

    validation.loc[
        validation.index[0],
        "event_id",
    ] = train["event_id"].iloc[0]

    with pytest.raises(
        ValueError,
        match="event overlap",
    ):
        make_test_model().fit(
            train,
            validation,
            verbose=False,
        )


def test_existing_pivot_rejected(
    synthetic_frames,
):

    train, validation = synthetic_frames

    train = train.copy()

    train["pivot_is_future"] = False

    with pytest.raises(
        ValueError,
        match="future pivots only",
    ):
        make_test_model().fit(
            train,
            validation,
            verbose=False,
        )


def test_invalid_duration_target(
    synthetic_frames,
):

    train, validation = synthetic_frames

    train = train.copy()

    train["target_pivot_duration"] = 100

    with pytest.raises(
        ValueError,
        match="Invalid training duration",
    ):
        make_test_model().fit(
            train,
            validation,
            verbose=False,
        )


def test_all_quantile_models_trained(
    trained_model,
):

    assert set(
        trained_model.models
    ) == set(QUANTILES)

    assert len(
        trained_model.models
    ) == 5


def test_prediction_shape(
    trained_model,
    synthetic_frames,
):

    _, validation = synthetic_frames

    predictions = trained_model.predict(
        validation
    )

    assert predictions.shape == (
        len(validation),
        5,
    )

    assert np.isfinite(
        predictions
    ).all()

    assert (
        np.diff(predictions, axis=1) >= 0
    ).all()


def test_prediction_without_labels(
    trained_model,
    synthetic_frames,
):

    _, validation = synthetic_frames

    live_frame = validation.loc[
        :, list(FEATURE_COLUMNS)
    ]

    expected = trained_model.predict(
        validation
    )

    actual = trained_model.predict(
        live_frame
    )

    np.testing.assert_allclose(
        expected,
        actual,
    )


def test_prediction_frame(
    trained_model,
    synthetic_frames,
):

    _, validation = synthetic_frames

    result = trained_model.predict_frame(
        validation
    )

    assert list(result.columns) == [
        "q10",
        "q25",
        "q50",
        "q75",
        "q90",
    ]

    assert result.index.equals(
        validation.index
    )


def test_model_persistence(
    trained_model,
    synthetic_frames,
    tmp_path,
):

    _, validation = synthetic_frames

    directory = tmp_path / "model"

    trained_model.save(directory)

    loaded = DurationQuantileModel.load(
        directory
    )

    np.testing.assert_allclose(
        trained_model.predict(validation),
        loaded.predict(validation),
        rtol=1e-10,
        atol=1e-10,
    )


def test_confirmation_model(
    synthetic_frames,
):

    train, validation = synthetic_frames

    model = make_test_model(
        target="confirmation"
    )

    model.fit(
        train,
        validation,
        verbose=False,
    )

    predictions = model.predict(
        validation
    )

    assert predictions.shape == (
        len(validation),
        5,
    )


def test_training_metadata(
    trained_model,
):

    info = trained_model.training_info

    assert info["train_rows"] == 300

    assert info["validation_rows"] == 100

    assert info["train_events"] == 300

    assert len(
        info["quantile_models"]
    ) == 5

    assert (
        0 <= info["validation_crossing_rate"] <= 1
    )
