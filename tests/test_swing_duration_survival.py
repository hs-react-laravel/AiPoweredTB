
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.swing_duration.features import (
    FEATURE_COLUMNS,
)

from ml.swing_duration.survival import (
    SURVIVAL_FEATURE_COLUMNS,
    validate_observations,
    make_time_features,
    build_person_period_dataset,
    build_prediction_dataset,
    make_survival_feature_matrix,
    hazards_to_survival,
    hazards_to_event_probability,
    hazards_to_event_pmf,
    survival_quantile,
    conditional_duration_quantile,
    restricted_mean_duration,
)


@pytest.fixture
def frame():

    rng = np.random.default_rng(42)

    return pd.DataFrame(
        rng.normal(
            size=(3, len(FEATURE_COLUMNS))
        ),
        columns=FEATURE_COLUMNS,
    )


def test_observation_validation():

    durations, events = validate_observations(
        [3, 5, 4],
        [1, 1, 0],
        horizon=5,
    )

    np.testing.assert_array_equal(
        durations,
        [3, 5, 4],
    )

    np.testing.assert_array_equal(
        events,
        [1, 1, 0],
    )


def test_invalid_duration():

    with pytest.raises(ValueError):

        validate_observations(
            [0, 6],
            [1, 0],
            horizon=5,
        )


def test_invalid_event():

    with pytest.raises(ValueError):

        validate_observations(
            [3],
            [2],
            horizon=5,
        )


def test_time_features():

    result = make_time_features(
        [1, 2, 5],
        horizon=5,
    )

    np.testing.assert_allclose(
        result["future_step_ratio"],
        [0.2, 0.4, 1.0],
    )

    np.testing.assert_allclose(
        result["future_step_log"],
        np.log1p([1, 2, 5]),
    )


def test_person_period_expansion(frame):

    result = build_person_period_dataset(
        frame,
        durations=[3, 5, 4],
        events=[1, 1, 0],
        horizon=5,
    )

    assert len(result) == 12

    np.testing.assert_array_equal(
        result["future_step"],
        [1, 2, 3, 1, 2, 3, 4, 5, 1, 2, 3, 4],
    )


def test_event_labels(frame):

    result = build_person_period_dataset(
        frame,
        durations=[3, 5, 4],
        events=[1, 1, 0],
        horizon=5,
    )

    np.testing.assert_array_equal(
        result["hazard_target"],
        [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    )


def test_censored_observation(frame):

    result = build_person_period_dataset(
        frame.iloc[[0]],
        durations=[4],
        events=[0],
        horizon=5,
    )

    assert len(result) == 4

    assert result["hazard_target"].sum() == 0

    assert result["future_step"].max() == 4


def test_event_at_first_step(frame):

    result = build_person_period_dataset(
        frame.iloc[[0]],
        durations=[1],
        events=[1],
        horizon=5,
    )

    assert len(result) == 1

    assert result["hazard_target"].iloc[0] == 1


def test_market_features_frozen(frame):

    result = build_person_period_dataset(
        frame,
        durations=[3, 5, 4],
        events=[1, 1, 0],
        horizon=5,
    )

    for i in range(len(frame)):

        rows = result.loc[
            result["observation_id"] == i,
            list(FEATURE_COLUMNS),
        ]

        expected = np.repeat(
            frame.iloc[[i]].to_numpy(),
            len(rows),
            axis=0,
        )

        np.testing.assert_allclose(
            rows.to_numpy(),
            expected,
        )


def test_observation_weights(frame):

    result = build_person_period_dataset(
        frame,
        durations=[3, 5, 4],
        events=[1, 1, 0],
        horizon=5,
        observation_weights=[0.5, 1.0, 2.0],
    )

    np.testing.assert_allclose(
        result["sample_weight"],
        np.repeat(
            [0.5, 1.0, 2.0],
            [3, 5, 4],
        ),
    )


def test_invalid_weights(frame):

    with pytest.raises(ValueError):

        build_person_period_dataset(
            frame,
            durations=[3, 5, 4],
            events=[1, 1, 0],
            horizon=5,
            observation_weights=[1, -1, 1],
        )


def test_expansion_memory_limit(frame):

    with pytest.raises(MemoryError):

        build_person_period_dataset(
            frame,
            durations=[3, 5, 4],
            events=[1, 1, 0],
            horizon=5,
            max_expanded_rows=10,
        )


def test_survival_feature_whitelist(frame):

    expanded = build_person_period_dataset(
        frame,
        durations=[3, 5, 4],
        events=[1, 1, 0],
        horizon=5,
    )

    matrix = make_survival_feature_matrix(
        expanded
    )

    assert list(matrix.columns) == list(
        SURVIVAL_FEATURE_COLUMNS
    )

    assert "hazard_target" not in matrix.columns

    assert "observation_id" not in matrix.columns

    assert "sample_weight" not in matrix.columns


def test_prediction_dataset(frame):

    result = build_prediction_dataset(
        frame,
        horizon=5,
    )

    assert len(result) == 15

    assert list(result.columns) == list(
        SURVIVAL_FEATURE_COLUMNS
    )

    np.testing.assert_array_equal(
        result["future_step"],
        np.tile(
            np.arange(1, 6),
            3,
        ),
    )


def test_prediction_without_labels(frame):

    result = build_prediction_dataset(
        frame,
        horizon=5,
    )

    assert "hazard_target" not in result.columns

    assert "event" not in result.columns

    assert "event_id" not in result.columns


def test_hazard_to_survival():

    result = hazards_to_survival(
        [0.1, 0.2, 0.3]
    )

    np.testing.assert_allclose(
        result,
        [0.9, 0.72, 0.504],
    )


def test_cumulative_event_probability():

    result = hazards_to_event_probability(
        [0.1, 0.2, 0.3]
    )

    np.testing.assert_allclose(
        result,
        [0.1, 0.28, 0.496],
    )


def test_exact_event_probability():

    result = hazards_to_event_pmf(
        [0.1, 0.2, 0.3]
    )

    np.testing.assert_allclose(
        result,
        [0.1, 0.18, 0.216],
    )


def test_probability_mass_conservation():

    hazards = [0.1, 0.2, 0.3]

    pmf = hazards_to_event_pmf(
        hazards
    )

    survival = hazards_to_survival(
        hazards
    )

    assert (
        pmf.sum() + survival[-1]
    ) == pytest.approx(1.0)


def test_survival_monotonicity():

    hazards = np.full(20, 0.1)

    survival = hazards_to_survival(
        hazards
    )

    assert (
        np.diff(survival) <= 0
    ).all()


def test_event_probability_monotonicity():

    hazards = np.full(20, 0.1)

    probabilities = (
        hazards_to_event_probability(
            hazards
        )
    )

    assert (
        np.diff(probabilities) >= 0
    ).all()


def test_invalid_hazards():

    with pytest.raises(ValueError):

        hazards_to_survival(
            [0.1, -0.2, 1.5]
        )


def test_zero_hazard():

    result = hazards_to_survival(
        [0, 0, 0]
    )

    np.testing.assert_allclose(
        result,
        [1, 1, 1],
    )


def test_certain_event():

    result = hazards_to_survival(
        [0, 1, 0.5]
    )

    np.testing.assert_allclose(
        result,
        [1, 0, 0],
    )


def test_survival_median():

    result = survival_quantile(
        [0.3, 0.3, 0.3],
        quantile=0.5,
    )

    assert result == 2


def test_median_not_reached():

    result = survival_quantile(
        [0.1, 0.1, 0.1],
        quantile=0.5,
    )

    assert np.isnan(result)


def test_conditional_median():

    result = conditional_duration_quantile(
        [0.1, 0.1, 0.1],
        quantile=0.5,
    )

    assert result == 2


def test_conditional_quantile_no_event():

    result = conditional_duration_quantile(
        [0, 0, 0],
        quantile=0.5,
    )

    assert np.isnan(result)


def test_batch_survival():

    hazards = np.array([
        [0.1, 0.2, 0.3],
        [0.2, 0.3, 0.4],
    ])

    result = hazards_to_survival(
        hazards
    )

    assert result.shape == (2, 3)

    np.testing.assert_allclose(
        result[0],
        [0.9, 0.72, 0.504],
    )

    np.testing.assert_allclose(
        result[1],
        [0.8, 0.56, 0.336],
    )


def test_batch_quantiles():

    hazards = np.array([
        [0.3, 0.3, 0.3],
        [0.1, 0.1, 0.1],
    ])

    result = survival_quantile(
        hazards,
        quantile=0.5,
    )

    assert result[0] == 2

    assert np.isnan(result[1])


def test_restricted_mean_duration():

    result = restricted_mean_duration(
        [0.1, 0.2, 0.3]
    )

    assert result == pytest.approx(
        1 + 0.9 + 0.72
    )


# =====================================================
# STEP 5.2 — HAZARD CLASSIFIER TESTS
# =====================================================

from ml.swing_duration.survival import (
    DurationSurvivalModel,
    validate_survival_split,
)


@pytest.fixture(scope="module")
def survival_training_data():

    rng = np.random.default_rng(42)

    horizon = 9

    def make_frame(
        n,
        start_index,
        start_event_id,
    ):

        frame = pd.DataFrame(
            rng.normal(
                size=(n, len(FEATURE_COLUMNS))
            ),
            columns=FEATURE_COLUMNS,
        )

        events = rng.binomial(
            1,
            0.75,
            size=n,
        ).astype(np.int8)

        durations = rng.integers(
            1,
            horizon + 1,
            size=n,
        )

        # No-event observations are followed
        # until the forecast horizon.

        durations[events == 0] = horizon

        frame["bar_index"] = np.arange(
            start_index,
            start_index + n,
        )

        frame["label_end"] = (
            frame["bar_index"] + durations
        )

        frame["event_id"] = np.where(
            events == 1,
            np.arange(
                start_event_id,
                start_event_id + n,
            ),
            -1,
        )

        return frame, durations, events

    train = make_frame(
        n=300,
        start_index=0,
        start_event_id=0,
    )

    validation = make_frame(
        n=100,
        start_index=400,
        start_event_id=1000,
    )

    return train, validation


def make_survival_test_model():

    return DurationSurvivalModel(
        horizon=9,
        params={
            "n_estimators": 20,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 5,
            "n_jobs": 1,
            "verbosity": -1,
        },
        min_train_events=10,
        min_validation_events=5,
        early_stopping_rounds=5,
    )


@pytest.fixture(scope="module")
def trained_survival_model(
    survival_training_data,
):

    train, validation = survival_training_data

    train_frame, train_durations, train_events = train

    val_frame, val_durations, val_events = validation

    return make_survival_test_model().fit(
        train_frame=train_frame,
        validation_frame=val_frame,
        train_durations=train_durations,
        train_events=train_events,
        validation_durations=val_durations,
        validation_events=val_events,
        verbose=False,
    )


def test_hazard_classifier_trained(
    trained_survival_model,
):

    assert trained_survival_model.model is not None

    assert (
        trained_survival_model
        .model
        .current_iteration()
    ) > 0


def test_survival_training_metadata(
    trained_survival_model,
):

    info = trained_survival_model.training_info

    assert info["target"] == "confirmation"

    assert info["horizon"] == 9

    assert info["train_observations"] == 300

    assert info["validation_observations"] == 100

    assert info["train_events"] > 0

    assert info["validation_events"] > 0

    assert info["train_censored"] > 0

    assert info["validation_censored"] > 0

    assert info["best_iteration"] > 0


def test_survival_training_metrics(
    trained_survival_model,
):

    info = trained_survival_model.training_info

    logloss = info[
        "validation_hazard_logloss"
    ]

    brier = info[
        "validation_hazard_brier"
    ]

    assert np.isfinite(logloss)

    assert logloss >= 0

    assert np.isfinite(brier)

    assert 0 <= brier <= 1


def test_survival_training_row_counts(
    trained_survival_model,
    survival_training_data,
):

    train, validation = survival_training_data

    info = trained_survival_model.training_info

    assert (
        info["train_expanded_rows"]
        == train[1].sum()
    )

    assert (
        info["validation_expanded_rows"]
        == validation[1].sum()
    )


def test_survival_model_feature_contract(
    trained_survival_model,
):

    assert (
        trained_survival_model.model.feature_name()
        == list(SURVIVAL_FEATURE_COLUMNS)
    )


def test_survival_temporal_overlap(
    survival_training_data,
):

    train, validation = survival_training_data

    train_frame, train_durations, _ = train

    val_frame, val_durations, _ = validation

    overlapping = val_frame.copy()

    overlapping["bar_index"] -= 200

    with pytest.raises(
        ValueError,
        match="overlaps",
    ):

        validate_survival_split(
            train_frame,
            overlapping,
            train_durations,
            val_durations,
        )


def test_survival_event_overlap(
    survival_training_data,
):

    train, validation = survival_training_data

    train_frame, train_durations, _ = train

    val_frame, val_durations, _ = validation

    overlapping = val_frame.copy()

    shared_id = train_frame.loc[
        train_frame["event_id"] >= 0,
        "event_id",
    ].iloc[0]

    overlapping.loc[
        overlapping.index[0],
        "event_id",
    ] = shared_id

    with pytest.raises(
        ValueError,
        match="event overlap",
    ):

        validate_survival_split(
            train_frame,
            overlapping,
            train_durations,
            val_durations,
        )


def test_survival_insufficient_events(
    survival_training_data,
):

    train, validation = survival_training_data

    train_frame, train_durations, train_events = train

    val_frame, val_durations, val_events = validation

    model = make_survival_test_model()

    model.min_train_events = 10000

    with pytest.raises(
        ValueError,
        match="Insufficient training events",
    ):

        model.fit(
            train_frame,
            val_frame,
            train_durations,
            train_events,
            val_durations,
            val_events,
            verbose=False,
        )


def test_survival_weighted_training(
    survival_training_data,
):

    train, validation = survival_training_data

    train_frame, train_durations, train_events = train

    val_frame, val_durations, val_events = validation

    train_weights = np.linspace(
        0.5,
        1.5,
        len(train_frame),
    )

    val_weights = np.linspace(
        0.5,
        1.5,
        len(val_frame),
    )

    model = make_survival_test_model()

    model.fit(
        train_frame=train_frame,
        validation_frame=val_frame,
        train_durations=train_durations,
        train_events=train_events,
        validation_durations=val_durations,
        validation_events=val_events,
        train_weights=train_weights,
        validation_weights=val_weights,
        verbose=False,
    )

    assert model.model is not None

    assert np.isfinite(
        model.training_info[
            "validation_hazard_logloss"
        ]
    )


def test_survival_no_artificial_class_balancing():

    model = DurationSurvivalModel(
        horizon=9,
        params={
            "class_weight": "balanced",
            "scale_pos_weight": 10,
            "is_unbalance": True,
        },
    )

    assert "class_weight" not in model.params

    assert "scale_pos_weight" not in model.params

    assert "is_unbalance" not in model.params


def test_survival_invalid_horizon():

    with pytest.raises(ValueError):

        DurationSurvivalModel(
            horizon=0,
        )


def test_survival_unfitted_state():

    model = make_survival_test_model()

    assert model.model is None

    assert model.training_info == {}


def test_survival_raw_hazard_predictions(
    trained_survival_model,
    survival_training_data,
):

    _, validation = survival_training_data

    val_frame = validation[0]

    expanded = build_prediction_dataset(
        val_frame.iloc[:5],
        horizon=9,
    )

    X = make_survival_feature_matrix(
        expanded
    )

    predictions = (
        trained_survival_model.model.predict(
            X,
            num_iteration=(
                trained_survival_model
                .training_info["best_iteration"]
            ),
        )
    )

    assert predictions.shape == (45,)

    assert np.isfinite(predictions).all()

    assert (predictions >= 0).all()

    assert (predictions <= 1).all()


def test_survival_trains_with_censored_observations(
    trained_survival_model,
):

    info = trained_survival_model.training_info

    assert (
        info["train_events"]
        + info["train_censored"]
        == info["train_observations"]
    )

    assert (
        info["validation_events"]
        + info["validation_censored"]
        == info["validation_observations"]
    )


# =====================================================
# STEP 5.3 — PREDICTION AND PERSISTENCE TESTS
# =====================================================

import json

from ml.swing_duration.quantile import QUANTILES


@pytest.fixture
def live_survival_frame(
    survival_training_data,
):

    _, validation = survival_training_data

    return validation[0].loc[
        :, list(FEATURE_COLUMNS)
    ].iloc[:10].copy()


def test_predict_hazard_shape(
    trained_survival_model,
    live_survival_frame,
):

    hazards = (
        trained_survival_model.predict_hazards(
            live_survival_frame
        )
    )

    assert hazards.shape == (10, 9)

    assert np.isfinite(hazards).all()

    assert (hazards >= 0).all()

    assert (hazards <= 1).all()


def test_predict_survival_curve(
    trained_survival_model,
    live_survival_frame,
):

    survival = (
        trained_survival_model.predict_survival(
            live_survival_frame
        )
    )

    assert survival.shape == (10, 9)

    assert (survival >= 0).all()

    assert (survival <= 1).all()

    assert (
        np.diff(survival, axis=1) <= 0
    ).all()


def test_predict_event_curve(
    trained_survival_model,
    live_survival_frame,
):

    probabilities = (
        trained_survival_model
        .predict_event_probability(
            live_survival_frame
        )
    )

    assert probabilities.shape == (10, 9)

    assert (
        np.diff(
            probabilities,
            axis=1,
        ) >= 0
    ).all()

    assert (probabilities >= 0).all()

    assert (probabilities <= 1).all()


def test_predict_probability_complement(
    trained_survival_model,
    live_survival_frame,
):

    survival = (
        trained_survival_model.predict_survival(
            live_survival_frame
        )
    )

    probabilities = (
        trained_survival_model
        .predict_event_probability(
            live_survival_frame
        )
    )

    np.testing.assert_allclose(
        survival + probabilities,
        1.0,
    )


def test_predict_event_pmf(
    trained_survival_model,
    live_survival_frame,
):

    pmf = (
        trained_survival_model.predict_event_pmf(
            live_survival_frame
        )
    )

    survival = (
        trained_survival_model.predict_survival(
            live_survival_frame
        )
    )

    assert pmf.shape == (10, 9)

    assert (pmf >= 0).all()

    np.testing.assert_allclose(
        pmf.sum(axis=1)
        + survival[:, -1],
        1.0,
    )


def test_predict_conditional_quantiles(
    trained_survival_model,
    live_survival_frame,
):

    result = (
        trained_survival_model
        .predict_duration_quantiles(
            live_survival_frame,
            conditional=True,
        )
    )

    assert result.shape == (
        10,
        len(QUANTILES),
    )

    assert np.isfinite(result).all()

    assert (result >= 1).all()

    assert (result <= 9).all()

    assert (
        np.diff(result, axis=1) >= 0
    ).all()


def test_predict_unconditional_quantiles(
    trained_survival_model,
    live_survival_frame,
):

    result = (
        trained_survival_model
        .predict_duration_quantiles(
            live_survival_frame,
            conditional=False,
        )
    )

    assert result.shape == (
        10,
        len(QUANTILES),
    )

    for row in result:

        finite = row[np.isfinite(row)]

        assert (finite >= 1).all()

        assert (finite <= 9).all()

        assert (
            np.diff(finite) >= 0
        ).all()

        missing = np.isnan(row)

        # Unreachable quantiles must be
        # a trailing sequence.

        if missing.any():

            first_missing = np.argmax(
                missing
            )

            assert missing[
                first_missing:
            ].all()


def test_conditional_vs_unconditional(
    trained_survival_model,
    live_survival_frame,
):

    conditional = (
        trained_survival_model
        .predict_duration_quantiles(
            live_survival_frame,
            conditional=True,
        )
    )

    unconditional = (
        trained_survival_model
        .predict_duration_quantiles(
            live_survival_frame,
            conditional=False,
        )
    )

    valid = np.isfinite(
        unconditional
    )

    assert (
        conditional[valid]
        <= unconditional[valid]
    ).all()


def test_survival_prediction_frame(
    trained_survival_model,
    live_survival_frame,
):

    result = (
        trained_survival_model.predict_frame(
            live_survival_frame
        )
    )

    assert len(result) == 10

    required = {

        "horizon",

        "event_probability",

        "no_event_probability",

        "restricted_mean_duration",

        "conditional_q10",

        "conditional_q50",

        "conditional_q90",

        "unconditional_q50",

        "event_mode_step",

        "event_mode_probability",
    }

    assert required.issubset(
        result.columns
    )


def test_prediction_preserves_index(
    trained_survival_model,
    live_survival_frame,
):

    frame = live_survival_frame.copy()

    frame.index = pd.Index(
        np.arange(100, 110)
    )

    result = (
        trained_survival_model.predict_frame(
            frame
        )
    )

    assert result.index.equals(
        frame.index
    )


def test_prediction_checkpoints(
    trained_survival_model,
    live_survival_frame,
):

    result = (
        trained_survival_model.predict_frame(
            live_survival_frame,
            probability_steps=[1, 3, 5, 9],
        )
    )

    probabilities = (
        trained_survival_model
        .predict_event_probability(
            live_survival_frame
        )
    )

    for k in [1, 3, 5, 9]:

        np.testing.assert_allclose(

            result[
                f"event_probability_{k}"
            ],

            probabilities[:, k - 1],
        )


def test_invalid_prediction_checkpoint(
    trained_survival_model,
    live_survival_frame,
):

    with pytest.raises(
        ValueError,
        match="Invalid probability step",
    ):

        trained_survival_model.predict_frame(
            live_survival_frame,
            probability_steps=[10],
        )


def test_prediction_batch_equivalence(
    trained_survival_model,
    live_survival_frame,
):

    single = (
        trained_survival_model.predict_hazards(
            live_survival_frame,
            batch_size=1,
        )
    )

    batched = (
        trained_survival_model.predict_hazards(
            live_survival_frame,
            batch_size=100,
        )
    )

    np.testing.assert_allclose(
        single,
        batched,
        rtol=1e-10,
        atol=1e-12,
    )


def test_invalid_prediction_batch_size(
    trained_survival_model,
    live_survival_frame,
):

    with pytest.raises(
        ValueError,
        match="Invalid prediction batch size",
    ):

        trained_survival_model.predict_hazards(
            live_survival_frame,
            batch_size=0,
        )


def test_empty_survival_prediction(
    trained_survival_model,
    live_survival_frame,
):

    empty = live_survival_frame.iloc[:0]

    hazards = (
        trained_survival_model.predict_hazards(
            empty
        )
    )

    result = (
        trained_survival_model.predict_frame(
            empty
        )
    )

    assert hazards.shape == (0, 9)

    assert result.empty


def test_unfitted_survival_prediction(
    live_survival_frame,
):

    model = make_survival_test_model()

    with pytest.raises(
        RuntimeError,
        match="not fitted",
    ):

        model.predict_hazards(
            live_survival_frame
        )


def test_survival_missing_live_feature(
    trained_survival_model,
    live_survival_frame,
):

    frame = live_survival_frame.drop(
        columns=[FEATURE_COLUMNS[0]]
    )

    with pytest.raises(ValueError):

        trained_survival_model.predict_hazards(
            frame
        )


def test_survival_nonfinite_live_feature(
    trained_survival_model,
    live_survival_frame,
):

    frame = live_survival_frame.copy()

    frame.iloc[0, 0] = np.nan

    with pytest.raises(ValueError):

        trained_survival_model.predict_hazards(
            frame
        )


def test_survival_model_persistence(
    trained_survival_model,
    live_survival_frame,
    tmp_path,
):

    directory = tmp_path / "survival"

    before = (
        trained_survival_model.predict_hazards(
            live_survival_frame
        )
    )

    trained_survival_model.save(
        directory
    )

    assert (
        directory / "hazard_model.txt"
    ).exists()

    assert (
        directory / "metadata.json"
    ).exists()

    restored = DurationSurvivalModel.load(
        directory
    )

    after = restored.predict_hazards(
        live_survival_frame
    )

    np.testing.assert_allclose(
        before,
        after,
        rtol=1e-10,
        atol=1e-12,
    )

    assert (
        restored.training_info
        == trained_survival_model.training_info
    )


def test_survival_prediction_frame_persistence(
    trained_survival_model,
    live_survival_frame,
    tmp_path,
):

    directory = tmp_path / "survival"

    before = (
        trained_survival_model.predict_frame(
            live_survival_frame
        )
    )

    trained_survival_model.save(
        directory
    )

    restored = DurationSurvivalModel.load(
        directory
    )

    after = restored.predict_frame(
        live_survival_frame
    )

    pd.testing.assert_frame_equal(
        before,
        after,
        check_exact=False,
        rtol=1e-10,
        atol=1e-12,
    )


def test_survival_invalid_feature_metadata(
    trained_survival_model,
    tmp_path,
):

    directory = tmp_path / "survival"

    trained_survival_model.save(
        directory
    )

    path = directory / "metadata.json"

    metadata = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    metadata["feature_columns"] = [
        "invalid_feature"
    ]

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="feature contract mismatch",
    ):

        DurationSurvivalModel.load(
            directory
        )


def test_save_unfitted_survival_model(
    tmp_path,
):

    model = make_survival_test_model()

    with pytest.raises(
        RuntimeError,
        match="not fitted",
    ):

        model.save(
            tmp_path / "unfitted"
        )
