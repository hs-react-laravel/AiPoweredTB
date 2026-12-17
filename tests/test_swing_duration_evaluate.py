
from __future__ import annotations

import numpy as np
import pytest

from ml.swing_duration.evaluate import (
    skill_score,
    survival_curve_to_hazards,
    broadcast_baseline_hazards,
    survival_negative_log_likelihood,
    hazard_log_loss,
    known_outcomes_at_step,
    horizon_brier_score,
    brier_curve,
    mean_observed_brier,
    pinball_loss,
    evaluate_conditional_duration,
    evaluate_survival,
    compare_survival_models,
)

from ml.swing_duration.survival import (
    hazards_to_survival,
)


@pytest.fixture
def observations():

    durations = np.array([
        1, 3, 5, 2, 5
    ])

    events = np.array([
        1, 1, 0, 0, 1
    ])

    return durations, events


@pytest.fixture
def hazards():

    return np.full(
        (5, 5),
        0.2,
        dtype=float,
    )


# =====================================================
# SKILL SCORE
# =====================================================

def test_positive_skill():

    assert skill_score(
        0.16, 0.20
    ) == pytest.approx(0.20)


def test_negative_skill():

    assert skill_score(
        0.30, 0.20
    ) == pytest.approx(-0.50)


def test_zero_skill():

    assert skill_score(
        0.20, 0.20
    ) == pytest.approx(0.0)


def test_zero_baseline():

    assert np.isnan(
        skill_score(0.1, 0.0)
    )


# =====================================================
# BASELINE CONVERSION
# =====================================================

def test_survival_to_hazards():

    survival = np.array([
        0.9,
        0.72,
        0.504,
    ])

    hazards = survival_curve_to_hazards(
        survival
    )

    np.testing.assert_allclose(
        hazards,
        [0.1, 0.2, 0.3],
    )


def test_survival_round_trip():

    survival = np.array([
        0.8,
        0.6,
        0.3,
        0.0,
        0.0,
    ])

    hazards = survival_curve_to_hazards(
        survival
    )

    restored = hazards_to_survival(
        hazards
    )

    np.testing.assert_allclose(
        restored,
        survival,
    )


def test_invalid_survival_curve():

    with pytest.raises(ValueError):

        survival_curve_to_hazards(
            [0.8, 0.9, 0.5]
        )


def test_unsupported_survival_tail():

    with pytest.raises(ValueError):

        survival_curve_to_hazards(
            [0.8, 0.6, np.nan]
        )


def test_baseline_broadcast():

    result = broadcast_baseline_hazards(
        [0.9, 0.72, 0.504],
        n_observations=10,
    )

    assert result.shape == (10, 3)

    np.testing.assert_allclose(
        result[0],
        [0.1, 0.2, 0.3],
    )

    np.testing.assert_allclose(
        result[0],
        result[-1],
    )


# =====================================================
# LIKELIHOOD
# =====================================================

def test_observed_event_likelihood():

    result = survival_negative_log_likelihood(
        hazards=[[0.1, 0.2, 0.3]],
        durations=[2],
        events=[1],
    )

    expected = -np.log(
        0.9 * 0.2
    )

    assert result == pytest.approx(
        expected
    )


def test_censored_likelihood():

    result = survival_negative_log_likelihood(
        hazards=[[0.1, 0.2, 0.3]],
        durations=[2],
        events=[0],
    )

    expected = -np.log(
        0.9 * 0.8
    )

    assert result == pytest.approx(
        expected
    )


def test_weighted_likelihood():

    hazards = [
        [0.2, 0.3],
        [0.4, 0.5],
    ]

    result = survival_negative_log_likelihood(
        hazards,
        durations=[1, 2],
        events=[1, 0],
        weights=[1, 3],
    )

    expected = (
        -np.log(0.2)
        - 3 * np.log(0.6 * 0.5)
    ) / 4

    assert result == pytest.approx(
        expected
    )


def test_hazard_logloss():

    result = hazard_log_loss(
        hazards=[[0.1, 0.2, 0.3]],
        durations=[2],
        events=[1],
    )

    expected = (
        -np.log(0.9)
        -np.log(0.2)
    ) / 2

    assert result == pytest.approx(
        expected
    )


def test_perfect_likelihood():

    result = survival_negative_log_likelihood(
        hazards=[
            [0, 1, 0],
            [0, 0, 0],
        ],
        durations=[2, 3],
        events=[1, 0],
    )

    assert result < 1e-8


def test_invalid_evaluation_weights(
    hazards,
    observations,
):

    durations, events = observations

    with pytest.raises(ValueError):

        survival_negative_log_likelihood(
            hazards,
            durations,
            events,
            weights=[1, 1, -1, 1, 1],
        )


# =====================================================
# CENSORING AND BRIER SCORE
# =====================================================

def test_known_outcomes():

    known, outcomes = known_outcomes_at_step(
        durations=[3, 5, 2],
        events=[1, 0, 0],
        step=5,
    )

    np.testing.assert_array_equal(
        known,
        [True, True, False],
    )

    np.testing.assert_array_equal(
        outcomes,
        [1, 0, 0],
    )


def test_censoring_at_checkpoint():

    known, outcomes = known_outcomes_at_step(
        durations=[3],
        events=[0],
        step=3,
    )

    assert known[0]

    assert outcomes[0] == 0


def test_brier_excludes_unknown():

    result = horizon_brier_score(
        hazards=[
            [0.5, 0.0],
            [0.5, 0.0],
            [0.5, 0.0],
        ],
        durations=[1, 2, 1],
        events=[1, 0, 0],
        step=2,
    )

    assert result["known_count"] == 2

    assert result["unknown_count"] == 1

    assert result["brier"] == pytest.approx(
        0.25
    )


def test_perfect_brier():

    result = horizon_brier_score(
        hazards=[
            [1, 0],
            [0, 0],
        ],
        durations=[1, 2],
        events=[1, 0],
        step=2,
    )

    assert result["brier"] == pytest.approx(
        0.0
    )


def test_no_known_outcomes():

    result = horizon_brier_score(
        hazards=[[0.2, 0.2, 0.2]],
        durations=[1],
        events=[0],
        step=3,
    )

    assert result["known_count"] == 0

    assert np.isnan(
        result["brier"]
    )


def test_brier_curve_length(
    hazards,
    observations,
):

    durations, events = observations

    result = brier_curve(
        hazards,
        durations,
        events,
    )

    assert len(result) == 5

    assert result[0]["step"] == 1

    assert result[-1]["step"] == 5


def test_brier_known_fraction(
    hazards,
    observations,
):

    durations, events = observations

    result = brier_curve(
        hazards,
        durations,
        events,
    )

    assert result[0][
        "known_fraction"
    ] == 1.0

    assert result[-1][
        "known_fraction"
    ] == pytest.approx(0.8)


def test_mean_observed_brier(
    hazards,
    observations,
):

    durations, events = observations

    result = mean_observed_brier(
        hazards,
        durations,
        events,
        min_known_fraction=1.0,
    )

    assert result["evaluated_steps"] == 2

    assert result["total_steps"] == 5

    assert np.isfinite(
        result["mean_brier"]
    )


# =====================================================
# CONDITIONAL DURATION
# =====================================================

def test_pinball_loss():

    result = pinball_loss(
        actual=[3, 5],
        predicted=[2, 6],
        quantile=0.5,
    )

    assert result == pytest.approx(
        0.5
    )


def test_perfect_duration_prediction():

    hazards = np.array([
        [0, 1, 0],
        [0, 0, 1],
    ])

    result = evaluate_conditional_duration(
        hazards,
        durations=[2, 3],
        events=[1, 1],
    )

    assert result["median_mae"] == 0

    assert result["median_rmse"] == 0

    assert result[
        "interval_coverage_80"
    ] == 1.0


def test_duration_excludes_censored():

    result = evaluate_conditional_duration(
        hazards=[
            [0, 1, 0],
            [0, 0, 0],
        ],
        durations=[2, 3],
        events=[1, 0],
    )

    assert result[
        "observed_events"
    ] == 1

    assert result[
        "valid_predictions"
    ] == 1


def test_duration_missing_prediction():

    result = evaluate_conditional_duration(
        hazards=[[0, 0, 0]],
        durations=[2],
        events=[1],
    )

    assert result[
        "prediction_coverage"
    ] == 0.0

    assert np.isnan(
        result["median_mae"]
    )


def test_duration_no_observed_events():

    result = evaluate_conditional_duration(
        hazards=[[0.2, 0.2, 0.2]],
        durations=[3],
        events=[0],
    )

    assert result[
        "observed_events"
    ] == 0

    assert np.isnan(
        result["median_mae"]
    )


# =====================================================
# COMPLETE EVALUATION
# =====================================================

def test_complete_evaluation(
    hazards,
    observations,
):

    durations, events = observations

    result = evaluate_survival(
        hazards,
        durations,
        events,
    )

    assert result["horizon"] == 5

    assert result["observations"] == 5

    assert result["observed_events"] == 3

    assert result["censored_observations"] == 2

    assert result[
        "early_censored_observations"
    ] == 1

    assert "survival_nll" in result

    assert "checkpoints" in result

    assert "conditional_duration" in result


def test_identical_model_comparison(
    hazards,
    observations,
):

    durations, events = observations

    result = compare_survival_models(
        hazards,
        hazards,
        durations,
        events,
    )

    assert result["skill"][
        "survival_nll_skill"
    ] == pytest.approx(0.0)

    assert result["skill"][
        "mean_brier_skill"
    ] == pytest.approx(0.0)


def test_better_model_comparison():

    model = np.array([
        [0.0, 1.0],
        [0.0, 0.0],
    ])

    baseline = np.full(
        (2, 2),
        0.3,
    )

    result = compare_survival_models(
        model,
        baseline,
        durations=[2, 2],
        events=[1, 0],
    )

    assert result["skill"][
        "survival_nll_skill"
    ] > 0

    assert result["skill"][
        "mean_brier_skill"
    ] > 0


def test_common_duration_population():

    model = np.array([
        [0, 1, 0],
        [0, 0, 0],
    ])

    baseline = np.full(
        (2, 3),
        0.2,
    )

    result = compare_survival_models(
        model,
        baseline,
        durations=[2, 3],
        events=[1, 1],
    )

    assert result[
        "common_duration_population"
    ]["observations"] == 1


def test_comparison_shape_mismatch():

    with pytest.raises(ValueError):

        compare_survival_models(
            np.full((5, 3), 0.2),
            np.full((5, 4), 0.2),
            durations=[1, 2, 3, 2, 1],
            events=[1, 0, 1, 0, 1],
        )


def test_invalid_checkpoint(
    hazards,
    observations,
):

    durations, events = observations

    with pytest.raises(ValueError):

        evaluate_survival(
            hazards,
            durations,
            events,
            checkpoints=[6],
        )
