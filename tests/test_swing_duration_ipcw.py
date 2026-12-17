
from __future__ import annotations

import numpy as np
import pytest

from ml.swing_duration.ipcw import (
    CensoringDistribution,
    ipcw_outcomes,
    ipcw_brier_score,
    ipcw_brier_curve,
    integrated_brier_from_curve,
    integrated_brier_score,
    compare_ipcw_models,
)

from ml.swing_duration.evaluate import (
    horizon_brier_score,
)


# =====================================================
# FIXTURES
# =====================================================

@pytest.fixture
def no_censoring():

    return CensoringDistribution(
        horizon=5
    ).fit(
        durations=[2, 3, 5, 5],
        events=[1, 1, 0, 0],
    )


@pytest.fixture
def early_censoring():

    return CensoringDistribution(
        horizon=5
    ).fit(
        durations=[2, 3, 5, 5],
        events=[0, 1, 0, 0],
    )


@pytest.fixture
def observations():

    return (
        np.array([1, 3, 5, 2, 5]),
        np.array([1, 1, 0, 0, 1]),
    )


@pytest.fixture
def hazards():

    return np.full(
        (5, 5),
        0.2,
        dtype=float,
    )


# =====================================================
# CENSORING DISTRIBUTION
# =====================================================

def test_no_early_censoring(no_censoring):

    np.testing.assert_allclose(
        no_censoring.predict(
            [1, 2, 3, 4, 5]
        ),
        np.ones(5),
    )


def test_early_censoring(early_censoring):

    np.testing.assert_allclose(
        early_censoring.predict(
            [1, 2, 3, 4, 5]
        ),
        [1, 1, 0.75, 0.75, 0.75],
    )


def test_censoring_after_final_observed_step():

    model = CensoringDistribution(
        horizon=4
    ).fit(
        durations=[2, 4],
        events=[0, 0],
    )

    assert model.predict(2) == 1.0

    assert model.predict(3) == 0.5


def test_event_censoring_tie():

    model = CensoringDistribution(
        horizon=4
    ).fit(
        durations=[2, 2, 4, 4],
        events=[1, 0, 0, 0],
    )

    # At candle 2:
    # four at risk, one confirmed,
    # one censored among three remaining.

    assert model.predict(3) == pytest.approx(
        2 / 3
    )


def test_horizon_censoring_not_missing():

    model = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[5, 5, 5],
        events=[0, 0, 0],
    )

    assert model.predict(5) == 1.0


def test_censoring_survival_monotonic(
    early_censoring,
):

    survival = early_censoring.predict(
        np.arange(1, 6)
    )

    assert (
        np.diff(survival) <= 0
    ).all()


def test_zero_censoring_survival():

    model = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[2, 2],
        events=[0, 0],
    )

    assert model.predict(2) == 1.0

    assert model.predict(3) == 0.0

    assert model.predict(5) == 0.0


def test_unsupported_censoring_tail():

    model = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[2, 2],
        events=[1, 1],
    )

    assert np.isnan(
        model.predict(3)
    )


def test_weighted_censoring_distribution():

    model = CensoringDistribution(
        horizon=4
    ).fit(
        durations=[2, 4],
        events=[0, 0],
        weights=[1, 3],
    )

    assert model.predict(3) == pytest.approx(
        0.75
    )


def test_invalid_horizon():

    with pytest.raises(ValueError):

        CensoringDistribution(0)


def test_unfitted_censoring():

    model = CensoringDistribution(5)

    with pytest.raises(RuntimeError):

        model.predict(1)


def test_invalid_prediction_step(no_censoring):

    with pytest.raises(ValueError):

        no_censoring.predict(6)


def test_invalid_censoring_weights():

    with pytest.raises(ValueError):

        CensoringDistribution(5).fit(
            durations=[2, 5],
            events=[1, 0],
            weights=[1, -1],
        )


# =====================================================
# IPCW WEIGHTS
# =====================================================

def test_observed_event_weight(
    early_censoring,
):

    outcomes, weights, supported = (
        ipcw_outcomes(
            durations=[3],
            events=[1],
            step=5,
            censoring=early_censoring,
        )
    )

    assert supported

    assert outcomes[0] == 1

    assert weights[0] == pytest.approx(
        1 / 0.75
    )


def test_event_before_censoring_weight(
    early_censoring,
):

    _, weights, supported = (
        ipcw_outcomes(
            durations=[1],
            events=[1],
            step=5,
            censoring=early_censoring,
        )
    )

    assert supported

    assert weights[0] == 1.0


def test_known_no_event_weight(
    early_censoring,
):

    outcomes, weights, supported = (
        ipcw_outcomes(
            durations=[5],
            events=[0],
            step=5,
            censoring=early_censoring,
        )
    )

    assert supported

    assert outcomes[0] == 0

    assert weights[0] == pytest.approx(
        1 / 0.75
    )


def test_unknown_outcome_zero_weight(
    early_censoring,
):

    _, weights, supported = (
        ipcw_outcomes(
            durations=[2],
            events=[0],
            step=5,
            censoring=early_censoring,
        )
    )

    assert supported

    assert weights[0] == 0.0


def test_censoring_at_evaluation_step(
    early_censoring,
):

    outcomes, weights, supported = (
        ipcw_outcomes(
            durations=[2],
            events=[0],
            step=2,
            censoring=early_censoring,
        )
    )

    assert supported

    assert outcomes[0] == 0

    assert weights[0] == 1.0


def test_unsupported_low_survival():

    model = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[2] * 19 + [5],
        events=[0] * 20,
    )

    _, weights, supported = (
        ipcw_outcomes(
            durations=[5],
            events=[0],
            step=5,
            censoring=model,
            min_survival=0.10,
        )
    )

    assert not supported

    assert weights[0] == 0.0


# =====================================================
# BRIER SCORE
# =====================================================

def test_brier_without_censoring(
    no_censoring,
):

    hazards = np.full(
        (3, 5),
        0.2,
    )

    durations = [2, 3, 5]

    events = [1, 1, 0]

    ipcw = ipcw_brier_score(
        hazards,
        durations,
        events,
        step=5,
        censoring=no_censoring,
    )

    ordinary = horizon_brier_score(
        hazards,
        durations,
        events,
        step=5,
    )

    assert ipcw["brier"] == pytest.approx(
        ordinary["brier"]
    )


def test_perfect_ipcw_brier(no_censoring):

    result = ipcw_brier_score(
        hazards=[
            [0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        durations=[2, 5],
        events=[1, 0],
        step=5,
        censoring=no_censoring,
    )

    assert result["brier"] == 0.0


def test_ipcw_manual_calculation(
    early_censoring,
):

    hazards = np.array([
        [0.5, 0, 0, 0, 0],
        [0.5, 0, 0, 0, 0],
        [0.5, 0, 0, 0, 0],
    ])

    result = ipcw_brier_score(
        hazards,
        durations=[1, 5, 2],
        events=[1, 0, 0],
        step=5,
        censoring=early_censoring,
    )

    expected = (
        0.25
        + 0.25 / 0.75
    ) / 3

    assert result["brier"] == pytest.approx(
        expected
    )


def test_ipcw_effective_sample_size(
    no_censoring,
):

    result = ipcw_brier_score(
        hazards=np.full((4, 5), 0.2),
        durations=[2, 3, 5, 5],
        events=[1, 1, 0, 0],
        step=5,
        censoring=no_censoring,
    )

    assert result[
        "effective_sample_size"
    ] == pytest.approx(4.0)


def test_ipcw_weighted_score(no_censoring):

    result = ipcw_brier_score(
        hazards=[
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        durations=[2, 5],
        events=[1, 0],
        step=5,
        censoring=no_censoring,
        weights=[3, 1],
    )

    assert result["brier"] == pytest.approx(
        0.75
    )


def test_ipcw_no_known_outcomes(
    no_censoring,
):

    result = ipcw_brier_score(
        hazards=[[0.2] * 5],
        durations=[2],
        events=[0],
        step=5,
        censoring=no_censoring,
    )

    assert not result["supported"]

    assert np.isnan(result["brier"])


def test_ipcw_invalid_step(
    hazards,
    observations,
    no_censoring,
):

    durations, events = observations

    with pytest.raises(ValueError):

        ipcw_brier_score(
            hazards,
            durations,
            events,
            step=6,
            censoring=no_censoring,
        )


def test_ipcw_horizon_mismatch(
    no_censoring,
):

    with pytest.raises(
        ValueError,
        match="horizon mismatch",
    ):

        ipcw_brier_score(
            hazards=[[0.2, 0.2]],
            durations=[2],
            events=[0],
            step=2,
            censoring=no_censoring,
        )


# =====================================================
# INTEGRATED BRIER SCORE
# =====================================================

def test_brier_curve(
    hazards,
    observations,
    no_censoring,
):

    durations, events = observations

    result = ipcw_brier_curve(
        hazards,
        durations,
        events,
        censoring=no_censoring,
    )

    assert len(result) == 5

    assert result[0]["step"] == 1

    assert result[-1]["step"] == 5


def test_integrated_brier_score(
    hazards,
    observations,
    no_censoring,
):

    durations, events = observations

    result = integrated_brier_score(
        hazards,
        durations,
        events,
        censoring=no_censoring,
    )

    expected = np.mean([
        row["brier"]
        for row in result["curve"]
    ])

    assert result["complete"]

    assert result[
        "integrated_brier"
    ] == pytest.approx(expected)


def test_integrated_brier_unsupported_tail():

    censoring = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[2, 2],
        events=[0, 0],
    )

    result = integrated_brier_score(
        hazards=[[0.2] * 5],
        durations=[5],
        events=[0],
        censoring=censoring,
    )

    assert not result["complete"]

    assert result[
        "unsupported_steps"
    ] == [3, 4, 5]

    assert np.isnan(
        result["integrated_brier"]
    )


def test_explicit_shorter_horizon():

    censoring = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[2, 2],
        events=[0, 0],
    )

    result = integrated_brier_score(
        hazards=[[0.2] * 5],
        durations=[5],
        events=[0],
        censoring=censoring,
        evaluation_horizon=2,
    )

    assert result["complete"]

    assert result[
        "evaluated_steps"
    ] == 2


def test_minimum_effective_sample_size(
    hazards,
    observations,
    no_censoring,
):

    durations, events = observations

    result = integrated_brier_score(
        hazards,
        durations,
        events,
        censoring=no_censoring,
        min_effective_sample_size=100,
    )

    assert not result["complete"]

    assert np.isnan(
        result["integrated_brier"]
    )


def test_invalid_curve_steps():

    curve = [{
        "step": 2,
        "brier": 0.2,
        "supported": True,
        "effective_sample_size": 10,
    }]

    with pytest.raises(ValueError):

        integrated_brier_from_curve(
            curve
        )


# =====================================================
# BASELINE COMPARISON
# =====================================================

def test_identical_models(
    hazards,
    observations,
    no_censoring,
):

    durations, events = observations

    result = compare_ipcw_models(
        model_hazards=hazards,
        baseline_hazards=hazards,
        durations=durations,
        events=events,
        censoring=no_censoring,
    )

    assert result[
        "integrated_brier_skill"
    ] == pytest.approx(0.0)


def test_better_model(no_censoring):

    model = np.array([
        [0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ])

    baseline = np.full(
        (2, 5),
        0.2,
    )

    result = compare_ipcw_models(
        model_hazards=model,
        baseline_hazards=baseline,
        durations=[2, 5],
        events=[1, 0],
        censoring=no_censoring,
    )

    assert result[
        "integrated_brier_skill"
    ] == pytest.approx(1.0)


def test_comparison_shape_mismatch(
    no_censoring,
):

    with pytest.raises(ValueError):

        compare_ipcw_models(
            model_hazards=np.zeros((2, 5)),
            baseline_hazards=np.zeros((2, 4)),
            durations=[2, 5],
            events=[1, 0],
            censoring=no_censoring,
        )


def test_comparison_unsupported():

    censoring = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[2, 2],
        events=[0, 0],
    )

    result = compare_ipcw_models(
        model_hazards=[[0.1] * 5],
        baseline_hazards=[[0.2] * 5],
        durations=[5],
        events=[0],
        censoring=censoring,
    )

    assert not result[
        "evaluation_complete"
    ]

    assert np.isnan(
        result["integrated_brier_skill"]
    )
