
from __future__ import annotations

import numpy as np
import pytest

from ml.swing_duration.bootstrap import (
    validate_integer,
    validate_confidence,
    validate_vector,
    validate_weights,
    validate_bar_indices,
    recommended_block_length,
    validate_block_support,
    moving_block_indices,
    summarize_bootstrap,
    block_bootstrap,
    bootstrap_mean,
    bootstrap_loss_comparison,
    quantile_loss_rows,
    absolute_error_rows,
    interval_loss_rows,
    bootstrap_interval_coverage,
    ipcw_brier_loss_rows,
    integrated_brier_loss_rows,
    restore_timeline,
    block_length_sensitivity,
)


@pytest.fixture
def settings():

    return {

        "n_resamples": 100,

        "random_state": 42,

        "min_blocks": 5,
    }


# =====================================================
# VALIDATION
# =====================================================

def test_invalid_integer():

    with pytest.raises(ValueError):
        validate_integer(2.5, "length")


def test_boolean_integer():

    with pytest.raises(ValueError):
        validate_integer(True, "length")


def test_invalid_confidence():

    with pytest.raises(ValueError):
        validate_confidence(1.0)


def test_invalid_vector():

    with pytest.raises(ValueError):
        validate_vector([1, np.nan])


def test_invalid_weights():

    with pytest.raises(ValueError):
        validate_weights([1, -1], 2)


def test_zero_weights():

    with pytest.raises(ValueError):
        validate_weights([0, 0], 2)


def test_consecutive_bar_indices():

    result = validate_bar_indices(
        [100, 101, 102],
        3,
    )

    np.testing.assert_array_equal(
        result,
        [100, 101, 102],
    )


def test_nonconsecutive_bar_indices():

    with pytest.raises(ValueError):
        validate_bar_indices([1, 2, 5], 3)


def test_unordered_bar_indices():

    with pytest.raises(ValueError):
        validate_bar_indices([2, 1, 3], 3)


# =====================================================
# BLOCK LENGTH
# =====================================================

def test_micro_block_length():

    assert recommended_block_length(9) == 18


def test_intermediate_block_length():

    assert recommended_block_length(45) == 90


def test_major_block_length():

    assert recommended_block_length(213) == 426


def test_invalid_block_length():

    with pytest.raises(ValueError):
        validate_block_support(100, 101)


def test_insufficient_blocks():

    with pytest.raises(
        ValueError,
        match="Insufficient block support",
    ):
        validate_block_support(
            n=100,
            block_length=50,
            min_blocks=5,
        )


# =====================================================
# BLOCK SAMPLING
# =====================================================

def test_sample_length():

    result = moving_block_indices(
        103,
        10,
        np.random.default_rng(42),
    )

    assert len(result) == 103


def test_sample_bounds():

    result = moving_block_indices(
        100,
        10,
        np.random.default_rng(42),
    )

    assert (result >= 0).all()
    assert (result < 100).all()


def test_consecutive_within_blocks():

    result = moving_block_indices(
        100,
        10,
        np.random.default_rng(42),
    )

    blocks = result.reshape(-1, 10)

    assert (
        np.diff(blocks, axis=1) == 1
    ).all()


def test_sampling_reproducibility():

    first = moving_block_indices(
        100,
        10,
        np.random.default_rng(42),
    )

    second = moving_block_indices(
        100,
        10,
        np.random.default_rng(42),
    )

    np.testing.assert_array_equal(
        first,
        second,
    )


# =====================================================
# CONFIDENCE INTERVAL
# =====================================================

def test_constant_bootstrap_samples():

    result = summarize_bootstrap(
        0.2,
        np.full(100, 0.2),
    )

    assert result["lower"] == pytest.approx(0.2)
    assert result["upper"] == pytest.approx(0.2)
    assert result["positive_lower_bound"]


def test_invalid_resample_support():

    result = summarize_bootstrap(
        0.2,
        [0.1, np.nan, np.nan],
    )

    assert not result["supported"]


def test_negative_confidence_interval():

    result = summarize_bootstrap(
        -0.2,
        np.full(100, -0.2),
    )

    assert not result["positive_lower_bound"]


def test_generic_bootstrap(settings):

    values = np.arange(100, dtype=float)

    result = block_bootstrap(

        statistic=lambda idx: values[idx].mean(),

        n=100,

        block_length=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert result["supported"]

    assert result["point_estimate"] == 49.5

    assert result["lower"] < result["upper"]


# =====================================================
# WEIGHTED MEAN
# =====================================================

def test_constant_mean(settings):

    result = bootstrap_mean(

        values=np.full(100, 5.0),

        block_length=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert result["lower"] == pytest.approx(5)
    assert result["upper"] == pytest.approx(5)


def test_weighted_mean(settings):

    result = bootstrap_mean(

        values=np.tile([1.0, 3.0], 50),

        weights=np.tile([1.0, 3.0], 50),

        block_length=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert result["point_estimate"] == 2.5


def test_zero_weight_exclusion(settings):

    result = bootstrap_mean(

        values=np.tile([5.0, 100.0], 50),

        weights=np.tile([1.0, 0.0], 50),

        block_length=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert result["point_estimate"] == 5.0


# =====================================================
# PAIRED COMPARISON
# =====================================================

def test_positive_skill(settings):

    result = bootstrap_loss_comparison(

        model_losses=np.full(100, 0.8),

        baseline_losses=np.ones(100),

        block_length=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert result["point_estimate"] == pytest.approx(0.2)

    assert result["positive_lower_bound"]


def test_negative_skill(settings):

    result = bootstrap_loss_comparison(

        model_losses=np.full(100, 1.2),

        baseline_losses=np.ones(100),

        block_length=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert result["point_estimate"] == pytest.approx(-0.2)

    assert not result["positive_lower_bound"]


def test_identical_model(settings):

    losses = np.arange(1, 101, dtype=float)

    result = bootstrap_loss_comparison(

        model_losses=losses,

        baseline_losses=losses,

        block_length=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert result["point_estimate"] == 0.0

    assert result["lower"] == 0.0

    assert result["upper"] == 0.0


def test_zero_baseline(settings):

    result = bootstrap_loss_comparison(

        model_losses=np.zeros(100),

        baseline_losses=np.zeros(100),

        block_length=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert not result["supported"]


def test_absolute_improvement(settings):

    result = bootstrap_loss_comparison(

        model_losses=np.full(100, 2.0),

        baseline_losses=np.full(100, 3.0),

        block_length=10,

        bar_indices=np.arange(100),

        metric="improvement",

        **settings,
    )

    assert result["point_estimate"] == 1.0


def test_loss_shape_mismatch(settings):

    with pytest.raises(ValueError):

        bootstrap_loss_comparison(

            model_losses=np.ones(100),

            baseline_losses=np.ones(99),

            block_length=10,

            bar_indices=np.arange(100),

            **settings,
        )


# =====================================================
# QUANTILE LOSSES
# =====================================================

def test_perfect_quantile_loss():

    predictions = np.full((10, 5), 5.0)

    result = quantile_loss_rows(
        predictions,
        np.full(10, 5.0),
    )

    np.testing.assert_array_equal(
        result,
        np.zeros(10),
    )


def test_median_pinball_loss():

    result = quantile_loss_rows(

        predictions=[[6]],

        targets=[10],

        quantiles=[0.50],
    )

    assert result[0] == 2.0


def test_absolute_error():

    result = absolute_error_rows(
        [5, 10],
        [7, 8],
    )

    np.testing.assert_array_equal(
        result,
        [2, 2],
    )


# =====================================================
# INTERVAL METRICS
# =====================================================

def test_interval_coverage_rows():

    result = interval_loss_rows(

        targets=[1, 2, 3, 4],

        lower=[2, 2, 2, 2],

        upper=[3, 3, 3, 3],
    )

    np.testing.assert_array_equal(
        result["coverage"],
        [0, 1, 1, 0],
    )


def test_interval_score_rows():

    result = interval_loss_rows(

        targets=[5, 10],

        lower=[2, 2],

        upper=[8, 8],

        nominal_coverage=0.80,
    )

    np.testing.assert_allclose(
        result["interval_score"],
        [6, 26],
    )


def test_bootstrap_coverage(settings):

    result = bootstrap_interval_coverage(

        targets=np.full(100, 5.0),

        lower=np.full(100, 2.0),

        upper=np.full(100, 8.0),

        block_length=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert result["point_estimate"] == 1.0

    assert result["lower"] == 1.0

    assert result["upper"] == 1.0


# =====================================================
# IPCW BRIER LOSS
# =====================================================

def test_perfect_brier_loss():

    result = ipcw_brier_loss_rows(

        probabilities=[0, 1],

        outcomes=[0, 1],

        censor_weights=[1, 1],
    )

    np.testing.assert_array_equal(
        result,
        [0, 0],
    )


def test_weighted_brier_loss():

    result = ipcw_brier_loss_rows(

        probabilities=[0.5, 0.5],

        outcomes=[0, 1],

        censor_weights=[1, 2],
    )

    np.testing.assert_allclose(
        result,
        [0.25, 0.50],
    )


def test_censored_brier_contribution():

    result = ipcw_brier_loss_rows(

        probabilities=[0.9],

        outcomes=[0],

        censor_weights=[0],
    )

    assert result[0] == 0.0


def test_integrated_brier_rows():

    result = integrated_brier_loss_rows(
        [
            [0.1, 0.3],
            [0.2, 0.4],
        ]
    )

    np.testing.assert_allclose(
        result,
        [0.2, 0.3],
    )


# =====================================================
# TIMELINE RESTORATION
# =====================================================

def test_restore_timeline():

    values, weights = restore_timeline(

        values=[2.0, 4.0],

        eligible_bar_indices=[101, 104],

        timeline_bar_indices=np.arange(100, 106),
    )

    np.testing.assert_array_equal(
        values,
        [0, 2, 0, 0, 4, 0],
    )

    np.testing.assert_array_equal(
        weights,
        [0, 1, 0, 0, 1, 0],
    )


def test_restore_weighted_timeline():

    _, weights = restore_timeline(

        values=[2.0, 4.0],

        eligible_bar_indices=[101, 104],

        timeline_bar_indices=np.arange(100, 106),

        weights=[0.5, 2.0],
    )

    np.testing.assert_array_equal(
        weights,
        [0, 0.5, 0, 0, 2, 0],
    )


def test_restore_duplicate_indices():

    with pytest.raises(ValueError):

        restore_timeline(

            values=[2, 4],

            eligible_bar_indices=[101, 101],

            timeline_bar_indices=np.arange(100, 106),
        )


# =====================================================
# SENSITIVITY ANALYSIS
# =====================================================

def test_positive_sensitivity(settings):

    result = block_length_sensitivity(

        model_losses=np.full(400, 0.8),

        baseline_losses=np.ones(400),

        horizon=10,

        bar_indices=np.arange(400),

        **settings,
    )

    assert result["sensitivity_complete"]

    assert result["robust_positive_skill"]

    assert set(result["results"]) == {
        "10", "20", "40"
    }


def test_unsupported_sensitivity(settings):

    result = block_length_sensitivity(

        model_losses=np.full(100, 0.8),

        baseline_losses=np.ones(100),

        horizon=10,

        bar_indices=np.arange(100),

        **settings,
    )

    assert not result["sensitivity_complete"]

    assert not result["robust_positive_skill"]

    assert not result["results"]["40"]["supported"]


def test_negative_sensitivity(settings):

    result = block_length_sensitivity(

        model_losses=np.full(400, 1.2),

        baseline_losses=np.ones(400),

        horizon=10,

        bar_indices=np.arange(400),

        **settings,
    )

    assert result["sensitivity_complete"]

    assert not result["robust_positive_skill"]


def test_bootstrap_reproducibility(settings):

    values = np.random.default_rng(123).normal(
        size=200
    )

    kwargs = {

        "values": values,

        "block_length": 10,

        "bar_indices": np.arange(200),

        **settings,
    }

    first = bootstrap_mean(**kwargs)

    second = bootstrap_mean(**kwargs)

    assert first == second
