
from __future__ import annotations

import json

import numpy as np
import pytest

from ml.swing_duration.quantile_calibration import (
    validate_predictions,
    validate_targets,
    validate_weights,
    validate_event_ids,
    weighted_quantile,
    event_balanced_weights,
    effective_sample_size,
    quantile_crossing_rate,
    enforce_quantile_order,
    pinball_loss,
    interval_metrics,
    evaluate_quantiles,
    conformal_correction,
    DurationQuantileCalibrator,
    compare_quantile_calibration,
    loss_skill,
)


# =====================================================
# FIXTURES
# =====================================================

@pytest.fixture
def calibration_data():

    rng = np.random.default_rng(42)

    n = 400

    targets = rng.integers(
        8,
        36,
        size=n,
    ).astype(float)

    centers = (

        targets

        + rng.normal(
            3.0,
            4.0,
            size=n,
        )
    )

    predictions = (

        centers[:, None]

        + np.array([
            -4, -2, 0, 2, 4
        ])[None, :]
    )

    predictions = np.clip(
        predictions,
        1,
        45,
    )

    event_ids = np.arange(n)

    return (
        predictions,
        targets,
        event_ids,
    )


@pytest.fixture
def fitted_calibrator(calibration_data):

    predictions, targets, event_ids = (
        calibration_data
    )

    return DurationQuantileCalibrator(

        horizon=45,

        target="pivot",

        min_observations=50,

        min_events=20,

    ).fit(

        predictions,

        targets,

        event_ids,
    )


# =====================================================
# VALIDATION
# =====================================================

def test_invalid_prediction_shape():

    with pytest.raises(ValueError):

        validate_predictions(
            [[1, 2, 3]]
        )


def test_nonfinite_predictions():

    with pytest.raises(ValueError):

        validate_predictions(
            [[1, 2, np.nan, 4, 5]]
        )


def test_invalid_prediction_bounds():

    with pytest.raises(ValueError):

        validate_predictions(
            [[1, 2, 3, 4, 46]],
            horizon=45,
        )


def test_invalid_targets():

    with pytest.raises(ValueError):

        validate_targets(
            [2, 46],
            n=2,
            horizon=45,
        )


def test_fractional_targets():

    with pytest.raises(ValueError):

        validate_targets(
            [2.5],
            n=1,
            horizon=45,
        )


def test_invalid_weights():

    with pytest.raises(ValueError):

        validate_weights(
            [1, -1],
            n=2,
        )


def test_invalid_event_ids():

    with pytest.raises(ValueError):

        validate_event_ids(
            [0, -1],
            n=2,
        )


# =====================================================
# WEIGHTED QUANTILES
# =====================================================

def test_weighted_quantile():

    result = weighted_quantile(
        [1, 2, 3, 4],
        0.50,
    )

    assert result == 2


def test_weighted_quantile_unequal():

    result = weighted_quantile(
        [1, 2, 3],
        0.50,
        weights=[1, 1, 8],
    )

    assert result == 3


def test_event_balanced_weights():

    ids = np.array([
        0, 0, 0, 1, 2, 2
    ])

    weights = event_balanced_weights(
        ids
    )

    totals = [

        weights[ids == event].sum()

        for event in np.unique(ids)
    ]

    np.testing.assert_allclose(
        totals,
        [2, 2, 2],
    )


def test_effective_sample_size():

    assert effective_sample_size(
        [1, 1, 1]
    ) == pytest.approx(3.0)


# =====================================================
# QUANTILE ORDER
# =====================================================

def test_quantile_crossing_rate():

    predictions = [
        [1, 2, 3, 4, 5],
        [1, 4, 3, 5, 6],
    ]

    assert quantile_crossing_rate(
        predictions
    ) == pytest.approx(0.5)


def test_quantile_order():

    result = enforce_quantile_order(
        [[5, 2, 4, 3, 1]],
        horizon=10,
    )

    np.testing.assert_array_equal(
        result,
        [[1, 2, 3, 4, 5]],
    )


def test_quantile_clipping():

    result = enforce_quantile_order(
        [[-3, 2, 4, 8, 50]],
        horizon=45,
    )

    np.testing.assert_array_equal(
        result,
        [[1, 2, 4, 8, 45]],
    )


# =====================================================
# PINBALL LOSS
# =====================================================

def test_perfect_pinball_loss():

    assert pinball_loss(
        [5, 10],
        [5, 10],
        0.50,
    ) == 0.0


def test_median_pinball_loss():

    assert pinball_loss(
        [10],
        [6],
        0.50,
    ) == pytest.approx(2.0)


def test_asymmetric_pinball_loss():

    under = pinball_loss(
        [10],
        [5],
        0.90,
    )

    over = pinball_loss(
        [5],
        [10],
        0.90,
    )

    assert under == pytest.approx(4.5)

    assert over == pytest.approx(0.5)


# =====================================================
# INTERVAL METRICS
# =====================================================

def test_interval_coverage():

    result = interval_metrics(

        targets=[1, 2, 3, 4],

        lower=[2, 2, 2, 2],

        upper=[3, 3, 3, 3],

        nominal_coverage=0.50,
    )

    assert result["coverage"] == 0.50

    assert result["below_rate"] == 0.25

    assert result["above_rate"] == 0.25


def test_interval_boundary_included():

    result = interval_metrics(

        targets=[2, 5],

        lower=[2, 2],

        upper=[5, 5],

        nominal_coverage=0.80,
    )

    assert result["coverage"] == 1.0


def test_interval_width():

    result = interval_metrics(

        targets=[5, 5],

        lower=[2, 3],

        upper=[8, 7],

        nominal_coverage=0.80,
    )

    assert result["mean_width"] == 5.0


def test_interval_score_inside():

    result = interval_metrics(

        targets=[5],

        lower=[2],

        upper=[8],

        nominal_coverage=0.80,
    )

    assert result["interval_score"] == 6.0


def test_interval_score_outside():

    result = interval_metrics(

        targets=[10],

        lower=[2],

        upper=[8],

        nominal_coverage=0.80,
    )

    assert result[
        "interval_score"
    ] == pytest.approx(26.0)


def test_invalid_interval():

    with pytest.raises(ValueError):

        interval_metrics(

            targets=[5],

            lower=[8],

            upper=[2],

            nominal_coverage=0.80,
        )


# =====================================================
# QUANTILE EVALUATION
# =====================================================

def test_discrete_quantile_ties():

    predictions = np.full(
        (10, 5),
        5.0,
    )

    result = evaluate_quantiles(

        predictions=predictions,

        targets=[5] * 10,

        horizon=9,
    )

    assert result[
        "mean_quantile_calibration_error"
    ] == 0.0

    assert result[
        "mean_pinball_loss"
    ] == 0.0


def test_quantile_evaluation(
    calibration_data,
):

    predictions, targets, _ = (
        calibration_data
    )

    result = evaluate_quantiles(

        predictions,

        targets,

        horizon=45,
    )

    assert len(
        result["quantiles"]
    ) == 5

    assert set(
        result["intervals"]
    ) == {"50", "80"}


# =====================================================
# CONFORMAL CORRECTION
# =====================================================

def test_conformal_expansion():

    result = conformal_correction(

        targets=[10] * 10,

        lower=[2] * 10,

        upper=[7] * 10,

        nominal_coverage=0.80,
    )

    assert result == 3.0


def test_conformal_no_shrinkage():

    result = conformal_correction(

        targets=[5] * 10,

        lower=[2] * 10,

        upper=[8] * 10,

        nominal_coverage=0.80,
    )

    assert result == 0.0


def test_conformal_insufficient_sample():

    with pytest.raises(ValueError):

        conformal_correction(

            targets=[5],

            lower=[2],

            upper=[8],

            nominal_coverage=0.90,
        )


def test_weighted_conformal():

    result = conformal_correction(

        targets=[5, 10, 12],

        lower=[2, 2, 2],

        upper=[8, 8, 8],

        nominal_coverage=0.80,

        weights=[1, 1, 8],
    )

    assert result == 4.0


# =====================================================
# CALIBRATOR
# =====================================================

def test_unfitted_calibrator():

    model = DurationQuantileCalibrator(
        horizon=45
    )

    with pytest.raises(RuntimeError):

        model.predict_quantiles(
            [[1, 2, 3, 4, 5]]
        )


def test_calibrator_fitted(
    fitted_calibrator,
):

    assert fitted_calibrator.offsets_.shape == (
        5,
    )

    assert set(
        fitted_calibrator.interval_corrections_
    ) == {"50", "80"}


def test_insufficient_observations(
    calibration_data,
):

    predictions, targets, ids = (
        calibration_data
    )

    model = DurationQuantileCalibrator(

        horizon=45,

        min_observations=1000,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient calibration observations",
    ):

        model.fit(
            predictions,
            targets,
            ids,
        )


def test_insufficient_events(
    calibration_data,
):

    predictions, targets, _ = (
        calibration_data
    )

    model = DurationQuantileCalibrator(

        horizon=45,

        min_events=20,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient unique events",
    ):

        model.fit(

            predictions,

            targets,

            np.zeros(len(targets)),
        )


def test_calibrated_quantile_shape(
    fitted_calibrator,
    calibration_data,
):

    predictions = calibration_data[0]

    result = (
        fitted_calibrator.predict_quantiles(
            predictions
        )
    )

    assert result.shape == predictions.shape


def test_calibrated_quantile_order(
    fitted_calibrator,
    calibration_data,
):

    result = (
        fitted_calibrator.predict_quantiles(
            calibration_data[0]
        )
    )

    assert (
        np.diff(result, axis=1) >= 0
    ).all()


def test_calibrated_quantile_bounds(
    fitted_calibrator,
    calibration_data,
):

    result = (
        fitted_calibrator.predict_quantiles(
            calibration_data[0]
        )
    )

    assert (result >= 1).all()

    assert (result <= 45).all()


def test_conformal_interval_bounds(
    fitted_calibrator,
    calibration_data,
):

    result = (
        fitted_calibrator.predict_intervals(
            calibration_data[0]
        )
    )

    for interval in result.values():

        assert (
            interval["lower"] >= 1
        ).all()

        assert (
            interval["upper"] <= 45
        ).all()


def test_nested_intervals(
    fitted_calibrator,
    calibration_data,
):

    result = (
        fitted_calibrator.predict_intervals(
            calibration_data[0]
        )
    )

    assert (

        result["80"]["lower"]

        <= result["50"]["lower"]

    ).all()

    assert (

        result["80"]["upper"]

        >= result["50"]["upper"]

    ).all()


def test_conformal_intervals_integer(
    fitted_calibrator,
    calibration_data,
):

    result = (
        fitted_calibrator.predict_intervals(
            calibration_data[0]
        )
    )

    for interval in result.values():

        for key in ("lower", "upper"):

            values = interval[key]

            assert (
                values == np.floor(values)
            ).all()


def test_known_median_bias():

    targets = np.arange(
        10,
        30,
        dtype=float,
    )

    predictions = np.repeat(

        (targets + 3)[:, None],

        5,

        axis=1,
    )

    model = DurationQuantileCalibrator(

        horizon=45,

        min_observations=10,

        min_events=10,

    ).fit(

        predictions,

        targets,

        np.arange(len(targets)),
    )

    assert model.offsets_[2] == -3.0


# =====================================================
# PERSISTENCE
# =====================================================

def test_calibrator_persistence(
    fitted_calibrator,
    calibration_data,
    tmp_path,
):

    path = tmp_path / "calibrator.json"

    fitted_calibrator.save(path)

    restored = (
        DurationQuantileCalibrator.load(
            path
        )
    )

    predictions = calibration_data[0]

    np.testing.assert_allclose(

        fitted_calibrator.predict_quantiles(
            predictions
        ),

        restored.predict_quantiles(
            predictions
        ),
    )

    assert (

        restored.interval_corrections_

        == fitted_calibrator.interval_corrections_
    )


def test_invalid_saved_offsets(
    fitted_calibrator,
    tmp_path,
):

    path = tmp_path / "calibrator.json"

    fitted_calibrator.save(path)

    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    payload["offsets"] = [1, 2]

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        DurationQuantileCalibrator.load(
            path
        )


# =====================================================
# MODEL COMPARISON
# =====================================================

def test_positive_skill():

    assert loss_skill(
        0.8,
        1.0,
    ) == pytest.approx(0.20)


def test_zero_baseline_skill():

    assert np.isnan(
        loss_skill(0.0, 0.0)
    )


def test_calibration_comparison(
    fitted_calibrator,
    calibration_data,
):

    predictions, targets, ids = (
        calibration_data
    )

    result = compare_quantile_calibration(

        raw_predictions=predictions,

        targets=targets,

        event_ids=ids,

        calibrator=fitted_calibrator,
    )

    assert np.isfinite(
        result["pinball_skill"]
    )

    assert set(
        result["conformal_intervals"]
    ) == {"50", "80"}


def test_heldout_calibration(
    calibration_data,
):

    predictions, targets, ids = (
        calibration_data
    )

    split = 200

    model = DurationQuantileCalibrator(

        horizon=45,

        min_observations=50,

        min_events=20,

    ).fit(

        predictions[:split],

        targets[:split],

        ids[:split],
    )

    result = compare_quantile_calibration(

        raw_predictions=predictions[split:],

        targets=targets[split:],

        event_ids=ids[split:],

        calibrator=model,
    )

    assert result["unique_events"] == 200

    assert np.isfinite(
        result["pinball_skill"]
    )

    assert np.isfinite(

        result["conformal_intervals"]["80"][
            "interval_score"
        ]
    )


def test_confirmation_target(
    calibration_data,
):

    predictions, targets, ids = (
        calibration_data
    )

    model = DurationQuantileCalibrator(

        horizon=45,

        target="confirmation",

    ).fit(

        predictions,

        targets,

        ids,
    )

    assert model.target == "confirmation"
