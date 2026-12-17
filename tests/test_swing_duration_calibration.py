
from __future__ import annotations

import json

import numpy as np
import pytest

from ml.swing_duration.calibration import (
    validate_probabilities,
    validate_binary_outcomes,
    validate_calibration_weights,
    validate_cumulative_probabilities,
    effective_sample_size,
    cumulative_probabilities_to_hazards,
    reliability_diagram,
    calibration_metrics,
    horizon_calibration,
    SurvivalProbabilityCalibrator,
    compare_calibration,
)

from ml.swing_duration.survival import (
    hazards_to_event_probability,
)

from ml.swing_duration.ipcw import (
    CensoringDistribution,
)


# =====================================================
# FIXTURES
# =====================================================

@pytest.fixture
def calibration_data():

    rng = np.random.default_rng(42)

    n = 400
    horizon = 5

    true_hazards = rng.uniform(
        0.03,
        0.35,
        size=(n, 1),
    )

    # Deliberately overconfident model.

    raw_hazards = np.repeat(
        np.minimum(
            true_hazards * 1.7,
            0.95,
        ),
        horizon,
        axis=1,
    )

    event_times = rng.geometric(
        true_hazards[:, 0]
    )

    durations = np.minimum(
        event_times,
        horizon,
    )

    events = (
        event_times <= horizon
    ).astype(int)

    censoring = CensoringDistribution(
        horizon
    ).fit(
        durations=durations,
        events=events,
    )

    return (
        raw_hazards,
        durations,
        events,
        censoring,
    )


@pytest.fixture
def fitted_calibrator(calibration_data):

    hazards, durations, events, censoring = (
        calibration_data
    )

    return SurvivalProbabilityCalibrator(
        horizon=5,
        min_effective_sample_size=20,
        min_observations=50,
        min_class_count=10,
    ).fit(
        hazards=hazards,
        durations=durations,
        events=events,
        censoring=censoring,
        checkpoints=[1, 3, 5],
    )


# =====================================================
# VALIDATION
# =====================================================

def test_invalid_probabilities():

    with pytest.raises(ValueError):
        validate_probabilities([0.1, 1.2])


def test_nonfinite_probabilities():

    with pytest.raises(ValueError):
        validate_probabilities([0.1, np.nan])


def test_invalid_outcomes():

    with pytest.raises(ValueError):
        validate_binary_outcomes([0, 1, 2])


def test_invalid_weights():

    with pytest.raises(ValueError):
        validate_calibration_weights(
            [1, -1],
            2,
        )


def test_zero_weights():

    with pytest.raises(ValueError):
        validate_calibration_weights(
            [0, 0],
            2,
        )


def test_effective_sample_size():

    assert effective_sample_size(
        [1, 1, 1, 1]
    ) == pytest.approx(4.0)


def test_effective_sample_size_unequal():

    assert effective_sample_size(
        [1, 3]
    ) == pytest.approx(1.6)


# =====================================================
# CUMULATIVE PROBABILITIES
# =====================================================

def test_nonmonotonic_cumulative():

    with pytest.raises(ValueError):

        validate_cumulative_probabilities(
            [0.2, 0.5, 0.3]
        )


def test_cumulative_to_hazards():

    hazards = (
        cumulative_probabilities_to_hazards(
            [0.1, 0.28, 0.496]
        )
    )

    np.testing.assert_allclose(
        hazards,
        [0.1, 0.2, 0.3],
    )


def test_probability_round_trip():

    original = np.array([
        [0.1, 0.2, 0.3],
        [0.2, 0.3, 0.4],
    ])

    probabilities = (
        hazards_to_event_probability(
            original
        )
    )

    restored = (
        cumulative_probabilities_to_hazards(
            probabilities
        )
    )

    np.testing.assert_allclose(
        restored,
        original,
    )


def test_certain_event_conversion():

    result = (
        cumulative_probabilities_to_hazards(
            [0.2, 1.0, 1.0]
        )
    )

    np.testing.assert_allclose(
        result,
        [0.2, 1.0, 0.0],
    )


def test_zero_probability_conversion():

    result = (
        cumulative_probabilities_to_hazards(
            [0.0, 0.0, 0.0]
        )
    )

    np.testing.assert_array_equal(
        result,
        [0.0, 0.0, 0.0],
    )


# =====================================================
# RELIABILITY DIAGRAM
# =====================================================

def test_reliability_bin_count():

    result = reliability_diagram(
        probabilities=[0.1, 0.5, 0.9],
        outcomes=[0, 1, 1],
        n_bins=5,
    )

    assert len(result) == 5

    assert sum(
        row["count"] for row in result
    ) == 3


def test_probability_one_last_bin():

    result = reliability_diagram(
        probabilities=[1.0],
        outcomes=[1],
        n_bins=10,
    )

    assert result[-1]["count"] == 1


def test_empty_bins():

    result = reliability_diagram(
        probabilities=[0.1],
        outcomes=[0],
        n_bins=10,
    )

    assert result[-1]["count"] == 0

    assert np.isnan(
        result[-1]["mean_prediction"]
    )


def test_zero_weight_excluded():

    result = reliability_diagram(
        probabilities=[0.2, 0.2],
        outcomes=[0, 1],
        weights=[1, 0],
        n_bins=5,
    )

    populated = [
        row for row in result
        if row["count"] > 0
    ]

    assert populated[0]["count"] == 1

    assert (
        populated[0]["observed_frequency"]
        == 0.0
    )


# =====================================================
# CALIBRATION METRICS
# =====================================================

def test_perfect_calibration():

    result = calibration_metrics(
        probabilities=[0.5, 0.5],
        outcomes=[0, 1],
    )

    assert result["ece"] == 0.0

    assert result["mce"] == 0.0

    assert result["bias"] == 0.0


def test_overconfidence():

    result = calibration_metrics(
        probabilities=[0.8, 0.8],
        outcomes=[0, 1],
    )

    assert result["bias"] == pytest.approx(
        0.3
    )

    assert result["ece"] == pytest.approx(
        0.3
    )


def test_underconfidence():

    result = calibration_metrics(
        probabilities=[0.2, 0.2],
        outcomes=[0, 1],
    )

    assert result["bias"] == pytest.approx(
        -0.3
    )


def test_weighted_calibration():

    result = calibration_metrics(
        probabilities=[0.5, 0.5],
        outcomes=[0, 1],
        weights=[1, 3],
    )

    assert result[
        "observed_frequency"
    ] == pytest.approx(0.75)

    assert result["ece"] == pytest.approx(
        0.25
    )


# =====================================================
# HORIZON CALIBRATION
# =====================================================

def test_horizon_calibration(
    calibration_data,
):

    hazards, durations, events, censoring = (
        calibration_data
    )

    result = horizon_calibration(
        hazards,
        durations,
        events,
        step=5,
        censoring=censoring,
    )

    assert result["supported"]

    assert np.isfinite(result["ece"])


def test_horizon_excludes_early_censoring():

    censoring = CensoringDistribution(
        horizon=3
    ).fit(
        durations=[1, 3, 3],
        events=[0, 0, 0],
    )

    result = horizon_calibration(
        hazards=np.full((3, 3), 0.2),
        durations=[1, 3, 2],
        events=[0, 0, 1],
        step=3,
        censoring=censoring,
    )

    assert result["known_count"] == 2


def test_unsupported_horizon():

    censoring = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[1, 1],
        events=[0, 0],
    )

    result = horizon_calibration(
        hazards=[[0.2] * 5],
        durations=[5],
        events=[0],
        step=5,
        censoring=censoring,
    )

    assert not result["supported"]

    assert np.isnan(result["ece"])


def test_insufficient_effective_sample_size(
    calibration_data,
):

    hazards, durations, events, censoring = (
        calibration_data
    )

    result = horizon_calibration(
        hazards,
        durations,
        events,
        step=5,
        censoring=censoring,
        min_effective_sample_size=10000,
    )

    assert not result["supported"]


# =====================================================
# CALIBRATOR
# =====================================================

def test_unfitted_calibrator():

    model = SurvivalProbabilityCalibrator(5)

    with pytest.raises(RuntimeError):

        model.predict_probabilities(
            [[0.2] * 5]
        )


def test_calibrator_fitted(
    fitted_calibrator,
):

    assert (
        fitted_calibrator.x_thresholds_
        is not None
    )

    assert (
        fitted_calibrator.y_thresholds_
        is not None
    )


def test_calibrated_prediction_shape(
    fitted_calibrator,
    calibration_data,
):

    hazards = calibration_data[0]

    predictions = (
        fitted_calibrator.predict_probabilities(
            hazards
        )
    )

    assert predictions.shape == hazards.shape


def test_calibrated_probabilities_bounded(
    fitted_calibrator,
    calibration_data,
):

    predictions = (
        fitted_calibrator.predict_probabilities(
            calibration_data[0]
        )
    )

    assert (predictions >= 0).all()

    assert (predictions <= 1).all()


def test_calibrated_probabilities_monotonic(
    fitted_calibrator,
    calibration_data,
):

    predictions = (
        fitted_calibrator.predict_probabilities(
            calibration_data[0]
        )
    )

    assert (
        np.diff(
            predictions,
            axis=1,
        ) >= -1e-12
    ).all()


def test_calibrated_hazard_round_trip(
    fitted_calibrator,
    calibration_data,
):

    hazards = calibration_data[0]

    calibrated_hazards = (
        fitted_calibrator.predict_hazards(
            hazards
        )
    )

    restored = (
        hazards_to_event_probability(
            calibrated_hazards
        )
    )

    expected = (
        fitted_calibrator.predict_probabilities(
            hazards
        )
    )

    np.testing.assert_allclose(
        restored,
        expected,
        atol=1e-12,
    )


def test_calibrator_insufficient_observations(
    calibration_data,
):

    hazards, durations, events, censoring = (
        calibration_data
    )

    model = SurvivalProbabilityCalibrator(
        horizon=5,
        min_observations=10000,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient calibration observations",
    ):

        model.fit(
            hazards,
            durations,
            events,
            censoring,
        )


def test_calibrator_horizon_mismatch(
    fitted_calibrator,
):

    with pytest.raises(ValueError):

        fitted_calibrator.predict_probabilities(
            [[0.2, 0.3]]
        )


def test_calibrator_class_support():

    censoring = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[5] * 100,
        events=[0] * 100,
    )

    model = SurvivalProbabilityCalibrator(
        horizon=5,
        min_observations=10,
        min_effective_sample_size=10,
    )

    with pytest.raises(
        ValueError,
        match="class support",
    ):

        model.fit(
            hazards=np.full((100, 5), 0.2),
            durations=[5] * 100,
            events=[0] * 100,
            censoring=censoring,
        )


def test_calibrator_unsupported_step():

    censoring = CensoringDistribution(
        horizon=5
    ).fit(
        durations=[1] * 100,
        events=[0] * 100,
    )

    model = SurvivalProbabilityCalibrator(
        horizon=5,
        min_observations=10,
        min_effective_sample_size=10,
    )

    with pytest.raises(
        ValueError,
        match="Unsupported calibration step",
    ):

        model.fit(
            hazards=np.full((100, 5), 0.2),
            durations=[5] * 100,
            events=[0] * 100,
            censoring=censoring,
            checkpoints=[5],
        )


def test_calibrator_metadata(
    fitted_calibrator,
):

    info = fitted_calibrator.training_info

    assert info["observations"] == 400

    assert info["pooled_rows"] == 1200

    assert len(info["checkpoints"]) == 3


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
        SurvivalProbabilityCalibrator.load(
            path
        )
    )

    hazards = calibration_data[0]

    np.testing.assert_allclose(

        fitted_calibrator.predict_probabilities(
            hazards
        ),

        restored.predict_probabilities(
            hazards
        ),
    )


def test_invalid_saved_thresholds(
    fitted_calibrator,
    tmp_path,
):

    path = tmp_path / "calibrator.json"

    fitted_calibrator.save(path)

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    payload["x_thresholds"] = [0.5, 0.2]
    payload["y_thresholds"] = [0.2, 0.8]

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        SurvivalProbabilityCalibrator.load(
            path
        )


# =====================================================
# COMPARISON
# =====================================================

def test_identical_calibration_comparison(
    calibration_data,
):

    hazards, durations, events, censoring = (
        calibration_data
    )

    result = compare_calibration(
        raw_hazards=hazards,
        calibrated_hazards=hazards,
        durations=durations,
        events=events,
        censoring=censoring,
    )

    assert result[
        "mean_ece_improvement"
    ] == pytest.approx(0.0)

    assert result[
        "integrated_brier_skill"
    ] == pytest.approx(0.0)


def test_calibration_comparison(
    fitted_calibrator,
    calibration_data,
):

    hazards, durations, events, censoring = (
        calibration_data
    )

    calibrated = (
        fitted_calibrator.predict_hazards(
            hazards
        )
    )

    result = compare_calibration(
        raw_hazards=hazards,
        calibrated_hazards=calibrated,
        durations=durations,
        events=events,
        censoring=censoring,
        checkpoints=[1, 3, 5],
    )

    assert result["calibration_complete"]

    assert result[
        "supported_checkpoints"
    ] == 3

    assert np.isfinite(
        result["integrated_brier_skill"]
    )


def test_comparison_shape_mismatch(
    calibration_data,
):

    hazards, durations, events, censoring = (
        calibration_data
    )

    with pytest.raises(ValueError):

        compare_calibration(
            raw_hazards=hazards,
            calibrated_hazards=hazards[:, :3],
            durations=durations,
            events=events,
            censoring=censoring,
        )


def test_heldout_synthetic_calibration(
    calibration_data,
):

    hazards, durations, events, _ = (
        calibration_data
    )

    split = 200

    censoring = CensoringDistribution(
        horizon=5
    ).fit(
        durations=durations[:split],
        events=events[:split],
    )

    calibrator = SurvivalProbabilityCalibrator(
        horizon=5,
        min_observations=50,
        min_effective_sample_size=20,
        min_class_count=10,
    ).fit(
        hazards=hazards[:split],
        durations=durations[:split],
        events=events[:split],
        censoring=censoring,
        checkpoints=[1, 3, 5],
    )

    raw = hazards[split:]

    calibrated = calibrator.predict_hazards(
        raw
    )

    result = compare_calibration(
        raw_hazards=raw,
        calibrated_hazards=calibrated,
        durations=durations[split:],
        events=events[split:],
        censoring=censoring,
        checkpoints=[1, 3, 5],
    )

    assert result["calibration_complete"]

    assert np.isfinite(
        result["mean_ece_improvement"]
    )

    assert np.isfinite(
        result["integrated_brier_skill"]
    )
