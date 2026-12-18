import numpy as np
from sklearn.metrics import average_precision_score

from ml.swing_classifier.hierarchical_evaluate import _binary_metrics
from ml.swing_classifier.multi_horizon.calibrate import (
    PlattCalibrator,
    fit_horizon_calibrators,
    hazard_accumulation_max_error,
    transform_horizon_scores,
)
from ml.swing_classifier.multi_horizon.diagnostics import verify_pr_auc_consistency


def test_pr_auc_matches_sklearn():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, size=400)
    scores = rng.random(400)
    metrics = _binary_metrics(y, scores)
    expected = average_precision_score(y, np.clip(scores, 1e-15, 1 - 1e-15))
    assert metrics["pr_auc_sklearn"] == expected
    assert abs(metrics["pr_auc_trap"] - expected) < 0.02
    assert metrics["event_prevalence"] == float(y.mean())
    checks = verify_pr_auc_consistency([metrics | {"horizon": 9}])
    assert checks[0]["within_tolerance"]


def test_platt_horizon_calibrators_reduce_extremes():
    raw_cal = np.array([[0.05, 0.9], [0.1, 0.85], [0.02, 0.95], [0.08, 0.88]])
    y_by_h = {
        3: np.array([0, 0, 0, 1]),
        6: np.array([1, 1, 0, 1]),
    }
    calibrators = fit_horizon_calibrators((3, 6), raw_cal, y_by_h, method="platt")
    adjusted = transform_horizon_scores(calibrators, raw_cal)
    assert np.all(adjusted >= 0.0) and np.all(adjusted <= 1.0)
    assert isinstance(calibrators.per_horizon[0], PlattCalibrator)


def test_hazard_accumulation_is_near_zero():
    hazard = np.array([0.1, 0.2, 0.05, 0.3])
    assert hazard_accumulation_max_error(hazard) < 1e-12