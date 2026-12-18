"""Shared post-training scoring and calibration for multi-horizon heads."""

from __future__ import annotations

from typing import Any

import numpy as np

from ml.swing_classifier.multi_horizon.calibrate import (
    finalize_cumulative_probabilities,
    fit_horizon_calibrators,
    transform_horizon_scores,
)
from ml.swing_classifier.multi_horizon.evaluate import evaluate_horizon_probabilities


def score_horizon_matrices(
    horizons: tuple[int, ...],
    targets: dict[int, np.ndarray],
    masks: dict[str, np.ndarray],
    *,
    raw_test_matrix: np.ndarray,
    raw_calibration_matrix: np.ndarray | None,
    calibration_method: str,
) -> dict[str, Any]:
    """Calibrate test probabilities and emit per-horizon metric tables."""

    ordered = np.asarray(horizons, dtype=float)
    y_cal_by_h = {int(h): targets[int(h)][masks["calibration"]] for h in horizons}
    y_test_by_h = {int(h): targets[int(h)][masks["test"]] for h in horizons}

    horizon_metrics: list[dict] = []
    for index, horizon in enumerate(horizons):
        y_test = y_test_by_h[int(horizon)]
        horizon_metrics.append(
            {
                "horizon": int(horizon),
                **evaluate_horizon_probabilities(y_test, raw_test_matrix[:, index]),
            }
        )

    calibrators = None
    if calibration_method in ("platt", "isotonic") and raw_calibration_matrix is not None:
        calibrators = fit_horizon_calibrators(
            horizons,
            raw_calibration_matrix,
            y_cal_by_h,
            method=calibration_method,
        )
        probability_matrix = transform_horizon_scores(calibrators, raw_test_matrix)
        probability_matrix = finalize_cumulative_probabilities(
            ordered,
            probability_matrix,
            monotonic=calibration_method != "none",
        )
        calibration_label = calibration_method
    else:
        probability_matrix = finalize_cumulative_probabilities(
            ordered,
            raw_test_matrix,
            monotonic=calibration_method != "none",
        )
        calibration_label = "monotonic" if calibration_method != "none" else "none"

    horizon_metrics_calibrated: list[dict] = []
    for index, horizon in enumerate(horizons):
        y_test = y_test_by_h[int(horizon)]
        metrics = evaluate_horizon_probabilities(
            y_test,
            probability_matrix[:, index],
            horizons=ordered,
            raw_probabilities=raw_test_matrix,
        )
        metrics["horizon"] = int(horizon)
        metrics["calibrated"] = True
        metrics["calibration_method"] = calibration_label
        horizon_metrics_calibrated.append(metrics)

    payload: dict[str, Any] = {
        "horizon_metrics": horizon_metrics,
        "horizon_metrics_calibrated": horizon_metrics_calibrated,
        "test_raw_matrix": raw_test_matrix,
        "test_corrected_matrix": probability_matrix,
    }
    if calibrators is not None:
        payload["horizon_calibrators"] = calibrators
    return payload