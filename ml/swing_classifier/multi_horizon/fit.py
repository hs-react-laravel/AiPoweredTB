"""Train multi-horizon event models for one scale inside ``_train_scale``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.swing_classifier.calibrate import CLASS_INDEX, NAMED_RELATIONS
from ml.swing_classifier.multi_horizon.config import (
    REFERENCE_HORIZON_INDEX,
    horizon_grid,
    reference_horizon,
)
from ml.swing_classifier.multi_horizon.dataset import labeled_event_rows
from ml.swing_classifier.multi_horizon.diagnostics import (
    event_prevalence_by_horizon,
    structural_integration_report,
    verify_pr_auc_consistency,
)
from ml.swing_classifier.multi_horizon.distribution import combine_event_with_structure
from ml.swing_classifier.multi_horizon.evaluate import evaluate_horizon_probabilities
from ml.swing_classifier.multi_horizon.hazard import train_hazard_classifier
from ml.swing_classifier.multi_horizon.independent import train_independent_horizons
from ml.swing_classifier.multi_horizon.shared import train_shared_horizon_classifier
from ml.swing_classifier.train import SwingClock, SwingParams


def _named_class_indices() -> tuple[int, ...]:
    return tuple(CLASS_INDEX[name] for name in NAMED_RELATIONS)


def fit_multi_horizon_for_scale(
    labeled: pd.DataFrame,
    masks: dict[str, np.ndarray],
    clock: SwingClock,
    params: SwingParams,
    *,
    scale_name: str,
    feature_names: tuple[str, ...],
    coverage_horizon: int,
    series_length: int,
    y_test: np.ndarray,
    five_class_test: np.ndarray,
    hierarchical_event_test: np.ndarray | None,
) -> dict[str, Any]:
    from ml.swing_classifier.calibrate import class_weights
    from ml.swing_classifier.train import _best_iteration, _fit_binary_booster_settings

    variant = params.multi_horizon_variant if params.multi_horizon_event else "A"
    grid_scale = float(getattr(params, "horizon_grid_scale", 1.0))
    horizons = horizon_grid(scale_name, coverage_horizon, grid_scale=grid_scale)
    ref_h = reference_horizon(scale_name, coverage_horizon, grid_scale=grid_scale)
    calibration_method = params.multi_horizon_calibration

    event_frame, observation_ok = labeled_event_rows(
        labeled,
        clock.next_confirm,
        clock.next_type,
        horizons,
        series_length,
    )
    aligned_masks = {name: masks[name] & observation_ok for name in masks}
    event_frame = event_frame.loc[observation_ok].reset_index(drop=True)
    for name in aligned_masks:
        aligned_masks[name] = np.asarray(aligned_masks[name][observation_ok], dtype=bool)

    test_obs = np.asarray(observation_ok[masks["test"]], dtype=bool)
    y_test = np.asarray(y_test, dtype=np.int64)[test_obs]
    five_class_test = np.asarray(five_class_test, dtype=np.float64)[test_obs]
    if hierarchical_event_test is not None:
        hierarchical_event_test = np.asarray(hierarchical_event_test, dtype=np.float64)[test_obs]

    def fit_booster(x_fit, y_fit, x_val, y_val, weights, *, settings, n_estimators, feature_names):
        return _fit_binary_booster_settings(
            x_fit,
            y_fit,
            x_val,
            y_val,
            params,
            weights,
            feature_names=feature_names,
            settings=settings,
            n_estimators=n_estimators,
        )

    trainer_common = dict(
        frame=event_frame,
        masks=aligned_masks,
        horizons=horizons,
        feature_names=feature_names,
        scale_name=scale_name,
        seed=params.seed,
        max_class_weight=params.max_class_weight,
        fit_booster=fit_booster,
        best_iteration=_best_iteration,
        class_weights_fn=class_weights,
        use_class_weight=params.event_head_class_weight,
        calibration_method=calibration_method,
    )
    if variant == "B":
        payload = train_shared_horizon_classifier(**trainer_common, reference_horizon=ref_h)
    elif variant == "C":
        payload = train_hazard_classifier(**trainer_common)
    else:
        payload = train_independent_horizons(**trainer_common)

    ref_index = REFERENCE_HORIZON_INDEX
    if horizons[ref_index] != ref_h:
        raise ValueError(
            f"reference horizon {ref_h} does not match grid slot H3 {horizons[ref_index]} for {scale_name}"
        )
    p_event = payload["test_corrected_matrix"][:, ref_index]
    y_event = (y_test != CLASS_INDEX["no_swing"]).astype(np.int64)
    ref_metrics = evaluate_horizon_probabilities(y_event, p_event)
    ref_metrics["horizon"] = int(ref_h)
    payload["reference_horizon_metrics"] = ref_metrics

    hier_event_ll = None
    if hierarchical_event_test is not None and hierarchical_event_test.shape[0] == p_event.shape[0]:
        hier_event_ll = float(
            -np.mean(
                y_event * np.log(np.clip(hierarchical_event_test, 1e-15, 1.0))
                + (1 - y_event) * np.log(np.clip(1.0 - hierarchical_event_test, 1e-15, 1.0))
            )
        )
        payload["reference_vs_hierarchical_event_log_loss"] = hier_event_ll

    named_indices = _named_class_indices()
    combined = combine_event_with_structure(
        five_class_test,
        p_event,
        named_indices=named_indices,
        no_swing_index=CLASS_INDEX["no_swing"],
    )
    from ml.swing_classifier.evaluate import log_loss

    payload["reference_combined_log_loss"] = float(log_loss(y_test, combined))
    payload["reference_combined_five_class_log_loss_flat"] = float(log_loss(y_test, five_class_test))

    report: dict[str, Any] = {
        "variant": variant,
        "horizons": list(horizons),
        "reference_horizon": int(ref_h),
        "calibration_method": calibration_method,
        "horizon_metrics": payload.get("horizon_metrics", []),
        "horizon_metrics_calibrated": payload.get("horizon_metrics_calibrated", []),
        "reference_horizon_metrics": ref_metrics,
        "reference_combined_log_loss": payload["reference_combined_log_loss"],
        "reference_combined_five_class_log_loss_flat": payload["reference_combined_five_class_log_loss_flat"],
    }
    if payload.get("hazard_accumulation_max_error") is not None:
        report["hazard_accumulation_max_error"] = payload["hazard_accumulation_max_error"]
        report["hazard_accumulation_mean_error"] = payload.get("hazard_accumulation_mean_error")

    if params.multi_horizon_diagnostics:
        report["event_prevalence_by_horizon"] = event_prevalence_by_horizon(
            event_frame["confirm_bars"].to_numpy(dtype=np.int64),
            horizons,
            aligned_masks,
        )
        check_rows = report["horizon_metrics_calibrated"] or report["horizon_metrics"]
        report["pr_auc_verification"] = verify_pr_auc_consistency(check_rows)

    if params.multi_horizon_integration_report:
        report["structural_integration"] = structural_integration_report(
            y_test,
            combined_log_loss=payload["reference_combined_log_loss"],
            flat_five_class_log_loss=payload["reference_combined_five_class_log_loss_flat"],
            mh_event_log_loss=float(ref_metrics["log_loss"]),
            hierarchical_event_log_loss=hier_event_ll,
            reference_horizon=ref_h,
        )

    return {
        "variant": variant,
        "horizons": list(horizons),
        "reference_horizon": int(ref_h),
        "report": report,
        "artifacts": payload,
    }