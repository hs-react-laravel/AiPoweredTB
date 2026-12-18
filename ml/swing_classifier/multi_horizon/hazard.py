"""Experiment 1.1.6-C — discrete-time hazard (survival) event model."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.swing_classifier.event_classifier import default_event_params
from ml.swing_classifier.multi_horizon.calibrate import (
    calibrated_hazard_distribution,
    fit_hazard_platt_calibrator,
    hazard_accumulation_max_error,
)
from ml.swing_classifier.multi_horizon.distribution import cumulative_at_horizons, hazard_to_distribution
from ml.swing_classifier.multi_horizon.evaluate import evaluate_horizon_probabilities
from ml.swing_classifier.multi_horizon.labels import build_horizon_target, survival_observations


TIME_FEATURE_COLUMNS = (
    "future_step",
    "future_step_ratio",
    "future_step_log",
)


def make_time_features(steps: np.ndarray, max_horizon: int) -> pd.DataFrame:
    steps = np.asarray(steps, dtype=np.float64)
    horizon = max(int(max_horizon), 1)
    return pd.DataFrame(
        {
            "future_step": steps,
            "future_step_ratio": steps / float(horizon),
            "future_step_log": np.log1p(steps),
        }
    )


def build_hazard_dataset(
    frame: pd.DataFrame,
    mask: np.ndarray,
    *,
    feature_names: tuple[str, ...],
    max_horizon: int,
    max_expanded_rows: int = 2_000_000,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Person-period expansion for swing confirmation hazards."""

    subset = frame.loc[mask].reset_index(drop=True)
    confirm_bars = subset["confirm_bars"].to_numpy(dtype=np.int64)
    durations, events = survival_observations(confirm_bars, max_horizon)
    expanded_rows = int(durations.sum())
    if expanded_rows > max_expanded_rows:
        raise MemoryError(f"hazard expansion requires {expanded_rows:,} rows; limit is {max_expanded_rows:,}")
    observation_ids = np.repeat(np.arange(len(subset)), durations)
    offsets = np.cumsum(durations) - durations
    steps = np.arange(expanded_rows) - np.repeat(offsets, durations) + 1
    event_target = np.zeros(expanded_rows, dtype=np.int64)
    event_idx = np.cumsum(durations) - 1
    event_target[event_idx] = events.astype(np.int64)
    base = subset.iloc[observation_ids].reset_index(drop=True)
    expanded = pd.concat([base, make_time_features(steps, max_horizon)], axis=1)
    columns = tuple(feature_names) + TIME_FEATURE_COLUMNS
    return expanded, event_target


def train_hazard_classifier(
    frame: pd.DataFrame,
    masks: dict[str, np.ndarray],
    horizons: tuple[int, ...],
    *,
    feature_names: tuple[str, ...],
    scale_name: str,
    seed: int,
    max_class_weight: float,
    fit_booster,
    best_iteration,
    class_weights_fn,
    use_class_weight: bool = True,
    calibration_method: str = "monotonic",
) -> dict[str, Any]:
    max_horizon = max(int(value) for value in horizons)
    columns = tuple(feature_names) + TIME_FEATURE_COLUMNS
    fit_frame, y_fit = build_hazard_dataset(frame, masks["fit"], feature_names=feature_names, max_horizon=max_horizon)
    val_frame, y_val = build_hazard_dataset(
        frame, masks["validation"], feature_names=feature_names, max_horizon=max_horizon
    )
    settings = default_event_params(scale_name, seed=seed)
    rounds = int(settings.pop("_n_estimators", 800))
    weights = class_weights_fn(y_fit, n_class=2, cap=max_class_weight) if use_class_weight else None
    booster = fit_booster(
        fit_frame.loc[:, list(columns)].to_numpy(dtype=np.float64),
        y_fit,
        val_frame.loc[:, list(columns)].to_numpy(dtype=np.float64),
        y_val,
        weights,
        settings=settings,
        n_estimators=rounds,
        feature_names=columns,
    )
    iteration = best_iteration(booster, rounds)

    hazard_calibrator = None
    if calibration_method == "hazard":
        cal_fit, y_cal_fit = build_hazard_dataset(
            frame, masks["calibration"], feature_names=feature_names, max_horizon=max_horizon
        )
        cal_hazard = np.clip(
            np.asarray(
                booster.predict(cal_fit.loc[:, list(columns)].to_numpy(dtype=np.float64), num_iteration=iteration),
                dtype=np.float64,
            ),
            0.0,
            1.0,
        )
        hazard_calibrator = fit_hazard_platt_calibrator(cal_hazard, y_cal_fit)

    def _row_cumulative(subset: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n_rows = len(subset)
        cumulative = np.zeros((n_rows, max_horizon), dtype=np.float64)
        accumulation_error = np.zeros(n_rows, dtype=np.float64)
        for row in range(n_rows):
            static = pd.concat([subset.iloc[[row]]] * max_horizon, ignore_index=True)
            static = pd.concat(
                [static.reset_index(drop=True), make_time_features(np.arange(1, max_horizon + 1), max_horizon)],
                axis=1,
            )
            hazard = np.clip(
                np.asarray(
                    booster.predict(static.loc[:, list(columns)].to_numpy(dtype=np.float64), num_iteration=iteration),
                    dtype=np.float64,
                ),
                0.0,
                1.0,
            )
            if hazard_calibrator is not None:
                dist = calibrated_hazard_distribution(hazard, hazard_calibrator)
            else:
                dist = hazard_to_distribution(hazard)
            cumulative[row] = dist["cumulative"]
            accumulation_error[row] = hazard_accumulation_max_error(
                hazard if hazard_calibrator is None else np.clip(hazard_calibrator.transform(hazard), 0.0, 1.0)
            )
        return cumulative, accumulation_error

    test_subset = frame.loc[masks["test"]].reset_index(drop=True)
    n_test = len(test_subset)
    step_cumulative, accumulation_error = _row_cumulative(test_subset)
    horizon_axis = np.asarray(horizons, dtype=int)
    event_by_horizon = np.stack(
        [cumulative_at_horizons(step_cumulative[row], horizon_axis) for row in range(n_test)],
        axis=0,
    )

    confirm_bars = test_subset["confirm_bars"].to_numpy(dtype=np.int64)
    metrics: list[dict] = []
    for index, horizon in enumerate(horizons):
        y_true = build_horizon_target(confirm_bars, horizon)
        prob = event_by_horizon[:, index]
        row = {"horizon": int(horizon), **evaluate_horizon_probabilities(y_true, prob), "calibrated": True}
        if calibration_method == "hazard":
            row["calibration_method"] = "hazard"
        metrics.append(row)

    payload: dict[str, Any] = {
        "variant": "C",
        "horizons": list(horizons),
        "booster": booster,
        "iteration": iteration,
        "max_horizon": max_horizon,
        "feature_columns": list(columns),
        "horizon_metrics_calibrated": metrics,
        "test_corrected_matrix": event_by_horizon,
    }
    if accumulation_error.size:
        payload["hazard_accumulation_max_error"] = float(np.max(accumulation_error))
        payload["hazard_accumulation_mean_error"] = float(np.mean(accumulation_error))
    if hazard_calibrator is not None:
        payload["hazard_calibrator"] = {
            "coef": hazard_calibrator.coef,
            "intercept": hazard_calibrator.intercept,
        }
    return payload