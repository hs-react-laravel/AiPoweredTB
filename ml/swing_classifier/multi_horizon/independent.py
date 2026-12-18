"""Experiment 1.1.6-A — independent binary classifiers per horizon."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.swing_classifier.event_classifier import default_event_params
from ml.swing_classifier.multi_horizon.calibrate import apply_horizon_isotonic
from ml.swing_classifier.multi_horizon.dataset import targets_for_horizons
from ml.swing_classifier.multi_horizon.evaluate import evaluate_horizon_probabilities


def _matrix(frame: pd.DataFrame, feature_names: tuple[str, ...]) -> np.ndarray:
    return frame.loc[:, list(feature_names)].to_numpy(dtype=np.float64)


def train_independent_horizons(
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
) -> dict[str, Any]:
    """Fit one binary model per horizon; return boosters and test metrics."""

    confirm_bars = frame["confirm_bars"].to_numpy(dtype=np.int64)
    targets = targets_for_horizons(confirm_bars, horizons)
    boosters: dict[int, lgb.Booster] = {}
    iterations: dict[int, int] = {}
    horizon_metrics_raw: list[dict] = []
    test_raw_by_h: dict[int, np.ndarray] = {}

    for horizon in horizons:
        y_fit = targets[horizon][masks["fit"]]
        y_validation = targets[horizon][masks["validation"]]
        weights = class_weights_fn(y_fit, n_class=2, cap=max_class_weight)
        settings = default_event_params(scale_name, seed=seed)
        rounds = int(settings.pop("_n_estimators", 800))
        booster = fit_booster(
            _matrix(frame.loc[masks["fit"]], feature_names),
            y_fit,
            _matrix(frame.loc[masks["validation"]], feature_names),
            y_validation,
            weights,
            settings=settings,
            n_estimators=rounds,
            feature_names=feature_names,
        )
        iteration = best_iteration(booster, rounds)
        boosters[int(horizon)] = booster
        iterations[int(horizon)] = iteration

        x_test = _matrix(frame.loc[masks["test"]], feature_names)
        raw = np.clip(
            np.asarray(booster.predict(x_test, num_iteration=iteration), dtype=np.float64),
            0.0,
            1.0,
        )
        test_raw_by_h[int(horizon)] = raw
        y_test = targets[horizon][masks["test"]]
        horizon_metrics_raw.append(
            {
                "horizon": int(horizon),
                **evaluate_horizon_probabilities(y_test, raw),
            }
        )

    ordered = np.asarray(horizons, dtype=float)
    raw_matrix = np.column_stack([test_raw_by_h[int(h)] for h in horizons])
    corrected_matrix = apply_horizon_isotonic(ordered, raw_matrix, per_row=True)
    horizon_metrics_calibrated: list[dict] = []
    for index, horizon in enumerate(horizons):
        y_test = targets[horizon][masks["test"]]
        metrics = evaluate_horizon_probabilities(
            y_test,
            corrected_matrix[:, index],
            horizons=ordered,
            raw_probabilities=raw_matrix,
        )
        metrics["horizon"] = int(horizon)
        metrics["calibrated"] = True
        horizon_metrics_calibrated.append(metrics)

    return {
        "variant": "A",
        "horizons": list(horizons),
        "boosters": boosters,
        "iterations": iterations,
        "horizon_metrics": horizon_metrics_raw,
        "horizon_metrics_calibrated": horizon_metrics_calibrated,
        "test_raw_matrix": raw_matrix,
        "test_corrected_matrix": corrected_matrix,
    }


def predict_independent_distribution(
    matrix: np.ndarray,
    horizons: tuple[int, ...],
    boosters: dict[int, lgb.Booster],
    iterations: dict[int, int],
    *,
    apply_isotonic: bool = True,
) -> np.ndarray:
    """Return shape ``(n_rows, len(horizons))`` of cumulative swing probabilities."""

    raw = np.column_stack(
        [
            np.clip(
                np.asarray(boosters[int(h)].predict(matrix, num_iteration=iterations[int(h)]), dtype=np.float64),
                0.0,
                1.0,
            )
            for h in horizons
        ]
    )
    if not apply_isotonic:
        return raw
    ordered = np.asarray(horizons, dtype=float)
    return apply_horizon_isotonic(ordered, raw, per_row=True)