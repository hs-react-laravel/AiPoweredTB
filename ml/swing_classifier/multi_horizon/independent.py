"""Experiment 1.1.6-A — independent binary classifiers per horizon."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.swing_classifier.event_classifier import default_event_params
from ml.swing_classifier.multi_horizon.calibrate import apply_horizon_isotonic
from ml.swing_classifier.multi_horizon.dataset import targets_for_horizons
from ml.swing_classifier.multi_horizon.scoring import score_horizon_matrices


def _matrix(frame: pd.DataFrame, feature_names: tuple[str, ...]) -> np.ndarray:
    return frame.loc[:, list(feature_names)].to_numpy(dtype=np.float64)


def _predict_matrix(
    frame: pd.DataFrame,
    mask: np.ndarray,
    horizons: tuple[int, ...],
    *,
    feature_names: tuple[str, ...],
    boosters: dict[int, lgb.Booster],
    iterations: dict[int, int],
) -> np.ndarray:
    x_block = _matrix(frame.loc[mask], feature_names)
    n_rows = int(mask.sum())
    raw = np.zeros((n_rows, len(horizons)), dtype=np.float64)
    for index, horizon in enumerate(horizons):
        booster = boosters[int(horizon)]
        raw[:, index] = np.clip(
            np.asarray(booster.predict(x_block, num_iteration=iterations[int(horizon)]), dtype=np.float64),
            0.0,
            1.0,
        )
    return raw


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
    use_class_weight: bool = True,
    calibration_method: str = "monotonic",
) -> dict[str, Any]:
    """Fit one binary model per horizon; return boosters and test metrics."""

    confirm_bars = frame["confirm_bars"].to_numpy(dtype=np.int64)
    targets = targets_for_horizons(confirm_bars, horizons)
    boosters: dict[int, lgb.Booster] = {}
    iterations: dict[int, int] = {}

    for horizon in horizons:
        y_fit = targets[horizon][masks["fit"]]
        y_validation = targets[horizon][masks["validation"]]
        weights = class_weights_fn(y_fit, n_class=2, cap=max_class_weight) if use_class_weight else None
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

    raw_test = _predict_matrix(
        frame, masks["test"], horizons, feature_names=feature_names, boosters=boosters, iterations=iterations
    )
    raw_calibration = _predict_matrix(
        frame,
        masks["calibration"],
        horizons,
        feature_names=feature_names,
        boosters=boosters,
        iterations=iterations,
    )
    scored = score_horizon_matrices(
        horizons,
        targets,
        masks,
        raw_test_matrix=raw_test,
        raw_calibration_matrix=raw_calibration,
        calibration_method=calibration_method,
    )

    return {
        "variant": "A",
        "horizons": list(horizons),
        "boosters": boosters,
        "iterations": iterations,
        **scored,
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