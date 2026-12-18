"""Experiment 1.1.6-B — single classifier with horizon as an input feature."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ml.swing_classifier.event_classifier import default_event_params
from ml.swing_classifier.multi_horizon.calibrate import apply_horizon_isotonic
from ml.swing_classifier.multi_horizon.dataset import (
    SHARED_HORIZON_FEATURE_COLUMNS,
    expand_shared_rows,
    targets_for_horizons,
)
from ml.swing_classifier.multi_horizon.evaluate import evaluate_horizon_probabilities


def _matrix(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    return frame.loc[:, list(columns)].to_numpy(dtype=np.float64)


def train_shared_horizon_classifier(
    frame: pd.DataFrame,
    masks: dict[str, np.ndarray],
    horizons: tuple[int, ...],
    *,
    feature_names: tuple[str, ...],
    reference_horizon: int,
    scale_name: str,
    seed: int,
    max_class_weight: float,
    fit_booster,
    best_iteration,
    class_weights_fn,
) -> dict[str, Any]:
    median_duration = float(np.median(frame.loc[masks["fit"], "confirm_bars"].to_numpy(dtype=np.float64)))
    columns = tuple(feature_names) + SHARED_HORIZON_FEATURE_COLUMNS

    def expand_block(block_mask: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        return expand_shared_rows(
            frame,
            block_mask,
            horizons,
            frame["confirm_bars"].to_numpy(dtype=np.int64),
            reference_horizon=reference_horizon,
            median_duration=median_duration,
            feature_names=feature_names,
        )

    fit_frame, y_fit, groups_fit, w_fit = expand_block(masks["fit"])
    val_frame, y_val, _groups_val, _w_val = expand_block(masks["validation"])
    weights = class_weights_fn(y_fit, n_class=2, cap=max_class_weight) * w_fit
    settings = default_event_params(scale_name, seed=seed)
    rounds = int(settings.pop("_n_estimators", 800))
    booster = fit_booster(
        _matrix(fit_frame, columns),
        y_fit,
        _matrix(val_frame, columns),
        y_val,
        weights,
        settings=settings,
        n_estimators=rounds,
        feature_names=columns,
    )
    iteration = best_iteration(booster, rounds)

    test_bars = frame.loc[masks["test"], "bar_index"].to_numpy(dtype=np.int64)
    test_frame, _y_test_expanded, _groups_test, _w_test = expand_block(masks["test"])
    x_test = _matrix(test_frame, columns)
    raw = np.clip(np.asarray(booster.predict(x_test, num_iteration=iteration), dtype=np.float64), 0.0, 1.0)

    confirm_bars = frame.loc[masks["test"], "confirm_bars"].to_numpy(dtype=np.int64)
    targets = targets_for_horizons(confirm_bars, horizons)
    horizon_metrics: list[dict] = []
    test_raw_by_h: dict[int, np.ndarray] = {}
    for horizon in horizons:
        pick = test_frame["horizon_bars"].to_numpy(dtype=np.float64) == float(horizon)
        test_raw_by_h[int(horizon)] = raw[pick]
        horizon_metrics.append(
            {
                "horizon": int(horizon),
                **evaluate_horizon_probabilities(targets[int(horizon)], raw[pick]),
            }
        )

    ordered = np.asarray(horizons, dtype=float)
    n_test = int(masks["test"].sum())
    raw_matrix = np.zeros((n_test, len(horizons)), dtype=np.float64)
    for index, horizon in enumerate(horizons):
        pick = test_frame["horizon_bars"].to_numpy(dtype=np.float64) == float(horizon)
        raw_matrix[:, index] = raw[pick]
    corrected_matrix = apply_horizon_isotonic(ordered, raw_matrix, per_row=True)

    calibrated_metrics: list[dict] = []
    for index, horizon in enumerate(horizons):
        calibrated_metrics.append(
            {
                "horizon": int(horizon),
                **evaluate_horizon_probabilities(
                    targets[int(horizon)],
                    corrected_matrix[:, index],
                    horizons=ordered,
                    raw_probabilities=raw_matrix,
                ),
                "calibrated": True,
            }
        )

    return {
        "variant": "B",
        "horizons": list(horizons),
        "booster": booster,
        "iteration": iteration,
        "feature_columns": list(columns),
        "horizon_metrics": horizon_metrics,
        "horizon_metrics_calibrated": calibrated_metrics,
        "test_raw_matrix": raw_matrix,
        "test_corrected_matrix": corrected_matrix,
        "test_bar_index": test_bars,
    }


def predict_shared_distribution(
    frame: pd.DataFrame,
    horizons: tuple[int, ...],
    booster: lgb.Booster,
    iteration: int,
    *,
    base_feature_names: tuple[str, ...],
    reference_horizon: int,
    median_duration: float,
    apply_isotonic: bool = True,
) -> np.ndarray:
    from ml.swing_classifier.multi_horizon.dataset import horizon_features

    leg_age = frame.get("bars_since_swing", pd.Series(np.ones(len(frame)))).to_numpy(dtype=np.float64)
    columns = tuple(base_feature_names) + SHARED_HORIZON_FEATURE_COLUMNS
    chunks: list[np.ndarray] = []
    for horizon in horizons:
        block = pd.concat(
            [
                frame.reset_index(drop=True),
                horizon_features(
                    horizon,
                    reference_horizon=reference_horizon,
                    median_duration=median_duration,
                    active_leg_age=leg_age,
                ),
            ],
            axis=1,
        )
        matrix = block.loc[:, list(columns)].to_numpy(dtype=np.float64)
        prob = np.clip(np.asarray(booster.predict(matrix, num_iteration=iteration), dtype=np.float64), 0.0, 1.0)
        chunks.append(prob)
    raw = np.column_stack(chunks)
    if not apply_isotonic:
        return raw
    return apply_horizon_isotonic(np.asarray(horizons, dtype=float), raw, per_row=True)