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
from ml.swing_classifier.multi_horizon.scoring import score_horizon_matrices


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
    use_class_weight: bool = True,
    calibration_method: str = "monotonic",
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
    base_weights = class_weights_fn(y_fit, n_class=2, cap=max_class_weight) if use_class_weight else np.ones_like(y_fit, dtype=np.float64)
    weights = base_weights * w_fit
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
    targets = targets_for_horizons(frame["confirm_bars"].to_numpy(dtype=np.int64), horizons)

    def _horizon_matrix(block_mask: np.ndarray) -> np.ndarray:
        block_frame, _y, _groups, _w = expand_block(block_mask)
        block_raw = np.clip(
            np.asarray(booster.predict(_matrix(block_frame, columns), num_iteration=iteration), dtype=np.float64),
            0.0,
            1.0,
        )
        n_rows = int(block_mask.sum())
        n_horizons = len(horizons)
        expected = n_rows * n_horizons
        if block_raw.size != expected:
            raise ValueError(
                f"shared horizon predict length {block_raw.size} does not match "
                f"{n_rows} rows x {n_horizons} horizons={expected}"
            )
        return block_raw.reshape(n_rows, n_horizons)

    raw_matrix = _horizon_matrix(masks["test"])
    raw_calibration = _horizon_matrix(masks["calibration"])
    scored = score_horizon_matrices(
        horizons,
        targets,
        masks,
        raw_test_matrix=raw_matrix,
        raw_calibration_matrix=raw_calibration,
        calibration_method=calibration_method,
    )

    return {
        "variant": "B",
        "horizons": list(horizons),
        "booster": booster,
        "iteration": iteration,
        "feature_columns": list(columns),
        "test_bar_index": test_bars,
        **scored,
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