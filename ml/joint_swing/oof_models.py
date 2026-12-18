"""Out-of-fold Week 11 magnitude and Week 12 duration predictions."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ml.joint_swing.config import MAGNITUDE_TARGET
from ml.joint_swing.contracts import quantile_dict_from_array
from ml.joint_swing.oof import chronological_oof_slices
from ml.structure_forecast.dataset import chronological_masks, feature_matrix
from ml.swing_duration.baseline import DurationBaseline
from ml.swing_duration.dataset import duration_masks
from ml.swing_magnitude.model import QuantileModel


ProgressCallback = Callable[[str], None]


def _emit(on_progress: ProgressCallback | None, message: str) -> None:
    if on_progress:
        on_progress(message)


def _train_magnitude_prefix(
    structure: pd.DataFrame,
    *,
    target: str,
    direction: int,
    train_end: int,
):
    prefix = structure.loc[structure["bar_index"] < train_end].copy()
    if len(prefix) < 500:
        return None

    eligible = (
        (prefix["event"] == 1)
        & (prefix["event_direction"] == direction)
        & np.isfinite(prefix[target])
    )
    masks = chronological_masks(prefix)
    train_block = prefix.loc[masks["train"].to_numpy() & eligible.to_numpy()]
    val_block = prefix.loc[masks["validation"].to_numpy() & eligible.to_numpy()]
    if len(train_block) < 80 or len(val_block) < 30:
        return None

    try:
        model = QuantileModel().fit(
            feature_matrix(train_block),
            train_block[target].to_numpy(dtype=float),
            feature_matrix(val_block),
            val_block[target].to_numpy(dtype=float),
        )
    except ValueError:
        return None
    return model


def generate_magnitude_oof(
    structure: pd.DataFrame,
    *,
    target: str = MAGNITUDE_TARGET,
    on_progress: ProgressCallback | None = None,
) -> tuple[dict[int, dict[str, float]], dict[int, dict[str, float]]]:
    """OOF quantile predictions for high and low magnitude models."""

    n = int(structure["bar_index"].max()) + 1 if len(structure) else len(structure)
    if "bar_index" in structure.columns and len(structure) > 0:
        n = max(n, len(structure))

    n_rows = len(structure)
    slices = chronological_oof_slices(n_rows)

    high_out: dict[int, dict[str, float]] = {}
    low_out: dict[int, dict[str, float]] = {}

    for fold_id, (train_end, pred_start, pred_end) in enumerate(slices):
        _emit(
            on_progress,
            f"  Magnitude OOF fold {fold_id + 1}/{len(slices)} "
            f"(train<{train_end}, score [{pred_start},{pred_end}))",
        )
        high_model = _train_magnitude_prefix(
            structure,
            target=target,
            direction=1,
            train_end=train_end,
        )
        low_model = _train_magnitude_prefix(
            structure,
            target=target,
            direction=-1,
            train_end=train_end,
        )

        score_rows = structure.loc[
            (structure["bar_index"] >= pred_start)
            & (structure["bar_index"] < pred_end)
            & structure["ready"].astype(bool)
        ]
        if score_rows.empty:
            continue

        matrix = feature_matrix(score_rows)
        if high_model is not None:
            values = high_model.predict(matrix, calibrated=True)
            for bar, row_vals in zip(
                score_rows["bar_index"].to_numpy(dtype=int),
                values,
            ):
                high_out[int(bar)] = quantile_dict_from_array(row_vals)
        if low_model is not None:
            values = low_model.predict(matrix, calibrated=True)
            for bar, row_vals in zip(
                score_rows["bar_index"].to_numpy(dtype=int),
                values,
            ):
                low_out[int(bar)] = quantile_dict_from_array(row_vals)

    return high_out, low_out


def _fit_pivot_baseline_prefix(
    duration: pd.DataFrame,
    train_end: int,
) -> DurationBaseline | None:
    prefix = duration.loc[duration["bar_index"] < train_end].copy()
    if len(prefix) < 500:
        return None

    try:
        masks = duration_masks(prefix)
    except ValueError:
        return None

    train_frame = prefix.loc[masks["train"]["pivot"]].copy()
    if train_frame.empty:
        return None

    baseline = DurationBaseline(target="pivot", min_events=25)
    try:
        baseline.fit(train_frame)
    except ValueError:
        return None
    return baseline


def _prefix_survival_event_probability(
    duration: pd.DataFrame,
    train_end: int,
) -> float | None:
    prefix = duration.loc[
        (duration["bar_index"] < train_end)
        & duration["duration_features_ready"].astype(bool)
    ]
    if prefix.empty:
        return None
    event_rate = float(prefix["event"].mean())
    return float(min(1.0, max(0.0, event_rate)))


def generate_duration_oof(
    duration: pd.DataFrame,
    *,
    on_progress: ProgressCallback | None = None,
) -> tuple[dict[int, dict[str, float]], dict[int, float]]:
    n_rows = len(duration)
    slices = chronological_oof_slices(n_rows)

    pivot_out: dict[int, dict[str, float]] = {}
    survival_out: dict[int, float] = {}

    for fold_id, (train_end, pred_start, pred_end) in enumerate(slices):
        _emit(
            on_progress,
            f"  Duration OOF fold {fold_id + 1}/{len(slices)} "
            f"(train<{train_end}, score [{pred_start},{pred_end}))",
        )
        baseline = _fit_pivot_baseline_prefix(duration, train_end)
        event_prob = _prefix_survival_event_probability(duration, train_end)

        score_rows = duration.loc[
            (duration["bar_index"] >= pred_start)
            & (duration["bar_index"] < pred_end)
            & duration["duration_features_ready"].astype(bool)
        ]
        for _, row in score_rows.iterrows():
            bar = int(row["bar_index"])
            row_frame = row.to_frame().T
            if baseline is not None:
                values, _ = baseline.predict_frame(row_frame)
                pivot_out[bar] = quantile_dict_from_array(values[0])
            if event_prob is not None:
                survival_out[bar] = event_prob

    return pivot_out, survival_out