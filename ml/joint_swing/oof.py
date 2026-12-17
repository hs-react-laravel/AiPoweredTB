"""Chronological out-of-fold classifier predictions for joint training."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from features.spec import FeatureParams
from ml.swing_classifier.calibrate import CLASSES, apply_temperature, legal_mask
from ml.swing_classifier.predict import FEATURE_COLUMNS, SwingClassifier


def chronological_oof_slices(n: int) -> list[tuple[int, int, int]]:
    """
    Expanding-window folds aligned with structure_forecast splits.

    Returns (train_end, pred_start, pred_end) with train on prefix,
    predictions only on [pred_start, pred_end).
    """

    if n < 500:
        raise ValueError("Need at least 500 bars for OOF folds")

    boundaries = (
        0,
        int(n * 0.60),
        int(n * 0.70),
        int(n * 0.85),
        n,
    )
    slices = []
    for pred_start, pred_end in zip(boundaries[1:-1], boundaries[2:]):
        if pred_end - pred_start < 10:
            continue
        train_end = pred_start
        if train_end < 500:
            continue
        slices.append((train_end, pred_start, pred_end))
    return slices


def _train_scale_classifier(
    candles: pd.DataFrame,
    scale: str,
    *,
    feature_params: FeatureParams,
    swing_params,
) -> SwingClassifier:
    from features.pipeline import FeaturePipeline
    from ml.swing_classifier.train import (
        SwingParams,
        _atr,
        _ordered_candles,
        _train_scale,
        attach_scale,
    )

    ordered = _ordered_candles(candles)
    pipeline = FeaturePipeline(feature_params).generate(ordered)
    ranges = _atr(ordered)
    frame, clock = attach_scale(pipeline, ordered, ranges, scale)
    trained = _train_scale(scale, frame, clock, swing_params)

    return SwingClassifier(
        feature_params,
        swing_params,
        {scale: trained["booster"]},
        temperatures={scale: trained["temperature"]},
        iterations={scale: trained["iteration"]},
        horizons={scale: trained["horizon"]},
    )


def generate_classifier_oof(
    candles: pd.DataFrame,
    scale: str,
    classifier: SwingClassifier,
) -> pd.DataFrame:
    """
    Retrain the classifier on expanding prefixes; score only OOF segments.
    """

    from ml.swing_classifier.train import point_in_time_all

    ordered = candles.sort_values("open_time_ms").reset_index(drop=True)
    n = len(ordered)
    slices = chronological_oof_slices(n)

    out = pd.DataFrame(
        {
            "bar_index": np.arange(n, dtype=np.int64),
            "open_time_ms": ordered["open_time_ms"].to_numpy(dtype=np.int64),
            "oof": np.zeros(n, dtype=bool),
            "oof_fold": np.full(n, -1, dtype=np.int64),
        }
    )
    for slot, class_name in enumerate(CLASSES):
        out[f"p_{class_name}"] = np.nan

    feature_params = classifier.feature_params
    swing_params = classifier.swing_params

    for fold_id, (train_end, pred_start, pred_end) in enumerate(slices):
        prefix = ordered.iloc[:train_end].copy()
        fold_clf = _train_scale_classifier(
            prefix,
            scale,
            feature_params=feature_params,
            swing_params=swing_params,
        )
        prepared = point_in_time_all(
            ordered,
            feature_params,
            (scale,),
        )[scale]
        matrix = prepared.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
        ready = np.isfinite(matrix).all(axis=1)
        probabilities = np.full((n, len(CLASSES)), np.nan)
        if ready.any():
            booster = fold_clf.boosters[scale]
            raw = np.asarray(
                booster.predict(
                    matrix[ready],
                    num_iteration=fold_clf.iterations[scale],
                ),
                dtype=np.float64,
            )
            scaled = apply_temperature(raw, fold_clf.temperatures[scale])
            probabilities[ready] = legal_mask(
                scaled,
                prepared.loc[ready, "last_direction"].to_numpy(dtype=np.float64),
            )

        mask = np.zeros(n, dtype=bool)
        mask[pred_start:pred_end] = True
        mask &= ready
        out.loc[mask, "oof"] = True
        out.loc[mask, "oof_fold"] = fold_id
        for slot, class_name in enumerate(CLASSES):
            out.loc[mask, f"p_{class_name}"] = probabilities[mask, slot]

    return out


def merge_classifier_predictions(
    oof: pd.DataFrame,
    in_sample: pd.DataFrame,
) -> pd.DataFrame:
    """Prefer OOF probabilities; fall back to in-sample on non-OOF rows."""

    sample = in_sample.copy()
    if "bar_index" not in sample.columns:
        sample["bar_index"] = np.arange(len(sample), dtype=np.int64)

    merged = oof[
        ["bar_index", "open_time_ms", "oof", "oof_fold"]
        + [f"p_{name}" for name in CLASSES]
    ].copy()

    fallback = sample.set_index("bar_index")
    for class_name in CLASSES:
        column = f"p_{class_name}"
        missing = ~merged["oof"].to_numpy(dtype=bool) | merged[column].isna()
        if column not in fallback.columns:
            continue
        merged.loc[missing, column] = merged.loc[missing, "bar_index"].map(
            fallback[column]
        )
    return merged