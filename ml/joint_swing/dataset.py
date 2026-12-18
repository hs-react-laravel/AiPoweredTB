"""Align out-of-fold Week 10–12 predictions for joint training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ml.joint_swing.adapters import load_duration_bundle, predict_magnitude_quantiles
from ml.joint_swing.config import SCALES
from ml.joint_swing.labels import attach_classifier_labels
from ml.joint_swing.oof import generate_classifier_oof, merge_classifier_predictions
from ml.joint_swing.oof_models import generate_duration_oof, generate_magnitude_oof
from ml.structure_forecast.dataset import chronological_masks, prepare_dataset
from ml.swing_classifier.calibrate import CLASSES
from ml.swing_duration.dataset import prepare_duration_dataset


PARTITION_ORDER = ("train", "validation", "calibration", "test")


def _partition_name(mask_dict: dict[str, np.ndarray], index: int) -> str:
    for name in PARTITION_ORDER:
        if bool(mask_dict[name][index]):
            return name
    return "excluded"


def build_joint_dataset(
    candles: pd.DataFrame,
    classifier,
    magnitude_root: Path,
    duration_root: Path,
    scale: str,
    *,
    include_non_oof: bool = False,
    use_oof_week11_12: bool = True,
    on_progress=None,
) -> pd.DataFrame:
    from ml.swing_magnitude.model import QuantileModel
    from ml.joint_swing.adapters import magnitude_model_path
    from ml.joint_swing.config import MAGNITUDE_TARGET

    if scale not in SCALES:
        raise ValueError(f"Unknown scale {scale}")

    structure_sets = prepare_dataset(candles, classifier)
    structure = structure_sets[scale]
    duration_sets = prepare_duration_dataset(candles, classifier)
    duration = duration_sets[scale]

    in_sample = classifier.predict(candles)
    in_sample = in_sample.loc[in_sample["scale"] == scale].copy()
    oof = generate_classifier_oof(candles, scale, classifier)
    merged = merge_classifier_predictions(oof, in_sample)

    structure = attach_classifier_labels(structure, scale, classifier, candles)
    masks = chronological_masks(structure)

    magnitude_oof_high: dict[int, dict[str, float]] = {}
    magnitude_oof_low: dict[int, dict[str, float]] = {}
    duration_oof_pivot: dict[int, dict[str, float]] = {}
    duration_oof_survival: dict[int, float] = {}

    if use_oof_week11_12:
        if on_progress:
            on_progress("  Week 11 magnitude OOF ...")
        magnitude_oof_high, magnitude_oof_low = generate_magnitude_oof(
            structure,
            on_progress=on_progress,
        )
        if on_progress:
            on_progress("  Week 12 duration OOF ...")
        duration_oof_pivot, duration_oof_survival = generate_duration_oof(
            duration,
            on_progress=on_progress,
        )
    else:
        high_model = QuantileModel.load(
            magnitude_model_path(magnitude_root, scale, "high", target=MAGNITUDE_TARGET)
        )
        low_model = QuantileModel.load(
            magnitude_model_path(magnitude_root, scale, "low", target=MAGNITUDE_TARGET)
        )
        duration_bundle = load_duration_bundle(duration_root, scale)

    rows = []
    for position, idx in enumerate(structure.index):
        if not bool(structure.loc[idx, "ready"]):
            continue
        if not bool(duration.loc[idx, "duration_features_ready"]):
            continue

        bar = int(structure.loc[idx, "bar_index"])
        oof_row = merged.loc[merged["bar_index"] == bar]
        if oof_row.empty:
            continue
        clf = oof_row.iloc[0]
        if not bool(clf.get("oof", False)) and not include_non_oof:
            continue

        raw_probs = {name: float(clf[f"p_{name}"]) for name in CLASSES}
        clf_event = 1.0 - raw_probs["no_swing"]

        row_frame = structure.loc[[idx]]
        dur_frame = duration.loc[[idx]]
        if use_oof_week11_12:
            if bar not in magnitude_oof_high or bar not in magnitude_oof_low:
                continue
            if bar not in duration_oof_pivot or bar not in duration_oof_survival:
                continue
            delta_high = magnitude_oof_high[bar]
            delta_low = magnitude_oof_low[bar]
            pivot = duration_oof_pivot[bar]
            survival_event = duration_oof_survival[bar]
        else:
            delta_high = predict_magnitude_quantiles(high_model, row_frame)
            delta_low = predict_magnitude_quantiles(low_model, row_frame)
            pivot = duration_bundle.pivot_predict(dur_frame)
            survival_event = duration_bundle.survival_event_predict(dur_frame)

        partition = _partition_name(masks, position)
        realized_family = str(structure.loc[idx, "realized_family"])
        realized_delta = structure.loc[idx, "price_delta_atr"]
        realized_pivot = structure.loc[idx, "pivot_bars"]

        rows.append(
            {
                "scale": scale,
                "bar_index": bar,
                "open_time_ms": int(structure.loc[idx, "open_time_ms"]),
                "partition": partition,
                "oof": bool(clf.get("oof", False)),
                "oof_fold": int(clf.get("oof_fold", -1)),
                "classifier_event_probability": clf_event,
                "survival_event_probability": survival_event,
                "realized_family": realized_family,
                "realized_swing_label": str(structure.loc[idx, "swing_label"]),
                "realized_price_delta_atr": float(realized_delta)
                if pd.notna(realized_delta)
                else np.nan,
                "realized_pivot_bars": float(realized_pivot)
                if pd.notna(realized_pivot)
                else np.nan,
                "pred_delta_q10_high": delta_high["q10"],
                "pred_delta_q90_high": delta_high["q90"],
                "pred_delta_q50_high": delta_high["q50"],
                "pred_delta_q10_low": delta_low["q10"],
                "pred_delta_q90_low": delta_low["q90"],
                "pred_delta_q50_low": delta_low["q50"],
                "pred_pivot_q10": pivot["q10"],
                "pred_pivot_q90": pivot["q90"],
                "pred_pivot_q50": pivot["q50"],
                **{f"p_{name}": raw_probs[name] for name in CLASSES},
                "has_swing": float(structure.loc[idx, "has_swing"]),
                "bars_since_swing": float(structure.loc[idx, "bars_since_swing"])
                if pd.notna(structure.loc[idx, "bars_since_swing"])
                else np.nan,
                "last_direction": float(structure.loc[idx, "last_direction"]),
                "pivot_is_future": bool(structure.loc[idx, "pivot_is_future"]),
                "pivot_is_existing": bool(structure.loc[idx, "pivot_is_existing"]),
                "oof_week11_12": bool(use_oof_week11_12),
            }
        )

    return pd.DataFrame(rows)


def save_joint_dataset(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def load_joint_dataset(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def dataset_report(frame: pd.DataFrame) -> dict:
    return {
        "rows": int(len(frame)),
        "scales": sorted(frame["scale"].unique().tolist()),
        "partitions": frame["partition"].value_counts().to_dict(),
        "oof_rows": int(frame["oof"].sum()) if "oof" in frame.columns else 0,
    }