"""Realized outcomes and joint success labels for training/evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.joint_swing.config import STRUCTURE_TO_FAMILY


def attach_classifier_labels(
    frame: pd.DataFrame,
    scale: str,
    classifier: object,
    candles: pd.DataFrame,
) -> pd.DataFrame:
    if "swing_label" in frame.columns:
        out = frame.copy()
        out["realized_family"] = out["swing_label"].map(
            lambda name: STRUCTURE_TO_FAMILY.get(str(name), "")
        )
        return out

    from ml.swing_classifier.train import assign_event_labels, attach_scale
    from features.pipeline import FeaturePipeline
    from ml.swing_classifier.train import _atr, _ordered_candles

    ordered = _ordered_candles(candles)
    pipeline = FeaturePipeline(classifier.feature_params).generate(ordered)
    ranges = _atr(ordered)
    features, clock = attach_scale(pipeline, ordered, ranges, scale)
    horizon = classifier.horizons[scale]
    label, label_end = assign_event_labels(
        clock.next_type,
        clock.next_confirm,
        horizon,
        len(features),
    )
    out = frame.copy()
    out["swing_label"] = label
    out["label_end"] = label_end
    out["realized_family"] = out["swing_label"].map(
        lambda name: STRUCTURE_TO_FAMILY.get(str(name), "")
    )
    return out


def joint_success_row(
    *,
    realized_family: str,
    predicted_family: str,
    realized_price_delta_atr: float,
    pred_price_delta_q10: float,
    pred_price_delta_q90: float,
    realized_pivot_bars: float,
    pred_pivot_q10: float,
    pred_pivot_q90: float,
) -> bool:
    if realized_family != predicted_family:
        return False
    if realized_family == "NO_EVENT":
        return True
    if not np.isfinite(realized_price_delta_atr):
        return False
    if not (
        pred_price_delta_q10 <= realized_price_delta_atr <= pred_price_delta_q90
    ):
        return False
    if not np.isfinite(realized_pivot_bars):
        return False
    return pred_pivot_q10 <= realized_pivot_bars <= pred_pivot_q90


def add_joint_success(
    frame: pd.DataFrame,
    *,
    predicted_family_col: str = "predicted_family",
) -> pd.DataFrame:
    out = frame.copy()
    successes = []
    for _, row in out.iterrows():
        successes.append(
            joint_success_row(
                realized_family=str(row.get("realized_family", "")),
                predicted_family=str(row.get(predicted_family_col, "")),
                realized_price_delta_atr=float(
                    row.get("realized_price_delta_atr", np.nan)
                ),
                pred_price_delta_q10=float(row.get("pred_delta_q10", np.nan)),
                pred_price_delta_q90=float(row.get("pred_delta_q90", np.nan)),
                realized_pivot_bars=float(row.get("realized_pivot_bars", np.nan)),
                pred_pivot_q10=float(row.get("pred_pivot_q10", np.nan)),
                pred_pivot_q90=float(row.get("pred_pivot_q90", np.nan)),
            )
        )
    out["joint_success"] = successes
    return out