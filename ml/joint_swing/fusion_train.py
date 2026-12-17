"""Learn classifier/survival fusion weights from OOF rows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.joint_swing.fusion import fuse_event_probability, redistribute_swing_probabilities
from ml.joint_swing.config import STRUCTURE_TO_FAMILY

FAMILY_LABELS = ("HIGH", "LOW", "NO_EVENT")


def _log_loss(probability: float) -> float:
    return -np.log(max(float(probability), 1e-15))


def family_log_loss(
    frame: pd.DataFrame,
    weight: float,
) -> float:
    losses = []
    for _, row in frame.iterrows():
        realized = str(row["realized_family"])
        if realized not in FAMILY_LABELS:
            continue
        clf_event = float(row["classifier_event_probability"])
        surv_event = float(row["survival_event_probability"])
        fused_event = fuse_event_probability(
            clf_event,
            surv_event,
            classifier_weight=weight,
        )
        p_high = float(row["p_HH"] + row["p_LH"])
        p_low = float(row["p_HL"] + row["p_LL"])
        p_no = float(row["p_no_swing"])
        probs = redistribute_swing_probabilities(
            p_high=p_high,
            p_low=p_low,
            p_no_event=p_no,
            fused_event=fused_event,
        )
        prob = float(probs[realized])
        losses.append(_log_loss(prob))
    if not losses:
        return float("inf")
    return float(np.mean(losses))


def optimize_fusion_weight(
    frame: pd.DataFrame,
    *,
    grid: np.ndarray | None = None,
) -> dict:
    if grid is None:
        grid = np.linspace(0.0, 1.0, 21)

    calibration = frame.loc[frame["partition"] == "calibration"]
    validation = frame.loc[frame["partition"] == "validation"]
    train_frame = calibration if len(calibration) >= 30 else validation
    if train_frame.empty:
        train_frame = frame

    best_weight = 0.5
    best_loss = float("inf")
    curve = {}
    for weight in grid:
        loss = family_log_loss(train_frame, float(weight))
        curve[f"{weight:.2f}"] = loss
        if loss < best_loss:
            best_loss = loss
            best_weight = float(weight)

    baseline_loss = family_log_loss(
        train_frame,
        float(best_weight),
    )
    classifier_only = family_log_loss(train_frame, 1.0)
    survival_only = family_log_loss(train_frame, 0.0)

    return {
        "classifier_weight": best_weight,
        "calibration_log_loss": best_loss,
        "classifier_only_log_loss": classifier_only,
        "survival_only_log_loss": survival_only,
        "skill_vs_classifier": 1.0 - best_loss / max(classifier_only, 1e-12),
        "skill_vs_survival": 1.0 - best_loss / max(survival_only, 1e-12),
        "grid_log_loss": curve,
    }


def save_fusion_model(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def load_fusion_model(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))