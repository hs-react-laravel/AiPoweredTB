"""Joint prediction metrics, baselines, and validation gates."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from ml.joint_swing.calibration import JointConfidenceModel
from ml.joint_swing.fusion import fuse_event_probability, redistribute_swing_probabilities
from ml.joint_swing.fusion_train import family_log_loss
from ml.joint_swing.labels import joint_success_row


FAMILY_LABELS = ("HIGH", "LOW", "NO_EVENT")


def normalized_family_probs(probabilities: Mapping[str, float]) -> dict[str, float]:
    total = sum(float(probabilities.get(key, 0.0)) for key in FAMILY_LABELS)
    if total <= 1e-15:
        return {key: 1.0 / len(FAMILY_LABELS) for key in FAMILY_LABELS}
    return {key: float(probabilities.get(key, 0.0)) / total for key in FAMILY_LABELS}


def multiclass_log_loss(
    probabilities: Mapping[str, float],
    label: str,
) -> float:
    probs = normalized_family_probs(probabilities)
    probability = float(probs[label])
    return -math.log(max(probability, 1e-15))


def multiclass_brier_score(
    probabilities: Mapping[str, float],
    label: str,
) -> float:
    probs = normalized_family_probs(probabilities)
    return float(
        sum(
            (probs[key] - (1.0 if key == label else 0.0)) ** 2
            for key in FAMILY_LABELS
        )
    )


def brier_score(probability: float, outcome: int) -> float:
    probability = float(probability)
    return (probability - float(outcome)) ** 2


def marginal_family_distribution(frame: pd.DataFrame) -> dict[str, float]:
    counts: dict[str, int] = {key: 0 for key in FAMILY_LABELS}
    for value in frame["realized_family"].astype(str):
        if value in counts:
            counts[value] += 1
    total = sum(counts.values())
    if total == 0:
        return {key: 1.0 / len(FAMILY_LABELS) for key in FAMILY_LABELS}
    return {key: counts[key] / total for key in FAMILY_LABELS}


def benchmark_log_loss(frame: pd.DataFrame, partition: str) -> dict[str, float | None]:
    subset = frame.loc[frame["partition"] == partition]
    train = frame.loc[frame["partition"] == "train"]
    marginal = marginal_family_distribution(train if len(train) >= 30 else frame)
    uniform = {key: 1.0 / len(FAMILY_LABELS) for key in FAMILY_LABELS}

    marginal_losses: list[float] = []
    uniform_losses: list[float] = []
    for _, row in subset.iterrows():
        label = str(row["realized_family"])
        if label not in FAMILY_LABELS:
            continue
        marginal_losses.append(multiclass_log_loss(marginal, label))
        uniform_losses.append(multiclass_log_loss(uniform, label))

    return {
        "uniform_log_loss": float(np.mean(uniform_losses)) if uniform_losses else None,
        "marginal_log_loss": float(np.mean(marginal_losses)) if marginal_losses else None,
    }


def realized_family_from_row(row: pd.Series) -> str:
    return str(row.get("realized_family", ""))


def predicted_family_from_forecast(forecast: dict) -> str:
    probs = forecast.get("probabilities", {})
    return max(FAMILY_LABELS, key=lambda key: float(probs.get(key, 0.0)))


def confidence_benchmarks(
    frame: pd.DataFrame,
    *,
    partition: str,
    classifier_weight: float,
    confidence: JointConfidenceModel,
) -> dict[str, float | None]:
    subset = frame.loc[frame["partition"] == partition]
    cal_train = frame.loc[frame["partition"].isin(("train", "validation", "calibration"))]
    outcomes: list[float] = []
    model_scores: list[float] = []
    for _, row in subset.iterrows():
        if str(row["realized_family"]) not in FAMILY_LABELS:
            continue
        success = joint_success_for_row(row, classifier_weight=classifier_weight)
        outcomes.append(1.0 if success else 0.0)
        model_scores.append(confidence.predict_row(row, classifier_weight))

    if not outcomes:
        return {}

    constant = float(
        np.mean(
            [
                joint_success_for_row(row, classifier_weight=classifier_weight)
                for _, row in cal_train.iterrows()
                if str(row["realized_family"]) in FAMILY_LABELS
            ]
        )
    )
    model_brier = float(np.mean([(s - o) ** 2 for s, o in zip(model_scores, outcomes)]))
    constant_brier = float(np.mean([(constant - o) ** 2 for o in outcomes]))
    return {
        "confidence_brier": model_brier,
        "constant_baseline_brier": constant_brier,
        "confidence_skill_vs_constant": 1.0
        - model_brier / max(constant_brier, 1e-12),
        "constant_positive_rate": constant,
    }


def fused_families(
    row: pd.Series,
    *,
    classifier_weight: float,
) -> dict[str, float]:
    fused_event = fuse_event_probability(
        float(row["classifier_event_probability"]),
        float(row["survival_event_probability"]),
        classifier_weight=classifier_weight,
    )
    return redistribute_swing_probabilities(
        p_high=float(row["p_HH"] + row["p_LH"]),
        p_low=float(row["p_HL"] + row["p_LL"]),
        p_no_event=float(row["p_no_swing"]),
        fused_event=fused_event,
    )


def predicted_family(
    row: pd.Series,
    *,
    classifier_weight: float,
) -> str:
    families = fused_families(row, classifier_weight=classifier_weight)
    return max(("HIGH", "LOW", "NO_EVENT"), key=lambda key: families[key])


def _delta_bounds(row: pd.Series, family: str) -> tuple[float, float]:
    if family == "HIGH":
        return float(row["pred_delta_q10_high"]), float(row["pred_delta_q90_high"])
    if family == "LOW":
        return float(row["pred_delta_q10_low"]), float(row["pred_delta_q90_low"])
    return float("nan"), float("nan")


def joint_success_for_row(
    row: pd.Series,
    *,
    classifier_weight: float,
) -> bool:
    predicted = predicted_family(row, classifier_weight=classifier_weight)
    q10, q90 = _delta_bounds(row, predicted)
    return joint_success_row(
        realized_family=str(row["realized_family"]),
        predicted_family=predicted,
        realized_price_delta_atr=float(row.get("realized_price_delta_atr", np.nan)),
        pred_price_delta_q10=q10,
        pred_price_delta_q90=q90,
        realized_pivot_bars=float(row.get("realized_pivot_bars", np.nan)),
        pred_pivot_q10=float(row["pred_pivot_q10"]),
        pred_pivot_q90=float(row["pred_pivot_q90"]),
    )


def historical_majority_baseline(train: pd.DataFrame) -> str:
    counts = Counter(train["realized_family"].astype(str))
    counts.pop("", None)
    if not counts:
        return "NO_EVENT"
    return counts.most_common(1)[0][0]


def evaluate_partition(
    frame: pd.DataFrame,
    *,
    partition: str,
    classifier_weight: float,
    majority_baseline: str,
    confidence: JointConfidenceModel | None = None,
) -> dict:
    subset = frame.loc[frame["partition"] == partition]
    if subset.empty:
        return {"rows": 0}

    successes = []
    family_correct = []
    log_losses = []
    briers = []
    confidence_pairs: list[tuple[float, float]] = []
    for _, row in subset.iterrows():
        realized = str(row["realized_family"])
        if realized not in ("HIGH", "LOW", "NO_EVENT"):
            continue
        success = joint_success_for_row(
            row, classifier_weight=classifier_weight
        )
        successes.append(success)
        predicted = predicted_family(row, classifier_weight=classifier_weight)
        family_correct.append(predicted == realized)
        probs = fused_families(row, classifier_weight=classifier_weight)
        log_losses.append(multiclass_log_loss(probs, realized))
        briers.append(multiclass_brier_score(probs, realized))
        if confidence is not None:
            confidence_pairs.append(
                (
                    confidence.predict_row(row, classifier_weight),
                    1.0 if success else 0.0,
                )
            )

    majority_hits = [
        str(row["realized_family"]) == majority_baseline
        for _, row in subset.iterrows()
        if str(row["realized_family"]) in ("HIGH", "LOW", "NO_EVENT")
    ]

    report = {
        "rows": int(len(subset)),
        "labeled_rows": int(len(successes)),
        "joint_type_price_time_success_rate": float(np.mean(successes))
        if successes
        else None,
        "family_accuracy": float(np.mean(family_correct)) if family_correct else None,
        "family_log_loss": float(np.mean(log_losses)) if log_losses else None,
        "family_multiclass_brier": float(np.mean(briers)) if briers else None,
        "historical_majority_accuracy": float(np.mean(majority_hits))
        if majority_hits
        else None,
        "historical_majority_label": majority_baseline,
    }

    if confidence_pairs:
        report["confidence_brier"] = float(
            np.mean([(s - o) ** 2 for s, o in confidence_pairs])
        )
    return report


def compare_individual_models(frame: pd.DataFrame, partition: str = "test") -> dict:
    subset = frame.loc[frame["partition"] == partition]
    return {
        "classifier_only_log_loss": family_log_loss(subset, 1.0),
        "survival_only_log_loss": family_log_loss(subset, 0.0),
        "default_fusion_log_loss": family_log_loss(subset, 0.5),
    }


def run_full_evaluation(
    frame: pd.DataFrame,
    *,
    classifier_weight: float,
    confidence: JointConfidenceModel | None = None,
) -> dict:
    train = frame.loc[frame["partition"] == "train"]
    majority = historical_majority_baseline(train if len(train) >= 30 else frame)

    report = {
        "fusion_classifier_weight": classifier_weight,
        "oof_rows": int(frame["oof"].sum()) if "oof" in frame.columns else None,
        "individual_models_test": compare_individual_models(frame, "test"),
        "validation": evaluate_partition(
            frame,
            partition="validation",
            classifier_weight=classifier_weight,
            majority_baseline=majority,
            confidence=confidence,
        ),
        "calibration": evaluate_partition(
            frame,
            partition="calibration",
            classifier_weight=classifier_weight,
            majority_baseline=majority,
            confidence=confidence,
        ),
        "test": evaluate_partition(
            frame,
            partition="test",
            classifier_weight=classifier_weight,
            majority_baseline=majority,
            confidence=confidence,
        ),
        "probabilistic_benchmarks_test": benchmark_log_loss(frame, "test"),
    }

    if confidence is not None:
        conf_benchmarks = confidence_benchmarks(
            frame,
            partition="test",
            classifier_weight=classifier_weight,
            confidence=confidence,
        )
        if conf_benchmarks:
            report["confidence_benchmarks_test"] = conf_benchmarks
    return report


def prefix_invariance_report(frame: pd.DataFrame) -> dict:
    """Sanity: OOF rows must not appear in the training partition."""
    if "oof" not in frame.columns:
        return {"ok": False, "reason": "missing_oof_column"}
    train_oof = frame.loc[
        (frame["partition"] == "train") & frame["oof"]
    ]
    return {
        "ok": len(train_oof) == 0,
        "train_oof_rows": int(len(train_oof)),
        "test_rows": int((frame["partition"] == "test").sum()),
        "oof_rows": int(frame["oof"].sum()),
    }


def save_evaluation(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")