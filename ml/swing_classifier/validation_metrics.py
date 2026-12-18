"""Extended holdout metrics for 1.2.0 validation gates (Section 8)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.swing_classifier.calibrate import CLASS_INDEX, CLASSES
from ml.swing_classifier.evaluate import classification_metrics, expected_calibration_error
from ml.swing_classifier.features import CHART_REGIME_NAMES, REGIME_COLUMNS
from ml.swing_classifier.production.confidence import ConfidencePolicy, apply_confidence_policy


def _dominant_regime(frame: pd.DataFrame) -> np.ndarray:
    columns = [name for name in REGIME_COLUMNS if name in frame.columns]
    if not columns:
        return np.array(["unknown"] * len(frame), dtype=object)
    matrix = frame.loc[:, columns].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).any():
        return np.array(["unknown"] * len(frame), dtype=object)
    matrix = np.where(np.isfinite(matrix), matrix, -np.inf)
    indices = np.argmax(matrix, axis=1)
    names = np.array(CHART_REGIME_NAMES, dtype=object)
    return names[np.clip(indices, 0, len(names) - 1)]


def regime_breakdown(
    y_index: np.ndarray,
    predicted: np.ndarray,
    frame: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Per-chart-regime skill proxies on the test block."""

    regimes = _dominant_regime(frame)
    actual = np.asarray(y_index, dtype=np.int64)
    guess = np.asarray(predicted, dtype=np.int64)
    out: dict[str, dict[str, Any]] = {}
    for regime in sorted(set(str(value) for value in regimes)):
        mask = regimes == regime
        if int(mask.sum()) < 20:
            continue
        metrics = classification_metrics(actual[mask], guess[mask])
        out[regime] = {
            "rows": int(mask.sum()),
            "balanced_accuracy": metrics["balanced_accuracy"],
            "no_swing_recall": metrics["per_class"]["no_swing"]["recall"],
            "no_swing_precision": metrics["per_class"]["no_swing"]["precision"],
            "no_swing_f1": metrics["per_class"]["no_swing"]["f1"],
        }
    return out


def confidence_abstention_stats(
    probabilities: np.ndarray,
    *,
    policy: ConfidencePolicy | None = None,
) -> dict[str, Any]:
    """Coverage and class mix when applying the production confidence policy."""

    policy = policy or ConfidencePolicy()
    matrix = np.asarray(probabilities, dtype=np.float64)
    counts = {"swing": 0, "no_swing": 0, "uncertain": 0}
    for row in matrix:
        probs = {name: float(row[CLASS_INDEX[name]]) for name in CLASSES}
        _decision, status, _confidence = apply_confidence_policy(probs, policy=policy)
        counts[status] = counts.get(status, 0) + 1
    total = max(len(matrix), 1)
    return {
        "policy": {
            "min_event_probability": policy.min_event_probability,
            "max_no_swing_probability": policy.max_no_swing_probability,
            "min_relation_probability": policy.min_relation_probability,
        },
        "counts": counts,
        "coverage_swing": float(counts["swing"] / total),
        "coverage_no_swing": float(counts["no_swing"] / total),
        "coverage_uncertain": float(counts["uncertain"] / total),
        "abstention_rate": float(counts["uncertain"] / total),
    }


def attach_scale_validation_metrics(
    report: dict[str, Any],
    *,
    y_index: np.ndarray,
    probabilities: np.ndarray,
    predicted: np.ndarray,
    test_frame: pd.DataFrame,
    confidence_policy: ConfidencePolicy | None = None,
) -> None:
    """Populate ``report['validation_metrics']`` used by ``research_gate``."""

    actual = np.asarray(y_index, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    ece, _ = expected_calibration_error(probs, actual)
    quiet = actual == CLASS_INDEX["no_swing"]
    predicted_quiet = np.asarray(predicted, dtype=np.int64) == CLASS_INDEX["no_swing"]
    actual_prevalence = float(quiet.mean()) if quiet.size else 0.0
    predicted_prevalence = float(predicted_quiet.mean()) if predicted_quiet.size else 0.0
    per_class = report.get("test", {}).get("per_class", {}).get("no_swing", {})

    block: dict[str, Any] = {
        "combined": {
            "brier": report.get("test", {}).get("brier"),
            "ece": float(ece),
            "no_swing_precision": per_class.get("precision"),
            "no_swing_recall": per_class.get("recall"),
            "no_swing_f1": per_class.get("f1"),
            "actual_no_swing_rate": actual_prevalence,
            "predicted_no_swing_rate": predicted_prevalence,
        },
        "regime_breakdown": regime_breakdown(actual, predicted, test_frame),
        "confidence_abstention": confidence_abstention_stats(probs, policy=confidence_policy),
    }

    hm = report.get("hierarchical_metrics") or {}
    if hm:
        block["staged"] = {
            "event_skill": hm.get("event_skill"),
            "event_log_loss": hm.get("event_log_loss"),
            "event_ece": hm.get("event_ece"),
            "event_pr_auc": hm.get("no_sw_pr_auc"),
            "conditional_direction_bal_acc": hm.get("conditional_direction_bal_acc"),
            "relation_bal_acc": hm.get("relation_bal_acc"),
            "family_no_event_pr_auc": hm.get("family_no_event_pr_auc"),
            "family_no_event_precision": hm.get("family_no_event_precision"),
            "family_no_event_recall": hm.get("family_no_event_recall"),
            "family_no_event_f1": hm.get("family_no_event_f1"),
            "coverage": hm.get("coverage"),
        }

    mh = report.get("multi_horizon") or {}
    horizon_rows = mh.get("horizon_metrics_calibrated") or mh.get("horizon_metrics") or []
    if horizon_rows:
        block["multi_horizon"] = {
            "reference_horizon": mh.get("reference_horizon"),
            "horizons": mh.get("horizons"),
            "by_horizon": [
                {
                    "horizon": row.get("horizon"),
                    "skill": row.get("skill"),
                    "pr_auc": row.get("pr_auc"),
                    "event_prevalence": row.get("event_prevalence"),
                    "brier": row.get("brier"),
                    "ece": row.get("ece"),
                }
                for row in horizon_rows
            ],
        }

    report["validation_metrics"] = block