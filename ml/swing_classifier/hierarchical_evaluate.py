"""Extended metrics for hierarchical swing classifiers."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.calibrate import CLASS_INDEX, CLASSES
from ml.swing_classifier.evaluate import (
    classification_metrics,
    expected_calibration_error,
    log_loss,
    probability_skill,
)
from ml.swing_classifier.staged_probability import family_probabilities_from_five_class
from ml.swing_classifier.threshold import event_probability_from_matrix


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    actual = np.asarray(y_true, dtype=np.int64)
    prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    guess = (prob >= 0.5).astype(np.int64)
    tp = int(np.sum((guess == 1) & (actual == 1)))
    tn = int(np.sum((guess == 0) & (actual == 0)))
    fp = int(np.sum((guess == 1) & (actual == 0)))
    fn = int(np.sum((guess == 0) & (actual == 1)))
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is None or recall is None or precision + recall == 0:
        f1 = None
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    prevalence = float(actual.mean()) if actual.size else 0.0
    baseline_loss = -(prevalence * np.log(prevalence + 1e-15) + (1 - prevalence) * np.log(1 - prevalence + 1e-15))
    model_loss = float(-np.mean(actual * np.log(prob) + (1 - actual) * np.log(1 - prob)))
    skill = probability_skill(model_loss, baseline_loss)
    ece, _ = expected_calibration_error(np.column_stack([1 - prob, prob]), actual)
    if actual.size and int(actual.sum()) > 0:
        from sklearn.metrics import average_precision_score

        pr_auc_sklearn = float(average_precision_score(actual, prob))
        order = np.argsort(-prob)
        sorted_actual = actual[order]
        cum_tp = np.cumsum(sorted_actual)
        precision_curve = cum_tp / np.arange(1, len(actual) + 1)
        recall_curve = cum_tp / max(int(actual.sum()), 1)
        integrate = getattr(np, "trapezoid", None) or np.trapz
        pr_auc_trap = float(integrate(precision_curve, recall_curve))
    else:
        pr_auc_sklearn = 0.0
        pr_auc_trap = 0.0
    return {
        "log_loss": model_loss,
        "skill": skill,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc_sklearn,
        "pr_auc_sklearn": pr_auc_sklearn,
        "pr_auc_trap": pr_auc_trap,
        "event_prevalence": prevalence,
        "ece": float(ece),
    }


def evaluate_hierarchical_block(
    y_five_class: np.ndarray,
    combined_proba: np.ndarray,
    *,
    event_proba_positive: np.ndarray | None = None,
    relation_higher_prob: np.ndarray | None = None,
    relation_y_higher: np.ndarray | None = None,
    relation_mask: np.ndarray | None = None,
    direction_high_prob: np.ndarray | None = None,
    direction_y_high: np.ndarray | None = None,
    direction_mask: np.ndarray | None = None,
    event_threshold: float | None = None,
    combined_for_decisions: np.ndarray | None = None,
) -> dict:
    """Test-block metrics for combined and head-specific quality."""

    actual = np.asarray(y_five_class, dtype=np.int64)
    combined = np.asarray(combined_proba, dtype=np.float64)
    decision_matrix = combined_for_decisions if combined_for_decisions is not None else combined
    predicted = np.argmax(decision_matrix, axis=1)
    if event_threshold is not None:
        from ml.swing_classifier.threshold import decisions_with_event_threshold

        predicted = decisions_with_event_threshold(decision_matrix, float(event_threshold))
    base = classification_metrics(actual, predicted)
    quiet = actual == CLASS_INDEX["no_swing"]
    no_swing_pred = predicted == CLASS_INDEX["no_swing"]
    coverage = float(np.mean(predicted != CLASS_INDEX["no_swing"]))
    metrics = {
        **{k: v for k, v in base.items() if k != "confusion"},
        "no_swing_recall": base["per_class"]["no_swing"]["recall"],
        "no_swing_precision": base["per_class"]["no_swing"]["precision"],
        "coverage": coverage,
    }
    if event_proba_positive is not None:
        event_actual = (actual != CLASS_INDEX["no_swing"]).astype(np.int64)
        event_metrics = _binary_metrics(event_actual, event_proba_positive)
        metrics["event_log_loss"] = event_metrics["log_loss"]
        metrics["event_skill"] = event_metrics["skill"]
        metrics["event_ece"] = event_metrics["ece"]
        metrics["no_sw_pr_auc"] = event_metrics["pr_auc"]
    if relation_higher_prob is not None and relation_y_higher is not None and relation_mask is not None:
        mask = np.asarray(relation_mask, dtype=bool)
        if mask.any():
            rel_actual = np.asarray(relation_y_higher, dtype=np.int64)[mask]
            rel_prob = np.asarray(relation_higher_prob, dtype=np.float64)[mask]
            rel_guess = (rel_prob >= 0.5).astype(np.int64)
            metrics["relation_bal_acc"] = float(np.mean(rel_guess == rel_actual))
    if direction_high_prob is not None and direction_y_high is not None and direction_mask is not None:
        mask = np.asarray(direction_mask, dtype=bool)
        if mask.any():
            dir_actual = np.asarray(direction_y_high, dtype=np.int64)[mask]
            dir_prob = np.asarray(direction_high_prob, dtype=np.float64)[mask]
            dir_guess = (dir_prob >= 0.5).astype(np.int64)
            metrics["conditional_direction_bal_acc"] = float(np.mean(dir_guess == dir_actual))
    families = family_probabilities_from_five_class(combined)
    quiet_actual = (actual == CLASS_INDEX["no_swing"]).astype(np.int64)
    quiet_metrics = _binary_metrics(quiet_actual, families["NO_SWING"])
    metrics["family_no_event_precision"] = quiet_metrics["precision"]
    metrics["family_no_event_recall"] = quiet_metrics["recall"]
    metrics["family_no_event_f1"] = quiet_metrics["f1"]
    metrics["family_no_event_pr_auc"] = quiet_metrics["pr_auc"]
    metrics["combined_log_loss"] = float(log_loss(actual, combined))
    return metrics