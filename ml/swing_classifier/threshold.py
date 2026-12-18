"""Event threshold selection and gated decisions (variant 1.1.5-A)."""

from __future__ import annotations

import numpy as np

from ml.swing_classifier.calibrate import CLASS_INDEX, CLASSES


def event_probability_from_matrix(proba: np.ndarray) -> np.ndarray:
    """Named-swing probability ``1 - p(no_swing)`` from a five-class matrix."""

    matrix = np.asarray(proba, dtype=np.float64)
    quiet = matrix[:, CLASS_INDEX["no_swing"]]
    return np.clip(1.0 - quiet, 0.0, 1.0)


def select_event_threshold(
    proba: np.ndarray,
    y_index: np.ndarray,
    *,
    grid: int = 41,
) -> float:
    """Pick a threshold on validation data maximizing no-swing F1 (never test data)."""

    event_prob = event_probability_from_matrix(proba)
    actual = np.asarray(y_index, dtype=np.int64)
    is_quiet = actual == CLASS_INDEX["no_swing"]
    if is_quiet.sum() < 1:
        return 0.5
    thresholds = np.linspace(0.05, 0.95, grid)
    best_threshold = 0.5
    best_score = -1.0
    for threshold in thresholds:
        predicted_quiet = event_prob < threshold
        hits = np.sum(predicted_quiet & is_quiet)
        predicted = int(predicted_quiet.sum())
        support = int(is_quiet.sum())
        precision = hits / predicted if predicted else 0.0
        recall = hits / support if support else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        if f1 > best_score:
            best_score = f1
            best_threshold = float(threshold)
    return best_threshold


def decisions_with_event_threshold(
    proba: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Argmax among legal named classes when ``p_event >= threshold``, else no swing."""

    matrix = np.asarray(proba, dtype=np.float64)
    event_prob = event_probability_from_matrix(matrix)
    guess = np.argmax(matrix, axis=1)
    quiet_index = CLASS_INDEX["no_swing"]
    guess = guess.copy()
    guess[event_prob < threshold] = quiet_index
    return guess