import numpy as np
import pytest

from ml.swing_classifier.calibrate import CLASS_INDEX, CLASSES
from ml.swing_classifier.threshold import (
    decisions_with_no_swing_threshold,
    equivalent_event_threshold,
    event_probability_from_matrix,
    no_swing_probability_from_matrix,
    select_no_swing_threshold,
)


def test_event_probability_is_complement_of_no_swing():
    matrix = np.zeros((2, 5))
    matrix[:, CLASS_INDEX["no_swing"]] = [0.2, 0.7]
    event = event_probability_from_matrix(matrix)
    assert event == pytest.approx([0.8, 0.3])


def test_no_swing_threshold_gate_never_mutates_probabilities():
    matrix = np.array([[0.1, 0.1, 0.1, 0.1, 0.6], [0.1, 0.6, 0.1, 0.1, 0.1]], dtype=np.float64)
    original = matrix.copy()
    guess = decisions_with_no_swing_threshold(matrix, 0.55)
    assert np.array_equal(matrix, original)
    assert guess[0] == CLASS_INDEX["no_swing"]
    assert guess[1] == CLASS_INDEX["HL"]


def test_select_no_swing_threshold_uses_validation_labels_only():
    proba = np.tile(0.1, (6, 5))
    proba[:, CLASS_INDEX["no_swing"]] = [0.2, 0.8, 0.3, 0.85, 0.1, 0.9]
    y = np.array([0, 4, 0, 4, 0, 4])
    threshold = select_no_swing_threshold(proba, y)
    assert 0.05 <= threshold <= 0.95
    guess = decisions_with_no_swing_threshold(proba, threshold)
    quiet = y == CLASS_INDEX["no_swing"]
    precision = (guess[quiet] == CLASS_INDEX["no_swing"]).mean()
    assert precision >= 0.5


def test_equivalent_event_threshold_complements_no_swing_gate():
    tau = 0.35
    assert equivalent_event_threshold(tau) == pytest.approx(0.65)