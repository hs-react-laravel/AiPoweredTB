import numpy as np
import pytest

from ml.swing_classifier.calibrate import CLASS_INDEX
from ml.swing_classifier.threshold import event_probability_from_matrix


def test_event_probability_is_complement_of_no_swing():
    matrix = np.zeros((2, 5))
    matrix[:, CLASS_INDEX["no_swing"]] = [0.2, 0.7]
    event = event_probability_from_matrix(matrix)
    assert event == pytest.approx([0.8, 0.3])