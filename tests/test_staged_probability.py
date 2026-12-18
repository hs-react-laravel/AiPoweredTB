import numpy as np
import pytest

from ml.swing_classifier.direction_classifier import direction_family_label_index
from ml.swing_classifier.staged_probability import (
    combine_family_probabilities_scalar,
    staged_legal_probabilities,
    staged_to_five_class,
)


def test_combine_family_example_from_architecture_doc():
    fused = combine_family_probabilities_scalar(0.75, 0.80)
    assert fused["HIGH"] == pytest.approx(0.60)
    assert fused["LOW"] == pytest.approx(0.15)
    assert fused["NO_SWING"] == pytest.approx(0.25)
    assert sum(fused.values()) == pytest.approx(1.0)


def test_staged_to_five_class_after_low():
    direction = np.array([-1.0])
    matrix = staged_to_five_class(np.array([0.75]), np.array([0.80]), direction)
    assert matrix[0].sum() == pytest.approx(1.0)
    assert matrix[0, 0] == pytest.approx(0.60)  # HH
    assert matrix[0, 2] == pytest.approx(0.15)  # LH
    assert matrix[0, 4] == pytest.approx(0.25)  # no_swing


def test_direction_family_labels():
    labels = np.array(["HH", "HL", "LH", "LL", "no_swing"], dtype=object)
    encoded, mask = direction_family_label_index(labels)
    assert mask.tolist() == [True, True, True, True, False]
    assert encoded[mask].tolist() == [1, 0, 1, 0]


def test_staged_legal_mask_zeros_impossible_classes():
    matrix = staged_legal_probabilities(
        np.array([0.9, 0.9]),
        np.array([0.6, 0.4]),
        np.array([-1.0, 1.0]),
    )
    assert matrix[0, 1] == 0.0  # HL illegal after low
    assert matrix[1, 0] == 0.0  # HH illegal after high
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)