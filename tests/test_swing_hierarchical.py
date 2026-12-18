"""Hierarchical probability composition."""

import numpy as np
import pytest

from ml.swing_classifier.calibrate import CLASS_INDEX
from ml.swing_classifier.hierarchical import combine_hierarchical, combine_probabilities
from ml.swing_classifier.relation_classifier import relation_higher_label_index
from ml.swing_classifier.threshold import decisions_with_event_threshold, select_event_threshold


def test_combine_probabilities_sums_to_one():
    combined = combine_probabilities(
        np.array([0.82]),
        np.array([0.70]),
        np.array([-1.0]),
    )
    assert combined.sum(axis=1) == pytest.approx([1.0])
    assert combined[0, CLASS_INDEX["HH"]] == pytest.approx(0.82 * 0.70)
    assert combined[0, CLASS_INDEX["no_swing"]] == pytest.approx(0.18)


def test_event_zero_is_all_no_swing():
    combined = combine_probabilities(np.array([0.0]), np.array([0.9]), np.array([-1.0]))
    assert combined[0, CLASS_INDEX["no_swing"]] == pytest.approx(1.0)
    assert combined[0, CLASS_INDEX["HH"]] == pytest.approx(0.0)


def test_event_one_has_no_no_swing_mass():
    combined = combine_probabilities(np.array([1.0]), np.array([0.4]), np.array([-1.0]))
    assert combined[0, CLASS_INDEX["no_swing"]] == pytest.approx(0.0)


def test_after_high_maps_higher_to_hl():
    combined = combine_probabilities(np.array([0.6]), np.array([0.75]), np.array([1.0]))
    assert combined[0, CLASS_INDEX["HL"]] == pytest.approx(0.6 * 0.75)
    assert combined[0, CLASS_INDEX["HH"]] == pytest.approx(0.0)


def test_relation_labels_exclude_no_swing():
    labels = np.array(["HH", "no_swing", "LH"], dtype=object)
    encoded, mask = relation_higher_label_index(labels)
    assert mask.tolist() == [True, False, True]
    assert encoded[0] == 1
    assert encoded[2] == 0


def test_threshold_policy_can_force_no_swing():
    proba = np.zeros((1, 5), dtype=np.float64)
    proba[0, CLASS_INDEX["HH"]] = 0.7
    proba[0, CLASS_INDEX["no_swing"]] = 0.3
    guess = decisions_with_event_threshold(proba, threshold=0.8)
    assert guess[0] == CLASS_INDEX["no_swing"]


def test_select_event_threshold_uses_validation_labels():
    rows = 40
    proba = np.tile(0.2, (rows, 5))
    proba[:, CLASS_INDEX["no_swing"]] = 0.8
    actual = np.array([CLASS_INDEX["no_swing"]] * 20 + [CLASS_INDEX["HH"]] * 20)
    threshold = select_event_threshold(proba, actual)
    assert 0.05 <= threshold <= 0.95


def test_legacy_combine_still_available():
    event = np.array([[0.2, 0.8]])
    shape = np.array([[0.3, 0.7]])
    after_low = combine_hierarchical(event, shape, np.array([-1.0]))
    assert after_low[0, CLASS_INDEX["HH"]] == pytest.approx(0.8 * 0.7)