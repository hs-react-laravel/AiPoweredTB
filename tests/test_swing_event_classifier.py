from ml.swing_classifier.event_classifier import default_event_params, event_targets
import numpy as np
import pytest


def test_event_targets_ignore_unknown_labels():
    labels = np.array(["HH", "", "no_swing"], dtype=object)
    with pytest.raises(ValueError):
        event_targets(labels)


def test_event_targets_encode_no_swing_as_zero():
    labels = np.array(["HH", "no_swing"], dtype=object)
    encoded, mask = event_targets(labels)
    assert mask.all()
    assert encoded.tolist() == [1, 0]


def test_default_event_params_are_binary():
    settings = default_event_params("micro")
    assert settings["objective"] == "binary"
    assert settings["_n_estimators"] >= 200