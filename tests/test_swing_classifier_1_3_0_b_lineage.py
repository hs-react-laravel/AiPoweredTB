"""1.3.0-B event-classification experiment lineage."""

import pytest

from ml.swing_classifier.experiments import (
    experiment_spec,
    lineage_experiment_ids,
    lineage_manifest_for_experiment,
    lineage_spec,
    swing_params_for_experiment,
)


def test_event_lineage_lists_five_experiments():
    ids = lineage_experiment_ids(lineage_key="1.3.0-B")
    assert ids == (
        "1.3.0-B0",
        "1.3.0-B1",
        "1.3.0-B2",
        "1.3.0-B3",
        "1.3.0-B4",
    )


def test_b0_is_flat_modern_feature_stack():
    params, days = swing_params_for_experiment("1.3.0-B0")
    assert days == 720
    assert params.hierarchical is False
    assert params.swing_history_features is True
    assert params.multi_scale_context is True


def test_b1_is_unweighted_staged():
    params, _ = swing_params_for_experiment("1.3.0-B1")
    assert params.hierarchical_variant == "D"
    assert params.event_head_class_weight is False


def test_b2_weights_event_head():
    params, _ = swing_params_for_experiment("1.3.0-B2")
    assert params.event_head_class_weight is True
    assert params.max_class_weight == pytest.approx(15.0)


def test_b3_platt_calibration():
    params, _ = swing_params_for_experiment("1.3.0-B3")
    assert params.staged_head_calibration == "platt"
    assert params.multi_horizon_calibration == "platt"
    assert params.multi_horizon_event is True


def test_b4_hazard_survival_head():
    params, _ = swing_params_for_experiment("1.3.0-B4")
    assert params.multi_horizon_variant == "C"
    assert params.multi_horizon_calibration == "hazard"


def test_lineage_manifest_resolves_per_id():
    assert lineage_manifest_for_experiment("1.3.0-B2") is not None
    assert "objective" in lineage_spec("1.3.0-B2")
    assert experiment_spec("1.3.0-B2")["title"].startswith("1.3.0-B2")