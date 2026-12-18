"""Swing-classifier roadmap experiment registry."""

import pytest

from ml.swing_classifier.experiments import (
    experiment_ids,
    experiment_spec,
    list_experiments,
    output_root,
    swing_params_for_experiment,
)
from ml.swing_classifier.features_contract import classifier_feature_columns


def test_manifest_lists_roadmap_versions():
    ids = experiment_ids()
    assert "1.1.0" in ids
    assert "1.2.0" in ids
    assert "1.1.3" in ids


def test_baseline_110_disables_active_development():
    params, days = swing_params_for_experiment("1.1.0")
    assert days == 720
    assert params.active_development is False
    assert params.hierarchical is False
    assert params.event_sampling is True
    assert "active_leg_atr" not in classifier_feature_columns(params)


def test_production_120_matches_current_default_flags():
    params, days = swing_params_for_experiment("1.2.0")
    assert days == 720
    assert params.active_development is True
    assert params.hierarchical is True
    assert params.swing_history_features is False


def test_hierarchical_experiment_variants():
    params_a, _ = swing_params_for_experiment("1.1.5-A")
    params_b, _ = swing_params_for_experiment("1.1.5-B")
    params_c, _ = swing_params_for_experiment("1.1.5-C")
    assert params_a.hierarchical_variant == "A"
    assert params_b.hierarchical_variant == "B"
    assert params_c.hierarchical_variant == "C"
    assert params_b.multi_scale_context is True


def test_history_experiment_enables_columns():
    params, _days = swing_params_for_experiment("1.1.3")
    assert params.swing_history_features is True
    assert "swing_relation_lag_2" in classifier_feature_columns(params)


def test_output_root_is_under_models():
    root = output_root()
    assert "experiments" in str(root).replace("\\", "/")


def test_list_experiments_includes_titles():
    text = list_experiments()
    assert "1.1.2" in text
    assert "Active leg" in text


def test_experiment_spec_has_title():
    spec = experiment_spec("1.1.5")
    assert spec["hierarchical"] is True
    assert spec["title"]


def test_multi_horizon_experiment_variants():
    params_a, _ = swing_params_for_experiment("1.1.6-A")
    params_b, _ = swing_params_for_experiment("1.1.6-B")
    params_c, _ = swing_params_for_experiment("1.1.6-C")
    assert params_a.multi_horizon_event is True
    assert params_a.multi_horizon_variant == "A"
    assert params_b.multi_horizon_variant == "B"
    assert params_c.multi_horizon_variant == "C"


def test_staged_architecture_experiment_120_a():
    params, _ = swing_params_for_experiment("1.2.0-A")
    assert params.hierarchical_variant == "D"
    assert params.hierarchical is True
    assert params.multi_scale_context is True
    assert params.event_head_class_weight is False


def test_multi_horizon_d_experiments():
    params_d1, _ = swing_params_for_experiment("1.1.6-D1")
    params_d2, _ = swing_params_for_experiment("1.1.6-D2")
    params_d3, _ = swing_params_for_experiment("1.1.6-D3")
    params_d4, _ = swing_params_for_experiment("1.1.6-D4")
    params_d5, _ = swing_params_for_experiment("1.1.6-D5")
    params_d6, _ = swing_params_for_experiment("1.1.6-D6")
    assert params_d1.multi_horizon_diagnostics is True
    assert params_d2.event_head_class_weight is False
    assert params_d3.multi_horizon_calibration == "platt"
    assert params_d4.multi_horizon_calibration == "isotonic"
    assert params_d5.multi_horizon_calibration == "hazard"
    assert params_d5.multi_horizon_variant == "C"
    assert params_d6.multi_horizon_integration_report is True