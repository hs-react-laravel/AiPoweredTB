"""1.2.0 research experiment lineage."""

import pytest

from ml.swing_classifier.experiments import (
    lineage_experiment_ids,
    lineage_spec,
    swing_params_for_experiment,
)
from ml.swing_classifier.multi_horizon.config import horizon_grid
from ml.swing_classifier.research_gate import evaluate_research_gate


def test_lineage_lists_seven_experiments():
    ids = lineage_experiment_ids()
    assert ids == (
        "1.2.0-A",
        "1.2.0-B",
        "1.2.0-C",
        "1.2.0-D",
        "1.2.0-E",
        "1.2.0-F",
        "1.2.0-G",
    )


def test_experiment_a_is_unweighted_baseline_without_regime():
    params, _ = swing_params_for_experiment("1.2.0-A")
    assert params.hierarchical_variant == "D"
    assert params.event_head_class_weight is False
    assert params.direction_head_class_weight is False
    assert params.regime_path is None


def test_experiment_b_weights_event_head():
    params, _ = swing_params_for_experiment("1.2.0-B")
    assert params.event_head_class_weight is True
    assert params.max_class_weight == pytest.approx(15.0)


def test_experiment_c_scales_horizons():
    params, _ = swing_params_for_experiment("1.2.0-C")
    assert params.coverage_quantile == pytest.approx(0.75)
    assert params.horizon_grid_scale == pytest.approx(0.65)
    assert params.multi_horizon_event is True
    grid = horizon_grid("micro", 9, grid_scale=params.horizon_grid_scale)
    assert grid[0] == 2


def test_experiment_d_platt_calibration_flags():
    params, _ = swing_params_for_experiment("1.2.0-D")
    assert params.staged_head_calibration == "platt"
    assert params.multi_horizon_calibration == "platt"


def test_experiment_e_survival_hazard():
    params, _ = swing_params_for_experiment("1.2.0-E")
    assert params.multi_horizon_variant == "C"
    assert params.multi_horizon_calibration == "hazard"


def test_experiment_f_enables_regime_detector():
    params, _ = swing_params_for_experiment("1.2.0-F")
    assert params.regime_path == "models/regime_detector"


def test_lineage_metadata_objectives():
    assert "objective" in lineage_spec("1.2.0-A")
    assert "modification" in lineage_spec("1.2.0-G")


def test_research_gate_runs_on_minimal_report():
    report = {
        "scales": [
            {
                "name": "micro",
                "test": {
                    "skill": 0.31,
                    "balanced_accuracy": 0.71,
                    "per_class": {"no_swing": {"recall": 0.30}},
                },
            }
        ]
    }
    result = evaluate_research_gate(report)
    assert "passed" in result
    assert result["checks"]