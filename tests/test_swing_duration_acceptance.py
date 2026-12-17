
from __future__ import annotations

import copy
import json

import pytest

from ml.swing_duration.acceptance import (
    AcceptancePolicy,
    GateCollector,
    evaluate_candidate,
    select_duration_model,
    evaluate_conformal_intervals,
    build_acceptance_matrix,
    save_acceptance_report,
    json_safe,
)


# =====================================================
# FIXTURES
# =====================================================

def make_bootstrap(
    skill=0.20,
    lower=0.05,
    horizon=45,
):

    results = {}

    for multiplier in (1, 2, 4):

        length = horizon * multiplier

        results[str(length)] = {

            "supported": True,

            "positive_lower_bound": (
                lower > 0
            ),

            "point_estimate": skill,

            "lower": lower,

            "upper": min(
                1.0,
                max(skill, lower) + 0.10,
            ),

            "confidence": 0.95,

            "resamples": 2000,

            "valid_fraction": 1.0,

            "block_length": length,

            "available_nonoverlapping_blocks": 30,

            "metric": "skill",
        }

    return {

        "horizon": horizon,

        "results": results,

        "sensitivity_complete": True,

        "robust_positive_skill": (
            lower > 0
        ),
    }


def make_report(
    candidate="raw_ml",
    target="pivot",
):

    primary_loss = {

        "baseline": 1.0,

        "raw_ml": 0.8,

        "calibrated_ml": 0.7,

    }[candidate]

    report = {

        "scale": "intermediate",

        "target": target,

        "candidate": candidate,

        "horizon": 45,

        "evaluation_id": (
            f"selection-{target}-v1"
        ),

        "primary_metric": (

            "integrated_brier"

            if target == "survival"

            else "mean_pinball"
        ),

        "support": {

            "observations": 10000,

            "unique_events": 500,
        },

        "integrity": {

            "no_leakage": True,

            "temporal_split_valid": True,

            "common_evaluation_sample": True,

            "frozen_predictions": True,

            "selection_partition": True,

            "invalid_predictions": 0,
        },

        "metrics": {

            "primary_loss": primary_loss,

            "baseline_loss": 1.0,

            "median_mae_skill": 0.10,

            "mean_quantile_calibration_error": 0.03,

            "coverage_50": 0.50,

            "coverage_80": 0.80,

            "mean_width_80": 20.0,

            "quantile_crossing_rate": 0.0,

            "interval_nesting_violations": 0,

            "duration_bounds_valid": True,

            "conditional_target_valid": True,

            "ece": 0.03,

            "monotonicity_violations": 0,

            "probability_violations": 0,

            "min_censoring_survival": 0.50,

            "required_horizons_supported": True,
        },
    }

    if candidate != "baseline":

        report["bootstrap"] = make_bootstrap(

            skill=1.0 - primary_loss
        )

    if candidate == "calibrated_ml":

        report["calibration"] = {

            "separate_fit_partition": True,

            "common_raw_sample": True,

            "raw_loss": 0.8,

            "bootstrap": make_bootstrap(

                skill=1.0 - 0.7 / 0.8,

                lower=0.02,
            ),
        }

    return report


@pytest.fixture
def candidates():

    return {

        name: make_report(name)

        for name in (

            "baseline",

            "raw_ml",

            "calibrated_ml",
        )
    }


def evaluate_raw(report):

    return evaluate_candidate(

        report=report,

        scale="intermediate",

        target="pivot",

        candidate="raw_ml",
    )


def select(reports):

    return select_duration_model(

        reports=reports,

        scale="intermediate",

        target="pivot",
    )


# =====================================================
# POLICY
# =====================================================

def test_default_policy():

    policy = AcceptancePolicy()

    assert policy.min_unique_events == 100

    assert policy.min_primary_skill == 0.02


def test_invalid_policy():

    with pytest.raises(ValueError):

        AcceptancePolicy(
            min_observations=0
        )


def test_invalid_probability_policy():

    with pytest.raises(ValueError):

        AcceptancePolicy(
            max_ece=1.5
        )


def test_invalid_block_policy():

    with pytest.raises(ValueError):

        AcceptancePolicy(
            block_multipliers=(1, 4)
        )


# =====================================================
# COMMON GATES
# =====================================================

def test_valid_raw_candidate():

    result = evaluate_raw(
        make_report()
    )

    assert result["accepted"]


def test_missing_observations():

    report = make_report()

    del report["support"]["observations"]

    assert not evaluate_raw(
        report
    )["accepted"]


def test_insufficient_events():

    report = make_report()

    report["support"]["unique_events"] = 20

    assert not evaluate_raw(
        report
    )["accepted"]


def test_inconsistent_support():

    report = make_report()

    report["support"]["unique_events"] = 20000

    assert not evaluate_raw(
        report
    )["accepted"]


def test_data_leakage():

    report = make_report()

    report["integrity"]["no_leakage"] = False

    result = evaluate_raw(report)

    assert not result["accepted"]

    assert "integrity.no_leakage" in (
        result["failed_gates"]
    )


def test_invalid_predictions():

    report = make_report()

    report["integrity"]["invalid_predictions"] = 1

    assert not evaluate_raw(
        report
    )["accepted"]


def test_missing_integrity_flag():

    report = make_report()

    del report["integrity"]["frozen_predictions"]

    assert not evaluate_raw(
        report
    )["accepted"]


def test_test_partition_not_for_selection():

    report = make_report()

    report["integrity"]["selection_partition"] = False

    assert not evaluate_raw(
        report
    )["accepted"]


def test_wrong_horizon():

    report = make_report()

    report["horizon"] = 9

    assert not evaluate_raw(
        report
    )["accepted"]


def test_wrong_target():

    report = make_report()

    report["target"] = "confirmation"

    assert not evaluate_raw(
        report
    )["accepted"]


def test_wrong_primary_metric():

    report = make_report()

    report["primary_metric"] = "accuracy"

    assert not evaluate_raw(
        report
    )["accepted"]


# =====================================================
# BOOTSTRAP GATES
# =====================================================

def test_negative_lower_bound():

    report = make_report()

    report["bootstrap"]["results"]["90"][
        "lower"
    ] = -0.01

    assert not evaluate_raw(
        report
    )["accepted"]


def test_zero_lower_bound():

    report = make_report()

    report["bootstrap"]["results"]["90"][
        "lower"
    ] = 0.0

    assert not evaluate_raw(
        report
    )["accepted"]


def test_missing_block_length():

    report = make_report()

    del report["bootstrap"]["results"]["180"]

    assert not evaluate_raw(
        report
    )["accepted"]


def test_unsupported_block_length():

    report = make_report()

    report["bootstrap"]["results"]["180"][
        "supported"
    ] = False

    assert not evaluate_raw(
        report
    )["accepted"]


def test_insufficient_blocks():

    report = make_report()

    report["bootstrap"]["results"]["90"][
        "available_nonoverlapping_blocks"
    ] = 5

    assert not evaluate_raw(
        report
    )["accepted"]


def test_insufficient_resamples():

    report = make_report()

    report["bootstrap"]["results"]["90"][
        "resamples"
    ] = 100

    assert not evaluate_raw(
        report
    )["accepted"]


def test_invalid_resample_fraction():

    report = make_report()

    report["bootstrap"]["results"]["90"][
        "valid_fraction"
    ] = 0.80

    assert not evaluate_raw(
        report
    )["accepted"]


def test_wrong_confidence_level():

    report = make_report()

    report["bootstrap"]["results"]["90"][
        "confidence"
    ] = 0.90

    assert not evaluate_raw(
        report
    )["accepted"]


def test_nan_skill():

    report = make_report()

    report["bootstrap"]["results"]["90"][
        "point_estimate"
    ] = float("nan")

    assert not evaluate_raw(
        report
    )["accepted"]


def test_inconsistent_skill():

    report = make_report()

    report["bootstrap"]["results"]["90"][
        "point_estimate"
    ] = 0.40

    assert not evaluate_raw(
        report
    )["accepted"]


def test_wrong_bootstrap_metric():

    report = make_report()

    report["bootstrap"]["results"]["90"][
        "metric"
    ] = "improvement"

    assert not evaluate_raw(
        report
    )["accepted"]


def test_loss_consistency():

    report = make_report()

    report["metrics"]["primary_loss"] = 0.95

    assert not evaluate_raw(
        report
    )["accepted"]


def test_insufficient_primary_skill():

    report = make_report()

    report["metrics"]["primary_loss"] = 0.99

    report["bootstrap"] = make_bootstrap(

        skill=0.01,

        lower=0.001,
    )

    assert not evaluate_raw(
        report
    )["accepted"]


# =====================================================
# QUANTILE GATES
# =====================================================

def test_low_coverage_50():

    report = make_report()

    report["metrics"]["coverage_50"] = 0.30

    assert not evaluate_raw(
        report
    )["accepted"]


def test_low_coverage_80():

    report = make_report()

    report["metrics"]["coverage_80"] = 0.60

    assert not evaluate_raw(
        report
    )["accepted"]


def test_excessive_interval_width():

    report = make_report()

    report["metrics"]["mean_width_80"] = 44

    assert not evaluate_raw(
        report
    )["accepted"]


def test_quantile_crossing():

    report = make_report()

    report["metrics"]["quantile_crossing_rate"] = 0.01

    assert not evaluate_raw(
        report
    )["accepted"]


def test_negative_median_skill():

    report = make_report()

    report["metrics"]["median_mae_skill"] = -0.10

    assert not evaluate_raw(
        report
    )["accepted"]


def test_bad_quantile_calibration():

    report = make_report()

    report["metrics"][
        "mean_quantile_calibration_error"
    ] = 0.15

    assert not evaluate_raw(
        report
    )["accepted"]


# =====================================================
# SURVIVAL GATES
# =====================================================

def evaluate_survival(report):

    return evaluate_candidate(

        report,

        "intermediate",

        "survival",

        "raw_ml",
    )


def test_valid_survival_candidate():

    report = make_report(
        target="survival"
    )

    assert evaluate_survival(
        report
    )["accepted"]


def test_bad_survival_calibration():

    report = make_report(
        target="survival"
    )

    report["metrics"]["ece"] = 0.20

    assert not evaluate_survival(
        report
    )["accepted"]


def test_survival_monotonicity():

    report = make_report(
        target="survival"
    )

    report["metrics"][
        "monotonicity_violations"
    ] = 1

    assert not evaluate_survival(
        report
    )["accepted"]


def test_probability_violations():

    report = make_report(
        target="survival"
    )

    report["metrics"][
        "probability_violations"
    ] = 1

    assert not evaluate_survival(
        report
    )["accepted"]


def test_insufficient_censoring_support():

    report = make_report(
        target="survival"
    )

    report["metrics"][
        "min_censoring_survival"
    ] = 0.02

    assert not evaluate_survival(
        report
    )["accepted"]


def test_unsupported_horizons():

    report = make_report(
        target="survival"
    )

    report["metrics"][
        "required_horizons_supported"
    ] = False

    assert not evaluate_survival(
        report
    )["accepted"]


# =====================================================
# MODEL SELECTION
# =====================================================

def test_select_calibrated(candidates):

    result = select(candidates)

    assert result["selected"] == "calibrated_ml"

    assert result["prediction_enabled"]


def test_select_raw(candidates):

    candidates["calibrated_ml"]["calibration"][
        "separate_fit_partition"
    ] = False

    result = select(candidates)

    assert result["selected"] == "raw_ml"


def test_select_baseline(candidates):

    for name in (
        "calibrated_ml",
        "raw_ml",
    ):

        candidates[name]["bootstrap"]["results"]["90"][
            "lower"
        ] = -0.01

    result = select(candidates)

    assert result["selected"] == "baseline"


def test_abstain(candidates):

    for report in candidates.values():

        report["integrity"]["no_leakage"] = False

    result = select(candidates)

    assert result["selected"] == "abstain"

    assert not result["prediction_enabled"]


def test_missing_candidates():

    result = select({})

    assert result["selected"] == "abstain"


def test_baseline_only():

    result = select({

        "baseline": make_report("baseline"),
    })

    assert result["selected"] == "baseline"


def test_missing_baseline_reference(candidates):

    del candidates["baseline"]

    result = select(candidates)

    assert result["selected"] == "abstain"


def test_baseline_sample_mismatch(candidates):

    candidates["baseline"][
        "evaluation_id"
    ] = "different-sample"

    result = select(candidates)

    assert result["selected"] == "baseline"


def test_baseline_loss_mismatch(candidates):

    candidates["baseline"]["metrics"][
        "primary_loss"
    ] = 2.0

    result = select(candidates)

    assert result["selected"] == "baseline"


def test_calibration_raw_loss_mismatch(candidates):

    candidates["calibrated_ml"]["calibration"][
        "raw_loss"
    ] = 0.9

    result = select(candidates)

    assert result["selected"] == "raw_ml"


def test_calibration_no_positive_bound(candidates):

    candidates["calibrated_ml"]["calibration"][
        "bootstrap"
    ]["results"]["90"]["lower"] = -0.01

    result = select(candidates)

    assert result["selected"] == "raw_ml"


def test_invalid_baseline_reference(candidates):

    candidates["baseline"]["integrity"][
        "no_leakage"
    ] = False

    result = select(candidates)

    assert result["selected"] == "abstain"


def test_no_report_mutation(candidates):

    original = copy.deepcopy(candidates)

    select(candidates)

    assert candidates == original


# =====================================================
# CONFORMAL INTERVAL GATES
# =====================================================

def make_conformal_report():

    report = make_report()

    report["calibration"] = {

        "separate_fit_partition": True,

        "common_raw_sample": True,
    }

    report["intervals"] = {

        level: {

            "calibrated_score": 8.0,

            "raw_score": 10.0,

            "bootstrap": make_bootstrap(
                skill=0.20
            ),
        }

        for level in ("50", "80")
    }

    return report


def test_conformal_accepted():

    result = evaluate_conformal_intervals(

        make_conformal_report(),

        "intermediate",
    )

    assert result["accepted"]


def test_conformal_rejected():

    report = make_conformal_report()

    report["metrics"]["mean_width_80"] = 44

    result = evaluate_conformal_intervals(

        report,

        "intermediate",
    )

    assert not result["accepted"]


def test_conformal_interval_score_failure():

    report = make_conformal_report()

    report["intervals"]["80"][
        "calibrated_score"
    ] = 12.0

    result = evaluate_conformal_intervals(

        report,

        "intermediate",
    )

    assert not result["accepted"]


# =====================================================
# ACCEPTANCE MATRIX
# =====================================================

def test_complete_matrix():

    result = build_acceptance_matrix({})

    assert set(result) == {

        "micro",

        "intermediate",

        "major",
    }

    for targets in result.values():

        assert len(targets) == 3

        for decision in targets.values():

            assert decision["selected"] == "abstain"


def test_independent_target_selection(candidates):

    result = build_acceptance_matrix({

        "intermediate": {

            "pivot": candidates,
        },
    })

    assert result["intermediate"]["pivot"][
        "selected"
    ] == "calibrated_ml"

    assert result["intermediate"]["survival"][
        "selected"
    ] == "abstain"


# =====================================================
# REPORT PERSISTENCE
# =====================================================

def test_json_safe_nonfinite():

    result = json_safe({

        "nan": float("nan"),

        "inf": float("inf"),
    })

    assert result == {

        "nan": None,

        "inf": None,
    }


def test_save_report(candidates, tmp_path):

    result = select(candidates)

    path = tmp_path / "acceptance.json"

    save_acceptance_report(
        result,
        path,
    )

    restored = json.loads(

        path.read_text(
            encoding="utf-8"
        )
    )

    assert restored["selected"] == (
        "calibrated_ml"
    )


def test_missing_metric_fails_closed():

    gates = GateCollector()

    gates.minimum(

        {},

        "missing.metric",

        0.02,
    )

    assert not gates.passed
