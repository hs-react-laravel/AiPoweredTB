"""Section 8 research validation gates."""

import pytest

from ml.swing_classifier.research_gate import evaluate_research_gate, evaluate_walk_forward_research_gate


def _scale(name: str, **test_kwargs) -> dict:
    base_test = {
        "skill": 0.31,
        "balanced_accuracy": 0.71,
        "brier": 0.5,
        "per_class": {
            "no_swing": {"recall": 0.30, "precision": 0.20, "f1": 0.24},
        },
    }
    base_test.update(test_kwargs)
    return {
        "name": name,
        "test": base_test,
        "validation_metrics": {
            "combined": {
                "ece": 0.05,
                "actual_no_swing_rate": 0.09,
                "predicted_no_swing_rate": 0.12,
            }
        },
    }


def test_research_gate_passes_when_targets_met():
    report = {
        "scales": [
            _scale("micro"),
            _scale("intermediate", skill=0.34),
            _scale("major"),
        ]
    }
    result = evaluate_research_gate(report)
    assert result["passed"] is True
    assert any(row["metric"] == "no_swing_precision" for row in result["checks"])


def test_research_gate_fails_on_low_no_swing_precision_despite_recall():
    report = {
        "scales": [
            _scale(
                "micro",
                per_class={"no_swing": {"recall": 0.90, "precision": 0.05, "f1": 0.09}},
            )
        ]
    }
    report["scales"][0]["validation_metrics"]["combined"]["predicted_no_swing_rate"] = 0.55
    result = evaluate_research_gate(report)
    assert result["passed"] is False
    precision_checks = [row for row in result["checks"] if row["metric"] == "no_swing_precision"]
    assert precision_checks and not precision_checks[0]["passed"]
    rate_checks = [row for row in result["checks"] if row["metric"] == "predicted_no_swing_rate"]
    assert rate_checks and not rate_checks[0]["passed"]


def test_walk_forward_gate_fold_share():
    wf = {
        "candidates": [
            {
                "experiment_id": "1.2.0-A",
                "scales": [
                    {"scale": "micro", "fold_count": 10, "positive_skill_folds": 7},
                ],
            }
        ]
    }
    result = evaluate_walk_forward_research_gate(wf)
    assert result["checks"][0]["passed"] is True
    wf["candidates"][0]["scales"][0]["positive_skill_folds"] = 4
    result = evaluate_walk_forward_research_gate(wf)
    assert result["passed"] is False