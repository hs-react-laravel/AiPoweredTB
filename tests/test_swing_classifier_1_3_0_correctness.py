"""1.3.0-A correctness and reproducibility lineage."""

import json
from pathlib import Path

import pytest

from ml.swing_classifier.correctness.gate import run_acceptance_gate, run_correctness_experiment
from ml.swing_classifier.correctness.manifest import (
    correctness_experiment_ids,
    load_correctness_manifest,
    resolve_repo_path,
)


def test_correctness_manifest_lists_five_experiments():
    ids = correctness_experiment_ids()
    assert ids == (
        "1.3.0-A0",
        "1.3.0-A1",
        "1.3.0-A2",
        "1.3.0-A3",
        "1.3.0-A4",
    )


def test_comparison_and_champion_configs_load():
    comparison = json.loads(resolve_repo_path("configs/swing_classifier/comparison_1_3_0.json").read_text())
    champion = json.loads(resolve_repo_path("configs/swing_classifier/champion_1_2_0_frozen.json").read_text())
    assert comparison["candles"]["seed"] == 2
    assert champion["source_experiment"] == "1.2.0-G"


@pytest.mark.parametrize("experiment_id", correctness_experiment_ids())
def test_correctness_experiment_passes(experiment_id: str):
    if experiment_id == "1.3.0-A1":
        release = resolve_repo_path("models/swing_classifier/releases/1.2.0/swing_report.json")
        if not release.is_file():
            pytest.skip("local 1.2.0 release not present")
    result = run_correctness_experiment(experiment_id)
    assert result.get("passed"), result


def test_acceptance_gate_passes():
    if not resolve_repo_path("models/swing_classifier/releases/1.2.0/swing_report.json").is_file():
        pytest.skip("local 1.2.0 release not present")
    report = run_acceptance_gate(write_report=False)
    assert report["passed"]
    manifest = load_correctness_manifest()
    assert manifest["acceptance_gate"]["require_all_experiments"]