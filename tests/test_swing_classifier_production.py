import json
from pathlib import Path

import numpy as np
import pytest

from ml.swing_classifier.calibrate import CLASSES
from ml.swing_classifier.production.confidence import ConfidencePolicy, apply_confidence_policy
from ml.swing_classifier.production.config import default_release_spec_path, load_release_spec
from ml.swing_classifier.production.model_selector import assemble_release
from ml.swing_classifier.production.predictor import ProductionSwingClassifier, format_prediction_record
from ml.swing_classifier.production.validation_gate import validate_release


@pytest.fixture(scope="module")
def release_dir(tmp_path_factory):
    spec = load_release_spec()
    root = Path("models/swing_classifier/experiments")
    if not (root / "1.2.0-G").is_dir():
        pytest.skip("experiment 1.2.0-G artifacts not available")
    out = tmp_path_factory.mktemp("release_120")
    spec = dict(spec)
    spec["release_root"] = str(out).replace("\\", "/")
    return assemble_release(spec)


def test_release_spec_loads():
    spec = load_release_spec(default_release_spec_path())
    assert spec["version"] == "1.2.0"
    assert "micro" in spec["scales"]


def test_assembled_release_validates(release_dir):
    report = validate_release(release_dir)
    assert report["passed"]


def test_production_classifier_loads(release_dir):
    prod = ProductionSwingClassifier.load(release_dir)
    assert prod.model_version == "1.2.0"
    assert "micro" in prod.manifest.get("scales", {})


def test_prediction_record_probabilities_sum():
    row = {"scale": "micro", "horizon": 9, "open_time_ms": 1, "available_at_ms": 2, "bar_index": 10}
    row["predict_bar"] = True
    row["prediction_event"] = True
    for name in CLASSES:
        row[f"p_{name}"] = 0.2 if name == "HH" else (0.8 if name == "no_swing" else 0.0)
    row["last_relation"] = "HL"
    row["last_direction"] = 1.0
    record = format_prediction_record(
        row,
        model_version="1.2.0",
        symbol="BTCUSDT",
        timeframe="15m",
        scale_manifest={"architecture": "multiclass", "source_experiment": "1.1.4"},
        policy=ConfidencePolicy(),
    )
    assert record["status"] in {"swing", "no_swing", "uncertain", "not_ready"}
    if record["status"] != "not_ready":
        assert np.isclose(sum(record["probabilities"].values()), 1.0)


def test_confidence_abstains_on_low_event_mass():
    probs = {"HH": 0.35, "HL": 0.0, "LH": 0.0, "LL": 0.0, "no_swing": 0.45}
    _, status, _ = apply_confidence_policy(probs, policy=ConfidencePolicy(min_event_probability=0.75))
    assert status == "uncertain"