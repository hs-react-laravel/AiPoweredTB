from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from features.spec import FeatureParams
from ml.swing_classifier.correctness.manifest import resolve_repo_path
from ml.swing_classifier.correctness.synthetic import synthetic_market_candles
from ml.swing_classifier.train import SwingParams, train_swing_classifier


def load_comparison_config(path: Path | None = None) -> dict[str, Any]:
    location = path or resolve_repo_path("configs/swing_classifier/comparison_1_3_0.json")
    return json.loads(location.read_text(encoding="utf-8"))


def comparison_candles(config: dict[str, Any] | None = None) -> "pd.DataFrame":
    import pandas as pd

    data = config or load_comparison_config()
    spec = data.get("candles") or {}
    if spec.get("generator") != "synthetic_market":
        raise ValueError(f"unsupported candle generator: {spec.get('generator')!r}")
    return synthetic_market_candles(spec)


def run_a4_comparison_training(*, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train on the fixed comparison dataset and verify split boundaries."""

    data = config or load_comparison_config()
    candles = comparison_candles(data)
    train_spec = data.get("train") or {}
    params = SwingParams(
        scales=tuple(train_spec.get("scales") or ("micro",)),
        coverage_quantile=float(train_spec.get("coverage_quantile", 0.6)),
        train_fraction=float(train_spec.get("train_fraction", 0.6)),
        calibration_fraction=float(train_spec.get("calibration_fraction", 0.2)),
        n_estimators=int(train_spec.get("n_estimators", 30)),
        learning_rate=float(train_spec.get("learning_rate", 0.1)),
        num_leaves=int(train_spec.get("num_leaves", 15)),
        min_child_samples=int(train_spec.get("min_child_samples", 5)),
        early_stopping_rounds=int(train_spec.get("early_stopping_rounds", 8)),
    )
    classifier = train_swing_classifier(
        candles,
        FeatureParams(norm_window=20, swing_left=1, swing_right=1),
        params,
        symbol=str(data.get("symbol", "BTCUSDT")),
        timeframe=str(data.get("timeframe", "15m")),
    )
    expectations = data.get("split_expectations") or {}
    checks: list[dict[str, Any]] = []
    for scale_report in classifier.report.get("scales") or []:
        name = scale_report["name"]
        spec = expectations.get(name) or {}
        splits = scale_report.get("splits") or {}
        if spec.get("require_purged_train_rows"):
            ok = int(splits.get("purged_train", 0)) > 0
            checks.append(
                {
                    "name": f"{name} purged_train_rows",
                    "passed": ok,
                    "detail": f"purged_train={splits.get('purged_train')}",
                }
            )
        if spec.get("fit_max_label_end_lt_validation_first_bar"):
            fit = splits.get("fit") or {}
            validation = splits.get("validation") or {}
            ok = int(fit.get("max_label_end", 0)) < int(validation.get("first_bar", 0))
            checks.append(
                {
                    "name": f"{name} fit before validation",
                    "passed": ok,
                    "detail": f"max_label_end={fit.get('max_label_end')} first_validation={validation.get('first_bar')}",
                }
            )
        if spec.get("calibration_max_label_end_lt_test_first_bar"):
            calibration = splits.get("calibration") or {}
            test = splits.get("test") or {}
            ok = int(calibration.get("max_label_end", 0)) < int(test.get("first_bar", 0))
            checks.append(
                {
                    "name": f"{name} calibration before test",
                    "passed": ok,
                    "detail": (
                        f"cal_max_label_end={calibration.get('max_label_end')} test_first={test.get('first_bar')}"
                    ),
                }
            )
        if spec.get("test_rows_min") is not None:
            test = splits.get("test") or {}
            rows = int(test.get("rows", 0))
            ok = rows >= int(spec["test_rows_min"])
            checks.append(
                {"name": f"{name} test_rows", "passed": ok, "detail": f"rows={rows}"}
            )
    passed = all(row["passed"] for row in checks)
    return {
        "experiment_id": "1.3.0-A4",
        "passed": passed,
        "checks": checks,
        "series_rows": len(candles),
    }