from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from features.spec import FeatureParams
from ml.swing_classifier.calibrate import apply_temperature, legal_mask
from ml.swing_classifier.correctness.comparison import comparison_candles, load_comparison_config
from ml.swing_classifier.hierarchical import blend_probabilities
from ml.swing_classifier.predict import PROBABILITY_COLUMNS, SwingClassifier
from ml.swing_classifier.scoring import compute_scale_probabilities
from ml.swing_classifier.train import SwingParams, point_in_time_all, train_swing_classifier


def _check(name: str, ok: bool, detail: str = "") -> dict[str, Any]:
    return {"name": name, "passed": bool(ok), "detail": detail}


def training_inference_parity(
    classifier: SwingClassifier,
    candles,
    *,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Compare training test-block probabilities with ``predict`` on the same bars."""

    parity = getattr(classifier, "evaluation_parity", None) or {}
    if not parity:
        return {
            "passed": False,
            "checks": [_check("evaluation_parity present", False, "train with evaluation_parity bundles")],
        }
    prediction = classifier.predict(candles)
    checks: list[dict[str, Any]] = []
    for scale, bundle in parity.items():
        bars = np.asarray(bundle["bar_index"], dtype=np.int64)
        train_probs = np.asarray(bundle["probabilities"], dtype=np.float64)
        infer = prediction.loc[(prediction["scale"] == scale) & prediction["bar_index"].isin(bars)].copy()
        infer = infer.sort_values("bar_index")
        aligned = infer["bar_index"].to_numpy(dtype=np.int64)
        order = np.argsort(bars)
        bars_sorted = bars[order]
        train_sorted = train_probs[order]
        if not np.array_equal(aligned, bars_sorted):
            checks.append(
                _check(
                    f"{scale} bar alignment",
                    False,
                    f"missing={len(set(bars_sorted) - set(aligned))}",
                )
            )
            continue
        infer_matrix = infer.loc[:, list(PROBABILITY_COLUMNS)].to_numpy(dtype=np.float64)
        max_diff = float(np.max(np.abs(train_sorted - infer_matrix)))
        checks.append(
            _check(
                f"{scale} train/inference probabilities",
                bool(np.allclose(train_sorted, infer_matrix, atol=atol, rtol=0)),
                f"max_abs_diff={max_diff:.2e}",
            )
        )
    passed = all(row["passed"] for row in checks)
    return {"passed": passed, "checks": checks}


def hierarchical_temperature_legal_mask_check(*, temperature: float = 1.35) -> dict[str, Any]:
    """Hierarchical path reapplies the legal mask after non-unit temperature."""

    direction = np.array([-1.0, 1.0], dtype=np.float64)
    flat = np.array(
        [
            [0.0, 0.2, 0.5, 0.1, 0.2],
            [0.4, 0.0, 0.0, 0.35, 0.25],
        ],
        dtype=np.float64,
    )
    hierarchical = np.array(
        [
            [0.55, 0.05, 0.25, 0.05, 0.10],
            [0.05, 0.45, 0.05, 0.35, 0.10],
        ],
        dtype=np.float64,
    )
    heated = legal_mask(apply_temperature(hierarchical, temperature), direction)
    blended = blend_probabilities(legal_mask(flat, direction), heated, 0.75)
    legal = legal_mask(blended, direction)
    ok = bool(np.allclose(blended, legal, equal_nan=True))
    sums = blended.sum(axis=1)
    return {
        "passed": ok and bool(np.allclose(sums, 1.0)),
        "checks": [
            _check("hierarchical temperature then legal mask", ok),
            _check("blended probabilities sum to 1", bool(np.allclose(sums, 1.0))),
        ],
    }


def _scoring_matches_predict(reloaded: SwingClassifier, candles, *, atol: float) -> dict[str, Any]:
    prepared = point_in_time_all(
        candles,
        reloaded.feature_params,
        ("micro",),
        swing_params=reloaded.swing_params,
    )["micro"]
    pred = reloaded.predict(candles)
    sample = pred.loc[(pred["scale"] == "micro") & pred["predict_bar"]].head(25)
    if sample.empty:
        return _check("scoring helper matches predict", True, "no scored rows")
    block = prepared.loc[prepared["bar_index"].isin(sample["bar_index"].to_numpy())].sort_values("bar_index")
    matrix = block.loc[:, list(reloaded.feature_columns)].to_numpy(dtype=np.float64)
    direction = block["last_direction"].to_numpy(dtype=np.float64)
    scored = compute_scale_probabilities(reloaded, "micro", matrix, direction)
    infer = sample.sort_values("bar_index").loc[:, list(PROBABILITY_COLUMNS)].to_numpy(dtype=np.float64)
    max_diff = float(np.max(np.abs(scored - infer)))
    return _check(
        "scoring helper matches predict",
        bool(np.allclose(scored, infer, atol=atol, equal_nan=True)),
        f"max_abs_diff={max_diff:.2e}",
    )


def run_a0(*, atol: float = 1e-5) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    checks.extend(hierarchical_temperature_legal_mask_check()["checks"])

    config = load_comparison_config()
    candles = comparison_candles(config)
    train_spec = config.get("train") or {}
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
        symbol="BTCUSDT",
        timeframe="15m",
    )
    checks.extend(training_inference_parity(classifier, candles, atol=atol)["checks"])

    before_pred = classifier.predict(candles)
    with tempfile.TemporaryDirectory() as tmp:
        path = classifier.save(Path(tmp))
        reloaded = SwingClassifier.load(path)
        after_pred = reloaded.predict(candles)
        prob_cols = list(PROBABILITY_COLUMNS)
        max_diff = float(
            np.nanmax(np.abs(before_pred[prob_cols].to_numpy() - after_pred[prob_cols].to_numpy()))
        )
        checks.append(
            _check(
                "save/load inference stability",
                bool(np.allclose(before_pred[prob_cols], after_pred[prob_cols], atol=atol, equal_nan=True)),
                f"max_abs_diff={max_diff:.2e}",
            )
        )
        checks.append(_scoring_matches_predict(reloaded, candles, atol=atol))

    passed = all(row["passed"] for row in checks)
    return {"experiment_id": "1.3.0-A0", "passed": passed, "checks": checks}