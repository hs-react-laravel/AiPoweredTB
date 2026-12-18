"""Release acceptance checks for swing classifier 1.2.0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml.swing_classifier.calibrate import CLASS_INDEX, CLASSES, legal_mask
from ml.swing_classifier.predict import SwingClassifier
from ml.swing_classifier.production.config import RELEASE_VERSION


def _check(name: str, ok: bool, detail: str = "") -> dict[str, Any]:
    return {"name": name, "passed": bool(ok), "detail": detail}


def validate_release(directory: Path, *, candles: Any | None = None) -> dict[str, Any]:
    path = Path(directory)
    results: list[dict[str, Any]] = []
    manifest_path = path / "manifest.json"
    swing_path = path / "swing.json"
    results.append(_check("manifest.json present", manifest_path.is_file()))
    results.append(_check("swing.json present", swing_path.is_file()))
    if not swing_path.is_file():
        return _summarize(results)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    for scale, spec in (manifest.get("scales") or {}).items():
        model_file = path / f"{scale}.txt"
        results.append(_check(f"{scale} booster present", model_file.is_file(), str(model_file)))
        if spec.get("architecture") in ("hierarchical", "staged"):
            results.append(_check(f"{scale} event head present", (path / f"{scale}_event.txt").is_file()))
            if spec.get("architecture") == "staged":
                has_direction = (path / f"{scale}_direction.txt").is_file()
                results.append(_check(f"{scale} direction head present", has_direction))

    try:
        classifier = SwingClassifier.load(path)
        results.append(_check("classifier loads", True))
    except Exception as exc:
        results.append(_check("classifier loads", False, str(exc)))
        return _summarize(results)

    # Probability contract on manifest reference metrics when available.
    for scale, spec in (manifest.get("scales") or {}).items():
        metrics = spec.get("reference_metrics") or {}
        skill = metrics.get("skill")
        if skill is not None:
            results.append(_check(f"{scale} probability skill positive", float(skill) > 0, f"skill={skill}"))

    if candles is not None and not getattr(candles, "empty", True):
        frame = classifier.predict(candles)
        scored = frame.loc[frame["predict_bar"].astype(bool)] if "predict_bar" in frame.columns else frame
        if not scored.empty:
            prob_cols = [f"p_{name}" for name in CLASSES]
            matrix = scored.loc[:, prob_cols].to_numpy(dtype=np.float64)
            sums = matrix.sum(axis=1)
            results.append(
                _check(
                    "probabilities sum to 1",
                    bool(np.allclose(sums, 1.0, atol=1e-5)),
                    f"min_sum={float(np.min(sums)):.6f} max_sum={float(np.max(sums)):.6f}",
                )
            )
            results.append(
                _check(
                    "probabilities finite nonnegative",
                    bool(np.isfinite(matrix).all() and (matrix >= -1e-12).all()),
                )
            )
            if "last_direction" in scored.columns:
                direction = scored["last_direction"].to_numpy(dtype=np.float64)
                legal = legal_mask(matrix, direction)
                results.append(
                    _check(
                        "illegal transitions masked to zero",
                        bool(np.allclose(matrix, legal, equal_nan=True)),
                    )
                )
            event_cols = [CLASS_INDEX[name] for name in CLASSES if name != "no_swing"]
            named_sum = matrix[:, event_cols].sum(axis=1)
            no_swing = matrix[:, CLASS_INDEX["no_swing"]]
            results.append(
                _check(
                    "event mass complements no_swing",
                    bool(np.allclose(named_sum + no_swing, 1.0, atol=1e-5)),
                )
            )

    mh = path / "multi_horizon.json"
    if mh.is_file():
        mh_payload = json.loads(mh.read_text(encoding="utf-8"))
        for scale, spec in mh_payload.items():
            for row in spec.get("horizon_metrics_calibrated") or spec.get("horizon_metrics") or []:
                rate = row.get("monotonic_violation_rate_corrected")
                if rate is not None:
                    results.append(
                        _check(
                            f"{scale} multi-horizon monotonic",
                            float(rate) == 0.0,
                            f"rate={rate}",
                        )
                    )
                    break

    return _summarize(results)


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    passed = all(row["passed"] for row in results)
    return {
        "model_version": RELEASE_VERSION,
        "passed": passed,
        "checks": results,
        "passed_count": sum(1 for row in results if row["passed"]),
        "total_count": len(results),
    }


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Validate a swing classifier release")
    parser.add_argument("--model", default="models/swing_classifier/releases/1.2.0")
    args = parser.parse_args(argv)
    report = validate_release(Path(args.model))
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()