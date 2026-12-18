"""Week 13 CLI — inspect dependencies and run unified inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from feature_store import FeatureStore

from ml.joint_swing.adapters import (
    inspect_dependency_paths,
    validate_duration_deployment,
    validate_magnitude_for_scales,
)
from ml.joint_swing.candles import filter_recent_candles
from ml.joint_swing.config import DAY_WINDOW_CHOICES
from ml.joint_swing.artifacts import default_fusion_weight
from ml.joint_swing.calibration import JointConfidenceModel
from ml.joint_swing.dataset import (
    build_joint_dataset,
    dataset_report,
    load_joint_dataset,
    save_joint_dataset,
)
from ml.joint_swing.dependency import fit_magnitude_duration_dependency, save_dependency
from ml.joint_swing.evaluate import (
    prefix_invariance_report,
    run_full_evaluation,
    save_evaluation,
)
from ml.joint_swing.fusion_train import optimize_fusion_weight, save_fusion_model
from ml.joint_swing.pivot_classifier import PivotTimingClassifier
from ml.joint_swing.production_eval import evaluate_production_on_partition
from ml.joint_swing.predictor import JointSwingPredictor
from ml.joint_swing.progress import log, timed_step
from ml.joint_swing.visualize import print_forecast_summary
from ml.swing_classifier.predict import SwingClassifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Week 13 joint next-swing intelligence",
    )
    parser.add_argument(
        "--mode",
        choices=(
            "inspect",
            "predict",
            "prepare",
            "train",
            "calibrate",
            "evaluate",
        ),
        default="inspect",
    )
    parser.add_argument(
        "--classifier",
        type=Path,
        default=Path("models/swing_classifier"),
    )
    parser.add_argument(
        "--magnitude",
        type=Path,
        default=Path("models/swing_magnitude"),
    )
    parser.add_argument(
        "--duration",
        type=Path,
        default=Path("models/duration_360d"),
    )
    parser.add_argument(
        "--scale",
        choices=("micro", "intermediate", "major", "all"),
        default="intermediate",
    )
    parser.add_argument(
        "--fusion-weight",
        type=float,
        default=0.5,
        help="Weight on classifier event probability vs survival",
    )
    parser.add_argument(
        "--days",
        type=int,
        choices=DAY_WINDOW_CHOICES,
        default=None,
        help="Use only the most recent N days of candles for inference",
    )
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/joint_swing"),
        help="Directory for JSON reports",
    )
    parser.add_argument(
        "--joint-model",
        type=Path,
        default=Path("models/joint_swing"),
        help="Directory for joint training artifacts (fusion, confidence, dataset)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing joint artifact files",
    )
    parser.add_argument(
        "--research",
        action="store_true",
        help=(
            "Allow inference when Week 12 duration targets are not "
            "deployment-approved (baselines / abstain)"
        ),
    )
    parser.add_argument(
        "--full-history",
        action="store_true",
        help="Prepare/evaluate on all candles in the feature store (omit --days window)",
    )
    parser.add_argument(
        "--frozen-week11-12",
        action="store_true",
        help="Prepare using deployed magnitude/duration models (no Week 11/12 OOF)",
    )
    parser.add_argument(
        "--production-eval",
        action="store_true",
        help="Evaluate mode also replays JointSwingPredictor on the untouched test partition",
    )
    parser.add_argument(
        "--production-eval-max-rows",
        type=int,
        default=250,
        help="Cap production replay rows (strided sample when test partition is larger)",
    )
    return parser


def mode_inspect(args: argparse.Namespace) -> None:
    report = inspect_dependency_paths(
        classifier=args.classifier,
        magnitude=args.magnitude,
        duration=args.duration,
    )
    print(json.dumps(report, indent=2))

    if not report["horizon_alignment"]:
        print(
            "\nWARNING: classifier horizons do not match joint_swing SCALES",
            flush=True,
        )

    duration = report["duration"]
    if duration.get("status") != "complete":
        print(
            "\nWARNING: duration manifest is not complete; "
            "joint forecasts will fall back to baselines where needed",
            flush=True,
        )


def mode_predict(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    log("Week 13 joint predict started")

    with timed_step(
        f"Load candles ({args.exchange}/{args.market}/{args.symbol} "
        f"{args.timeframe})"
    ):
        store = FeatureStore(args.root)
        candles = store.read(
            args.exchange,
            args.market,
            args.symbol,
            args.timeframe,
        )
        if candles.empty:
            raise ValueError("No historical candles found")
        original_count = len(candles)
        log(f"  {original_count:,} candles in memory")
        if args.days is not None:
            candles = filter_recent_candles(candles, args.days)
            log(
                f"  Using last {args.days} days: "
                f"{len(candles):,} of {original_count:,} candles"
            )

    scales = (
        ("micro", "intermediate", "major")
        if args.scale == "all"
        else (args.scale,)
    )
    validate_magnitude_for_scales(args.magnitude, scales)
    deployment = validate_duration_deployment(
        args.duration,
        scales,
        research=args.research,
    )
    if args.research:
        log(deployment.get("note", "Research mode enabled"))

    fusion_weight = args.fusion_weight
    if fusion_weight == 0.5 and args.joint_model.is_dir():
        if len(scales) == 1:
            loaded = default_fusion_weight(args.joint_model, scales[0])
            if loaded != 0.5:
                fusion_weight = loaded
                log(f"Using trained fusion weight {fusion_weight:.2f} from {args.joint_model}")

    with timed_step("Load Week 10–12 model artifacts"):
        predictor = JointSwingPredictor.load(
            classifier=args.classifier,
            magnitude=args.magnitude,
            duration=args.duration,
            classifier_fusion_weight=fusion_weight,
            joint_model=args.joint_model,
            on_progress=log,
        )

    args.output.mkdir(parents=True, exist_ok=True)

    with timed_step(
        f"Run inference for scale(s): {', '.join(scales)}"
    ):
        forecasts = predictor.predict_scales(
            candles,
            scales,
            symbol=args.symbol,
            timeframe=args.timeframe,
            research_mode=args.research,
        )

    for scale, forecast in forecasts.items():
        extras = {"research_mode": args.research}
        if args.days is not None:
            extras["inference_days"] = args.days
        forecast = {**forecast, **extras}
        out_path = args.output / f"{scale}_forecast.json"
        out_path.write_text(
            json.dumps(forecast, indent=2) + "\n",
            encoding="utf-8",
        )
        log(f"Wrote {out_path}")
        print_forecast_summary(forecast)

    elapsed = time.perf_counter() - started
    log(f"Finished in {elapsed:.1f}s")


def _load_candles(args: argparse.Namespace) -> pd.DataFrame:
    store = FeatureStore(args.root)
    candles = store.read(
        args.exchange,
        args.market,
        args.symbol,
        args.timeframe,
    )
    if candles.empty:
        raise ValueError("No historical candles found")
    if args.full_history:
        return candles
    if args.days is not None:
        candles = filter_recent_candles(candles, args.days)
    return candles


def _resolve_scales(args: argparse.Namespace) -> tuple[str, ...]:
    return (
        ("micro", "intermediate", "major")
        if args.scale == "all"
        else (args.scale,)
    )


def _artifact_path(args: argparse.Namespace, scale: str, name: str) -> Path:
    return args.joint_model / scale / name


def _ensure_artifact(path: Path, *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(
            f"{path} already exists (pass --force to overwrite)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)


def mode_prepare(args: argparse.Namespace) -> None:
    scales = _resolve_scales(args)
    validate_magnitude_for_scales(args.magnitude, scales)

    with timed_step("Load candles"):
        candles = _load_candles(args)
        log(f"  {len(candles):,} candles")

    classifier = SwingClassifier.load(args.classifier)
    frames = []
    for scale in scales:
        with timed_step(f"Build OOF joint dataset ({scale})"):
            log(
                "  Retraining classifier folds for OOF probabilities "
                "(this can take several minutes) ..."
            )
            from ml.swing_events.dataset_cache import series_from_store

            series = series_from_store(
                args.exchange,
                args.market,
                args.symbol,
                args.timeframe,
                root=args.root,
            )
            frame = build_joint_dataset(
                candles,
                classifier,
                args.magnitude,
                args.duration,
                scale,
                use_oof_week11_12=not args.frozen_week11_12,
                on_progress=log,
                series=series,
            )
            path = _artifact_path(args, scale, "joint_dataset.parquet")
            _ensure_artifact(path, force=args.force)
            save_joint_dataset(frame, path)
            log(f"  {dataset_report(frame)}")
            log(f"  Wrote {path}")
            frames.append(frame)

    manifest = {
        "mode": "prepare",
        "scales": list(scales),
        "days": args.days,
        "rows": int(sum(len(frame) for frame in frames)),
        "datasets": {
            scale: str(_artifact_path(args, scale, "joint_dataset.parquet"))
            for scale in scales
        },
    }
    manifest_path = args.joint_model / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    log(f"Wrote {manifest_path}")


def _load_prepared_frames(args: argparse.Namespace, scales: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    frames = {}
    for scale in scales:
        path = _artifact_path(args, scale, "joint_dataset.parquet")
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing prepared dataset {path}. "
                "Run --mode prepare first."
            )
        frames[scale] = load_joint_dataset(path)
    return frames


def mode_train(args: argparse.Namespace) -> None:
    scales = _resolve_scales(args)
    frames = _load_prepared_frames(args, scales)

    for scale, frame in frames.items():
        with timed_step(f"Optimize fusion weight ({scale})"):
            report = optimize_fusion_weight(frame)
            path = _artifact_path(args, scale, "fusion.json")
            _ensure_artifact(path, force=args.force)
            save_fusion_model(report, path)
            log(f"  classifier_weight={report['classifier_weight']:.2f}")
            log(f"  Wrote {path}")

        with timed_step(f"Fit magnitude-duration dependency ({scale})"):
            dependency = fit_magnitude_duration_dependency(
                frame,
                exclude_partitions=("test",),
            )
            path = _artifact_path(args, scale, "dependency.json")
            _ensure_artifact(path, force=args.force)
            save_dependency(dependency, path)
            log(f"  {dependency}")
            log(f"  Wrote {path}")

        with timed_step(f"Train pivot timing classifier ({scale})"):
            pivot_model = PivotTimingClassifier().fit(frame)
            path = _artifact_path(args, scale, "pivot_classifier.json")
            _ensure_artifact(path, force=args.force)
            pivot_model.save(path)
            log(f"  {pivot_model.training_info}")
            log(f"  Wrote {path}")


def mode_calibrate(args: argparse.Namespace) -> None:
    scales = _resolve_scales(args)
    frames = _load_prepared_frames(args, scales)

    for scale, frame in frames.items():
        fusion_path = _artifact_path(args, scale, "fusion.json")
        if not fusion_path.is_file():
            raise FileNotFoundError(
                f"Missing {fusion_path}. Run --mode train first."
            )
        fusion = json.loads(fusion_path.read_text(encoding="utf-8"))
        weight = float(fusion["classifier_weight"])

        with timed_step(f"Calibrate joint confidence ({scale})"):
            model = JointConfidenceModel().fit(
                frame,
                classifier_weight=weight,
            )
            path = _artifact_path(args, scale, "confidence.json")
            _ensure_artifact(path, force=args.force)
            model.save(path)
            log(f"  {model.training_info}")
            log(f"  Wrote {path}")


def mode_evaluate(args: argparse.Namespace) -> None:
    scales = _resolve_scales(args)
    frames = _load_prepared_frames(args, scales)

    for scale, frame in frames.items():
        fusion_path = _artifact_path(args, scale, "fusion.json")
        fusion = (
            json.loads(fusion_path.read_text(encoding="utf-8"))
            if fusion_path.is_file()
            else {"classifier_weight": args.fusion_weight}
        )
        weight = float(fusion.get("classifier_weight", args.fusion_weight))
        confidence_path = _artifact_path(args, scale, "confidence.json")
        confidence = (
            JointConfidenceModel.load(confidence_path)
            if confidence_path.is_file()
            else None
        )

        with timed_step(f"Evaluate joint stack ({scale})"):
            report = run_full_evaluation(
                frame,
                classifier_weight=weight,
                confidence=confidence,
            )
            report["leakage_checks"] = prefix_invariance_report(frame)
            report["final_validation_partition"] = "test"
            report["dataset_oof_week11_12"] = bool(
                frame["oof_week11_12"].iloc[0]
            ) if "oof_week11_12" in frame.columns and len(frame) else None

            if args.production_eval:
                with timed_step(f"Production pipeline replay ({scale})"):
                    candles = _load_candles(args)
                    predictor = JointSwingPredictor.load(
                        classifier=args.classifier,
                        magnitude=args.magnitude,
                        duration=args.duration,
                        joint_model=args.joint_model,
                        on_progress=log,
                    )
                    report["production_test"] = evaluate_production_on_partition(
                        predictor,
                        candles,
                        frame,
                        scale,
                        partition="test",
                        research_mode=args.research,
                        max_rows=args.production_eval_max_rows,
                    )

            eval_path = args.output / f"{scale}_evaluation.json"
            eval_path.parent.mkdir(parents=True, exist_ok=True)
            save_evaluation(report, eval_path)
            log(f"Wrote {eval_path}")
            print(json.dumps(report, indent=2))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not 0.0 <= args.fusion_weight <= 1.0:
        parser.error("--fusion-weight must be between 0 and 1")

    if args.mode == "inspect":
        mode_inspect(args)
    elif args.mode == "predict":
        mode_predict(args)
    elif args.mode == "prepare":
        mode_prepare(args)
    elif args.mode == "train":
        mode_train(args)
    elif args.mode == "calibrate":
        mode_calibrate(args)
    elif args.mode == "evaluate":
        mode_evaluate(args)


if __name__ == "__main__":
    main()