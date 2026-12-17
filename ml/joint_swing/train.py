"""Week 13 CLI — inspect dependencies and run unified inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from feature_store import FeatureStore

from ml.joint_swing.adapters import inspect_dependency_paths
from ml.joint_swing.predictor import JointSwingPredictor
from ml.joint_swing.visualize import print_forecast_summary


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
    store = FeatureStore(args.root)
    candles = store.read(
        args.exchange,
        args.market,
        args.symbol,
        args.timeframe,
    )
    if candles.empty:
        raise ValueError("No historical candles found")

    predictor = JointSwingPredictor.load(
        classifier=args.classifier,
        magnitude=args.magnitude,
        duration=args.duration,
        classifier_fusion_weight=args.fusion_weight,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    scales = (
        ("micro", "intermediate", "major")
        if args.scale == "all"
        else (args.scale,)
    )

    for scale in scales:
        forecast = predictor.predict_scale(
            candles,
            scale,
            symbol=args.symbol,
            timeframe=args.timeframe,
        )
        out_path = args.output / f"{scale}_forecast.json"
        out_path.write_text(
            json.dumps(forecast, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote {out_path}")
        print_forecast_summary(forecast)


def mode_not_implemented(name: str) -> None:
    raise NotImplementedError(
        f"Mode {name!r} requires out-of-fold Week 10–12 predictions "
        "(walk-forward joint training). Use --mode inspect or predict for V1."
    )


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
        mode_not_implemented("prepare")
    elif args.mode == "train":
        mode_not_implemented("train")
    elif args.mode == "calibrate":
        mode_not_implemented("calibrate")
    elif args.mode == "evaluate":
        mode_not_implemented("evaluate")


if __name__ == "__main__":
    main()