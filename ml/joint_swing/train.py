"""Week 13 CLI — inspect dependencies and run unified inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from feature_store import FeatureStore

from ml.joint_swing.adapters import (
    inspect_dependency_paths,
    validate_magnitude_for_scales,
)
from ml.joint_swing.candles import filter_recent_candles
from ml.joint_swing.config import DAY_WINDOW_CHOICES
from ml.joint_swing.predictor import JointSwingPredictor
from ml.joint_swing.progress import log, timed_step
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

    with timed_step("Load Week 10–12 model artifacts"):
        predictor = JointSwingPredictor.load(
            classifier=args.classifier,
            magnitude=args.magnitude,
            duration=args.duration,
            classifier_fusion_weight=args.fusion_weight,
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
        )

    for scale, forecast in forecasts.items():
        if args.days is not None:
            forecast = {**forecast, "inference_days": args.days}
        out_path = args.output / f"{scale}_forecast.json"
        out_path.write_text(
            json.dumps(forecast, indent=2) + "\n",
            encoding="utf-8",
        )
        log(f"Wrote {out_path}")
        print_forecast_summary(forecast)

    elapsed = time.perf_counter() - started
    log(f"Finished in {elapsed:.1f}s")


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