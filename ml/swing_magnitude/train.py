
from __future__ import annotations

import argparse
import json
import time
from datetime import timedelta

from ml.swing_classifier.predict import SwingClassifier

from ml.structure_forecast.dataset import (
    QUANTILES,
)

from ml.swing_magnitude.model import train_magnitude_models


def format_duration(seconds):
    return str(timedelta(seconds=int(max(0, seconds))))


def log(message):
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


class TrainingProgress:

    def __init__(self, total):
        self.total = total
        self.completed = 0
        self.started_at = time.perf_counter()
        self.model_started_at = None

    def start(self, scale, side, target, quantile):
        self.model_started_at = time.perf_counter()

        print("\n" + "-" * 70, flush=True)

        log(
            f"[TRAIN] Model {self.completed + 1}/{self.total}"
        )

        log(f"Scale    : {scale}")
        log(f"Side     : {side}")
        log(f"Target   : {target}")
        log(f"Quantile : Q{int(quantile * 100)}")

    def finish(self, best_iteration=None):
        self.completed += 1

        elapsed = time.perf_counter() - self.started_at

        model_elapsed = (
            time.perf_counter() - self.model_started_at
        )

        average = elapsed / self.completed
        remaining = self.total - self.completed
        eta = average * remaining

        percent = self.completed / self.total * 100

        width = 30
        filled = int(width * self.completed / self.total)

        bar = "#" * filled + "-" * (width - filled)

        if best_iteration is not None:
            log(f"Best iteration: {best_iteration}")

        log(
            f"[DONE] [{bar}] "
            f"{self.completed}/{self.total} "
            f"({percent:.1f}%)"
        )

        log(f"Model time : {model_elapsed:.2f}s")
        log(f"Elapsed    : {format_duration(elapsed)}")
        log(f"ETA        : {format_duration(eta)}")


def print_header(args, scales):
    print("\n" + "=" * 70)
    print(" SMARTBS - WEEK 11: SWING MAGNITUDE PREDICTION")
    print("=" * 70)

    print(f" Exchange     : {args.exchange}")
    print(f" Market       : {args.market}")
    print(f" Symbol       : {args.symbol}")
    print(f" Timeframe    : {args.timeframe}")
    print(f" Scales       : {', '.join(scales)}")
    print(f" Classifier   : {args.classifier}")
    print(f" Output       : {args.output}")
    print(f" Log interval : {args.log_every} iterations")

    print("=" * 70, flush=True)


def print_dataset_summary(datasets):
    print("\n" + "=" * 70)
    print(" DATASET SUMMARY")
    print("=" * 70)

    for scale, frame in datasets.items():
        ready = frame["ready"].to_numpy(dtype=bool)
        usable = frame.loc[ready]

        samples = (
            usable.loc[usable["predict_bar"].astype(bool)]
            if "predict_bar" in usable.columns
            else usable
        )
        events = samples.loc[samples["event"] == 1]

        high_count = (
            events["event_direction"] == 1
        ).sum()

        low_count = (
            events["event_direction"] == -1
        ).sum()

        future_count = (
            events["pivot_bars"] > 0
        ).sum()

        existing_count = (
            events["pivot_bars"] <= 0
        ).sum()

        print(f"\n Scale: {scale.upper()}")
        print(f" Total candles   : {len(frame):,}")
        print(f" Ready rows      : {len(usable):,}")
        print(f" Event rows      : {len(events):,}")
        print(f" High rows       : {high_count:,}")
        print(f" Low rows        : {low_count:,}")
        print(f" Future pivots   : {future_count:,}")
        print(f" Existing pivots : {existing_count:,}")

    print("\n" + "=" * 70, flush=True)


def print_report(report):
    print("\n" + "=" * 100)
    print(" FINAL EVALUATION REPORT")
    print("=" * 100)

    print(
        f"{'Scale':<15}"
        f"{'Side':<8}"
        f"{'Target':<23}"
        f"{'Samples':>9}"
        f"{'MAE':>10}"
        f"{'Skill':>10}"
        f"{'Coverage':>12}"
        f"{'Width':>10}"
    )

    print("-" * 100)

    for scale, sides in report.items():
        for side, targets in sides.items():
            for target, metrics in targets.items():

                print(
                    f"{scale:<15}"
                    f"{side:<8}"
                    f"{target:<23}"
                    f"{metrics['samples']:>9,}"
                    f"{metrics['median_mae']:>10.4f}"
                    f"{metrics['pinball_skill']:>9.2%}"
                    f"{metrics['coverage_80']:>11.2%}"
                    f"{metrics['mean_interval_width']:>10.4f}"
                )

    print("=" * 100, flush=True)


def main():
    started_at = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="Train swing magnitude prediction models"
    )

    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)

    parser.add_argument(
        "--classifier",
        default="models/swing_classifier",
    )

    parser.add_argument(
        "--output",
        default="models/swing_magnitude",
    )

    parser.add_argument(
        "--scale",
        choices=("micro", "intermediate", "major", "all"),
        default="all",
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
        help="Print LightGBM metrics every N iterations",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report after training",
    )

    args = parser.parse_args()

    if args.log_every < 1:
        parser.error("--log-every must be positive")

    classifier = SwingClassifier.load(args.classifier)

    scales = (
        tuple(classifier.horizons)
        if args.scale == "all"
        else (args.scale,)
    )

    print_header(args, scales)

    # --------------------------------------------------
    # Stage 1: Load candles
    # --------------------------------------------------

    log("[1/4] Loading historical candles...")

    stage_start = time.perf_counter()

    from ml.swing_events.dataset_cache import read_store_candles

    candles, series = read_store_candles(
        args.exchange,
        args.market,
        args.symbol,
        args.timeframe,
        root=args.root,
    )

    log(f"Loaded {len(candles):,} candles")

    log(
        f"Loading completed in "
        f"{time.perf_counter() - stage_start:.2f}s"
    )

    # --------------------------------------------------
    # Stage 2: Prepare dataset
    # --------------------------------------------------

    log("[2/4] Preparing point-in-time datasets...")

    stage_start = time.perf_counter()

    from ml.swing_events.dataset_cache import load_or_build_datasets

    datasets = load_or_build_datasets(candles, classifier, series=series)
    datasets = {scale: datasets[scale] for scale in scales}

    log(
        f"Dataset preparation completed in "
        f"{time.perf_counter() - stage_start:.2f}s"
    )

    print_dataset_summary(datasets)

    # --------------------------------------------------
    # Stage 3: Train models
    # --------------------------------------------------

    total_models = (
        len(datasets)
        * 2                 # High / Low
        * 2                 # Price / Magnitude
        * len(QUANTILES)
    )

    progress = TrainingProgress(total_models)

    log(
        f"[3/4] Training {total_models} "
        f"LightGBM quantile models..."
    )

    report = train_magnitude_models(
        datasets,
        args.output,
        progress=progress,
        log_every=args.log_every,
    )

    # --------------------------------------------------
    # Stage 4: Evaluation
    # --------------------------------------------------

    log("[4/4] Displaying evaluation results...")

    print_report(report)

    if args.json:
        print(json.dumps(report, indent=2))

    elapsed = time.perf_counter() - started_at

    print("\n" + "=" * 70)
    print(" TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(f" Models trained : {progress.completed}")
    print(f" Total time     : {format_duration(elapsed)}")
    print(f" Output         : {args.output}")
    print(f" Report         : {args.output}/magnitude_report.json")

    print("=" * 70, flush=True)


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        log("[CANCELLED] Training interrupted by user")
        raise SystemExit(130)

    except Exception as error:
        log(f"[ERROR] {error}")
        raise
