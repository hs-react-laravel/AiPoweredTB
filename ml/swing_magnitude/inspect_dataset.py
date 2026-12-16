
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from feature_store import FeatureStore

from ml.swing_classifier.predict import (
    SwingClassifier,
    FEATURE_COLUMNS,
)

from ml.structure_forecast.dataset import (
    prepare_dataset,
    chronological_masks,
)


def print_section(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80, flush=True)


def inspect_scale(scale, frame):

    print_section(f"SCALE: {scale.upper()}")

    ready = frame["ready"].astype(bool)

    usable = frame.loc[ready].copy()

    events = usable.loc[
        usable["event"] == 1
    ].copy()

    no_events = usable.loc[
        usable["event"] == 0
    ]

    highs = events.loc[
        events["event_direction"] == 1
    ]

    lows = events.loc[
        events["event_direction"] == -1
    ]

    future = events.loc[
        events["pivot_bars"] > 0
    ]

    existing = events.loc[
        events["pivot_bars"] <= 0
    ]

    print(f"Total candles       : {len(frame):,}")
    print(f"Ready rows          : {len(usable):,}")
    print(f"Event rows          : {len(events):,}")
    print(f"No-event rows       : {len(no_events):,}")
    print(f"High rows           : {len(highs):,}")
    print(f"Low rows            : {len(lows):,}")
    print(f"Future pivot rows   : {len(future):,}")
    print(f"Existing pivot rows : {len(existing):,}")

    if len(events):

        print(
            f"Future pivot ratio  : "
            f"{len(future) / len(events):.2%}"
        )

        print(
            f"Existing pivot ratio: "
            f"{len(existing) / len(events):.2%}"
        )

    print_section("TARGET STATISTICS")

    targets = [
        "price_delta_atr",
        "leg_magnitude_atr",
        "pivot_bars",
        "confirm_bars",
    ]

    for side, subset in (
        ("HIGH", highs),
        ("LOW", lows),
    ):

        print(f"\n{side} TARGETS")

        if subset.empty:
            print("No samples")
            continue

        print(
            subset[targets]
            .describe(
                percentiles=[
                    0.10,
                    0.25,
                    0.50,
                    0.75,
                    0.90,
                ]
            )
            .round(4)
            .to_string()
        )

    print_section("CHRONOLOGICAL SPLITS")

    masks = chronological_masks(frame)

    for name, mask in masks.items():

        block = frame.loc[mask]

        event_block = block.loc[
            block["event"] == 1
        ]

        print(
            f"{name:<15}"
            f" rows={len(block):>10,}"
            f" events={len(event_block):>10,}"
        )

    print_section("FEATURE VALIDATION")

    missing_features = [
        column
        for column in FEATURE_COLUMNS
        if column not in frame.columns
    ]

    print(
        f"Expected features : "
        f"{len(FEATURE_COLUMNS)}"
    )

    print(
        f"Missing features  : "
        f"{len(missing_features)}"
    )

    if missing_features:
        print(missing_features)
    else:

        x = usable[
            list(FEATURE_COLUMNS)
        ].to_numpy(dtype=float)

        invalid = ~np.isfinite(x)

        print(
            f"Non-finite feature values: "
            f"{invalid.sum():,}"
        )

    print_section("TARGET VALIDATION")

    invalid_magnitude = (
        events["leg_magnitude_atr"] < 0
    ).sum()

    invalid_confirmation = (
        events["confirm_bars"] <= 0
    ).sum()

    invalid_order = (
        events["pivot_bars"]
        > events["confirm_bars"]
    ).sum()

    invalid_direction = (
        ~events["event_direction"].isin(
            [1, -1]
        )
    ).sum()

    invalid_targets = (
        ~np.isfinite(
            events[targets].to_numpy(dtype=float)
        )
    ).sum()

    checks = {
        "Negative leg magnitude":
            invalid_magnitude,

        "Non-positive confirmation duration":
            invalid_confirmation,

        "Pivot after confirmation":
            invalid_order,

        "Invalid event direction":
            invalid_direction,

        "Non-finite event targets":
            invalid_targets,
    }

    for name, count in checks.items():

        status = "PASS" if count == 0 else "FAIL"

        print(
            f"{name:<40}"
            f"{int(count):>8,}  "
            f"[{status}]"
        )

    print_section("EXAMPLE EVENT ROWS")

    columns = [
        "bar_index",
        "last_relation",
        "event_direction",
        "price_delta_atr",
        "leg_magnitude_atr",
        "pivot_bars",
        "confirm_bars",
        "label_end",
    ]

    available_columns = [
        column
        for column in columns
        if column in events.columns
    ]

    print(
        events[available_columns]
        .tail(10)
        .round(4)
        .to_string(index=False)
    )

    return {
        "scale": scale,
        "rows": int(len(frame)),
        "ready": int(len(usable)),
        "events": int(len(events)),
        "future_pivots": int(len(future)),
        "existing_pivots": int(len(existing)),
        "target_checks_passed": all(
            count == 0
            for count in checks.values()
        ),
    }


def main():

    parser = argparse.ArgumentParser(
        description="Inspect swing magnitude datasets"
    )

    parser.add_argument(
        "--exchange",
        default="binance",
    )

    parser.add_argument(
        "--market",
        default="usdm",
    )

    parser.add_argument(
        "--symbol",
        default="BTCUSDT",
    )

    parser.add_argument(
        "--timeframe",
        default="15m",
    )

    parser.add_argument(
        "--root",
        default=None,
    )

    parser.add_argument(
        "--classifier",
        default="models/swing_classifier",
    )

    parser.add_argument(
        "--scale",
        choices=[
            "micro",
            "intermediate",
            "major",
            "all",
        ],
        default="intermediate",
    )

    args = parser.parse_args()

    print_section("WEEK 11 DATASET INSPECTION")

    print("[1/3] Loading historical candles...")

    store = FeatureStore(args.root)

    candles = store.read(
        args.exchange,
        args.market,
        args.symbol,
        args.timeframe,
    )

    if candles.empty:
        raise ValueError(
            "No historical candles found"
        )

    print(f"Loaded {len(candles):,} candles")

    print("[2/3] Loading swing classifier...")

    classifier = SwingClassifier.load(
        args.classifier
    )

    print(
        f"Available horizons: "
        f"{classifier.horizons}"
    )

    print(
        "[3/3] Preparing point-in-time datasets...",
        flush=True,
    )

    datasets = prepare_dataset(
        candles,
        classifier,
    )

    if args.scale != "all":

        datasets = {
            args.scale: datasets[args.scale]
        }

    results = []

    for scale, frame in datasets.items():

        result = inspect_scale(
            scale,
            frame,
        )

        results.append(result)

    print_section("FINAL INSPECTION SUMMARY")

    print(
        pd.DataFrame(results)
        .to_string(index=False)
    )

    print("\nInspection completed.", flush=True)


if __name__ == "__main__":
    main()
