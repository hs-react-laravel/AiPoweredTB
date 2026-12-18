
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from feature_store import FeatureStore

from ml.swing_classifier.predict import (
    SwingClassifier,
    FEATURE_COLUMNS,
)

from ml.swing_events.dataset_cache import load_or_build_datasets
from ml.structure_forecast.dataset import (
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
    samples = (
        usable.loc[usable["predict_bar"].astype(bool)].copy()
        if "predict_bar" in usable.columns
        else usable.copy()
    )

    events = samples.loc[
        samples["event"] == 1
    ].copy()

    no_events = samples.loc[
        samples["event"] == 0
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

    identity_report = inspect_event_identity(frame)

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
        **identity_report,
    }

def filter_candles(
    candles,
    days=None,
    start=None,
    end=None,
):
    candles = candles.sort_values(
        "open_time_ms"
    ).reset_index(drop=True)

    original_count = len(candles)

    if candles.empty:
        raise ValueError("No historical candles")

    if days is not None and days <= 0:
        raise ValueError("--days must be positive")

    if days is not None and start is not None:
        raise ValueError(
            "Use either --days or --start"
        )

    if end is not None:
        end_ms = int(
            pd.Timestamp(end, tz="UTC").timestamp()
            * 1000
        )

        candles = candles.loc[
            candles["open_time_ms"] < end_ms
        ]

    if candles.empty:
        raise ValueError("No candles before end date")

    if days is not None:

        latest_ms = int(
            candles["open_time_ms"].max()
        )

        start_ms = (
            latest_ms
            - days * 24 * 60 * 60 * 1000
        )

        candles = candles.loc[
            candles["open_time_ms"] > start_ms
        ]

    elif start is not None:

        start_ms = int(
            pd.Timestamp(start, tz="UTC").timestamp()
            * 1000
        )

        candles = candles.loc[
            candles["open_time_ms"] >= start_ms
        ]

    candles = candles.reset_index(drop=True)

    if candles.empty:
        raise ValueError(
            "No candles in selected time range"
        )

    start_date = pd.to_datetime(
        candles["open_time_ms"].min(),
        unit="ms",
        utc=True,
    )

    end_date = pd.to_datetime(
        candles["open_time_ms"].max(),
        unit="ms",
        utc=True,
    )

    print("\n" + "=" * 70)
    print("SELECTED DATA RANGE")
    print("=" * 70)

    print(f"Original candles : {original_count:,}")
    print(f"Selected candles : {len(candles):,}")
    print(f"Start date       : {start_date}")
    print(f"End date         : {end_date}")

    print(
        f"Data reduction   : "
        f"{1 - len(candles) / original_count:.2%}"
    )

    print("=" * 70, flush=True)

    return candles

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

    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Use only the most recent N days",
    )

    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Start date, YYYY-MM-DD (UTC)",
    )

    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Exclusive end date, YYYY-MM-DD (UTC)",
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

    # NEW: Reduce dataset before feature preparation
    candles = filter_candles(
        candles,
        days=args.days,
        start=args.start,
        end=args.end,
    )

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

    datasets = load_or_build_datasets(candles, classifier)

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


def inspect_event_identity(frame):

    print_section("EVENT IDENTITY ANALYSIS")

    events = frame.loc[
        frame["ready"].astype(bool)
        & frame["event"].eq(1)
    ].copy()

    if events.empty:
        raise ValueError("No ready event rows")

    if (events["event_id"] < 0).any():
        raise ValueError("Invalid event IDs")

    groups = events.groupby("event_id")

    counts = groups.size()

    unique_events = len(counts)

    print(
        f"Event observations       : "
        f"{len(events):,}"
    )

    print(
        f"Unique swing events      : "
        f"{unique_events:,}"
    )

    print(
        f"Mean rows per event      : "
        f"{counts.mean():.2f}"
    )

    print(
        f"Median rows per event    : "
        f"{counts.median():.2f}"
    )

    print(
        f"Maximum rows per event   : "
        f"{counts.max():,}"
    )

    print_section("EVENT ROW DISTRIBUTION")

    print(
        counts.describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
                0.99,
            ]
        ).round(2).to_string()
    )

    print_section("EVENT IDENTITY VALIDATION")

    inconsistent_pivots = (
        groups["pivot_index"].nunique() > 1
    ).sum()

    inconsistent_confirmations = (
        groups["confirm_index"].nunique() > 1
    ).sum()

    inconsistent_directions = (
        groups["event_direction"].nunique() > 1
    ).sum()

    incorrect_label_end = (
        events["confirm_index"]
        != events["label_end"]
    ).sum()

    invalid_pivot_order = (
        events["pivot_index"]
        > events["confirm_index"]
    ).sum()

    invalid_confirmation_order = (
        events["confirm_index"]
        <= events["bar_index"]
    ).sum()

    checks = {
        "Inconsistent pivot indices":
            inconsistent_pivots,

        "Inconsistent confirmations":
            inconsistent_confirmations,

        "Inconsistent directions":
            inconsistent_directions,

        "Incorrect label end":
            incorrect_label_end,

        "Invalid pivot order":
            invalid_pivot_order,

        "Invalid confirmation order":
            invalid_confirmation_order,
    }

    for name, count in checks.items():

        status = "PASS" if count == 0 else "FAIL"

        print(
            f"{name:<35}"
            f"{int(count):>8,} "
            f"[{status}]"
        )

    print_section("EVENT SPLIT VALIDATION")

    masks = chronological_masks(frame)

    split_events = {}

    for name, mask in masks.items():

        block = frame.loc[
            mask & frame["event"].eq(1)
        ]

        split_events[name] = set(
            block["event_id"].astype(int)
        )

        print(
            f"{name:<15}"
            f" rows={len(block):>9,}"
            f" unique_events="
            f"{len(split_events[name]):>7,}"
        )

    print("\nChecking shared events:")

    names = list(split_events)

    overlap_total = 0

    for i, left in enumerate(names):

        for right in names[i + 1:]:

            shared = (
                split_events[left]
                & split_events[right]
            )

            overlap_total += len(shared)

            status = (
                "PASS" if not shared else "FAIL"
            )

            print(
                f"{left:<12} vs "
                f"{right:<12}: "
                f"{len(shared):>6,} "
                f"[{status}]"
            )

    passed = (
        all(count == 0 for count in checks.values())
        and overlap_total == 0
    )

    print(
        f"\nEvent identity validation: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    return {
        "unique_events": int(unique_events),
        "mean_rows_per_event": float(counts.mean()),
        "max_rows_per_event": int(counts.max()),
        "event_identity_passed": bool(passed),
    }

if __name__ == "__main__":
    main()
