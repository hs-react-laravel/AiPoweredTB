
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.structure_forecast.dataset import (
    QUANTILES,
    feature_matrix,
)


def pinball_losses(y, predictions):

    y = np.asarray(
        y, dtype=float
    ).reshape(-1, 1)

    predictions = np.asarray(
        predictions, dtype=float
    )

    quantiles = np.asarray(
        QUANTILES, dtype=float
    ).reshape(1, -1)

    errors = y - predictions

    return np.maximum(
        quantiles * errors,
        (quantiles - 1.0) * errors,
    )


def calculate_skill(model_loss, baseline_loss):

    if baseline_loss <= 1e-12:
        return None

    return float(
        1.0 - model_loss / baseline_loss
    )


def event_balanced_mean(values, event_ids):

    table = pd.DataFrame({
        "event_id": event_ids,
        "value": values,
    })

    event_means = (
        table.groupby("event_id")["value"]
        .mean()
    )

    return float(event_means.mean())


def evaluate_group(
    frame,
    target,
    predictions,
    baseline,
):

    if frame.empty:
        return {
            "samples": 0,
            "unique_events": 0,
            "status": "empty",
        }

    y = frame[target].to_numpy(
        dtype=float
    )

    event_ids = frame[
        "event_id"
    ].to_numpy(dtype=np.int64)

    predictions = np.asarray(
        predictions, dtype=float
    )

    baseline = np.asarray(
        baseline, dtype=float
    ).reshape(1, -1)

    if (event_ids < 0).any():
        raise ValueError(
            "Invalid event identity"
        )

    expected_shape = (
        len(frame),
        len(QUANTILES),
    )

    if predictions.shape != expected_shape:
        raise ValueError(
            f"Expected predictions shape "
            f"{expected_shape}, "
            f"got {predictions.shape}"
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Non-finite predictions"
        )

    baseline_predictions = np.broadcast_to(
        baseline,
        predictions.shape,
    )

    q10 = list(QUANTILES).index(0.10)
    q50 = list(QUANTILES).index(0.50)
    q90 = list(QUANTILES).index(0.90)

    lower = predictions[:, q10]
    median = predictions[:, q50]
    upper = predictions[:, q90]

    absolute_errors = np.abs(
        y - median
    )

    baseline_errors = np.abs(
        y - baseline_predictions[:, q50]
    )

    model_losses = pinball_losses(
        y,
        predictions,
    ).mean(axis=1)

    baseline_losses = pinball_losses(
        y,
        baseline_predictions,
    ).mean(axis=1)

    coverage = (
        (y >= lower)
        & (y <= upper)
    ).astype(float)

    widths = upper - lower

    model_loss = float(
        model_losses.mean()
    )

    baseline_loss = float(
        baseline_losses.mean()
    )

    balanced_model_loss = (
        event_balanced_mean(
            model_losses,
            event_ids,
        )
    )

    balanced_baseline_loss = (
        event_balanced_mean(
            baseline_losses,
            event_ids,
        )
    )

    return {
        "samples": int(len(frame)),

        "unique_events": int(
            frame["event_id"].nunique()
        ),

        "median_mae": float(
            absolute_errors.mean()
        ),

        "baseline_mae": float(
            baseline_errors.mean()
        ),

        "pinball_loss": model_loss,

        "baseline_pinball_loss":
            baseline_loss,

        "pinball_skill": calculate_skill(
            model_loss,
            baseline_loss,
        ),

        "coverage_80": float(
            coverage.mean()
        ),

        "mean_interval_width": float(
            widths.mean()
        ),

        "event_balanced_mae":
            event_balanced_mean(
                absolute_errors,
                event_ids,
            ),

        "event_balanced_baseline_mae":
            event_balanced_mean(
                baseline_errors,
                event_ids,
            ),

        "event_balanced_pinball_loss":
            balanced_model_loss,

        "event_balanced_pinball_skill":
            calculate_skill(
                balanced_model_loss,
                balanced_baseline_loss,
            ),

        "event_balanced_coverage_80":
            event_balanced_mean(
                coverage,
                event_ids,
            ),

        "event_balanced_interval_width":
            event_balanced_mean(
                widths,
                event_ids,
            ),
    }


def evaluate_pivot_groups(
    model,
    frame,
    target,
    baseline,
):

    frame = frame.reset_index(
        drop=True
    )

    required = [
        "event_id",
        "pivot_bars",
        target,
    ]

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    x = feature_matrix(frame)

    # Use the same prediction method as
    # the existing QuantileModel evaluation.
    predictions = np.asarray(
        model.predict(x),
        dtype=float,
    )

    masks = {
        "all": np.ones(
            len(frame), dtype=bool
        ),

        "future": frame[
            "pivot_bars"
        ].gt(0).to_numpy(),

        "existing": frame[
            "pivot_bars"
        ].le(0).to_numpy(),
    }

    report = {}

    for name, mask in masks.items():

        report[name] = evaluate_group(
            frame=frame.loc[mask],
            target=target,
            predictions=predictions[mask],
            baseline=baseline,
        )

    return report


def print_pivot_group_report(report):

    print("\n" + "=" * 85)
    print("PIVOT GROUP EVALUATION")
    print("=" * 85)

    def fmt(value):
        if value is None:
            return "N/A"
        return f"{value:.4f}"

    for name, metrics in report.items():

        print(f"\nGROUP: {name.upper()}")

        if metrics["samples"] == 0:
            print("No eligible observations")
            continue

        print(
            f"Samples                 : "
            f"{metrics['samples']:,}"
        )

        print(
            f"Unique events           : "
            f"{metrics['unique_events']:,}"
        )

        print(
            f"Median MAE              : "
            f"{fmt(metrics['median_mae'])}"
        )

        print(
            f"Baseline MAE            : "
            f"{fmt(metrics['baseline_mae'])}"
        )

        print(
            f"Pinball skill           : "
            f"{fmt(metrics['pinball_skill'])}"
        )

        print(
            f"80% interval coverage   : "
            f"{metrics['coverage_80']:.2%}"
        )

        print(
            f"Mean interval width     : "
            f"{fmt(metrics['mean_interval_width'])}"
        )

        print(
            f"Event-balanced MAE      : "
            f"{fmt(metrics['event_balanced_mae'])}"
        )

        print(
            f"Event-balanced skill    : "
            f"{fmt(metrics['event_balanced_pinball_skill'])}"
        )

        print(
            f"Event-balanced coverage : "
            f"{metrics['event_balanced_coverage_80']:.2%}"
        )
