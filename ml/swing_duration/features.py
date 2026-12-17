
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from ml.swing_classifier.predict import (
    FEATURE_COLUMNS as BASE_FEATURE_COLUMNS,
)


DURATION_FEATURE_COLUMNS = (
    "dur_since_confirm",
    "dur_since_high_confirm",
    "dur_since_low_confirm",
    "dur_previous_leg",
    "dur_previous_confirm_gap",
    "dur_previous_confirm_delay",
    "dur_mean_5",
    "dur_median_10",
    "dur_std_10",
    "dur_min_10",
    "dur_max_10",
    "dur_cv_10",
    "dur_age_ratio",
    "dur_confirm_age_ratio",
    "dur_history_count",
)


FEATURE_COLUMNS = (
    tuple(BASE_FEATURE_COLUMNS)
    + DURATION_FEATURE_COLUMNS
)


def build_duration_features(
    n_bars: int,
    swings,
) -> pd.DataFrame:
    """
    Build causal duration features.

    A swing becomes available only when:

        swing.confirm_index <= current_bar

    Assumes predictions are made after
    the decision candle closes.
    """

    if n_bars < 0:
        raise ValueError("n_bars cannot be negative")

    swings = sorted(
        swings,
        key=lambda s: s.confirm_index,
    )

    for swing in swings:
        if not (
            0 <= swing.pivot_index
            <= swing.confirm_index
        ):
            raise ValueError("Invalid swing indices")

        if swing.direction not in ("up", "down"):
            raise ValueError("Invalid swing direction")

    for previous, current in zip(
        swings[:-1], swings[1:]
    ):
        if (
            current.confirm_index
            <= previous.confirm_index
        ):
            raise ValueError(
                "Confirmation indices must increase"
            )

        if (
            current.pivot_index
            < previous.pivot_index
        ):
            raise ValueError(
                "Pivot indices must not decrease: "
                f"previous={previous.pivot_index}, "
                f"current={current.pivot_index}, "
                f"previous_confirm={previous.confirm_index}, "
                f"current_confirm={current.confirm_index}"
            )

    result = np.full(
        (n_bars, len(DURATION_FEATURE_COLUMNS)),
        np.nan,
        dtype=np.float64,
    )

    leg_history = deque(maxlen=10)
    confirm_gap_history = deque(maxlen=10)

    position = 0

    last_pivot = None
    last_confirm = None

    last_high_confirm = None
    last_low_confirm = None

    previous_leg = np.nan
    previous_confirm_gap = np.nan
    previous_confirm_delay = np.nan

    mean_5 = np.nan
    median_10 = np.nan
    std_10 = np.nan
    min_10 = np.nan
    max_10 = np.nan
    cv_10 = np.nan

    median_confirm_gap = np.nan

    for i in range(n_bars):

        # Only consume confirmed swings.
        while (
            position < len(swings)
            and swings[position].confirm_index <= i
        ):

            swing = swings[position]

            pivot = int(swing.pivot_index)
            confirm = int(swing.confirm_index)

            if last_pivot is not None:

                previous_leg = pivot - last_pivot

                leg_history.append(
                    float(previous_leg)
                )

            if last_confirm is not None:

                previous_confirm_gap = (
                    confirm - last_confirm
                )

                confirm_gap_history.append(
                    float(previous_confirm_gap)
                )

            previous_confirm_delay = (
                confirm - pivot
            )

            last_pivot = pivot
            last_confirm = confirm

            if swing.direction == "up":
                last_high_confirm = confirm

            elif swing.direction == "down":
                last_low_confirm = confirm

            # Update historical statistics only
            # when a new swing is confirmed.
            if leg_history:

                history = np.asarray(
                    leg_history,
                    dtype=float,
                )

                mean_5 = float(
                    history[-5:].mean()
                )

                median_10 = float(
                    np.median(history)
                )

                std_10 = float(
                    history.std(ddof=0)
                )

                min_10 = float(history.min())
                max_10 = float(history.max())

                history_mean = float(
                    history.mean()
                )

                cv_10 = (
                    std_10 / history_mean
                    if history_mean > 0
                    else np.nan
                )

            if confirm_gap_history:

                median_confirm_gap = float(
                    np.median(confirm_gap_history)
                )

            position += 1

        # No confirmed swing yet.
        if last_confirm is None:
            result[i, -1] = 0
            continue

        since_confirm = i - last_confirm

        since_high = (
            i - last_high_confirm
            if last_high_confirm is not None
            else np.nan
        )

        since_low = (
            i - last_low_confirm
            if last_low_confirm is not None
            else np.nan
        )

        pivot_age = i - last_pivot

        age_ratio = (
            pivot_age / median_10
            if (
                np.isfinite(median_10)
                and median_10 > 0
            )
            else np.nan
        )

        confirm_age_ratio = (
            since_confirm / median_confirm_gap
            if (
                np.isfinite(median_confirm_gap)
                and median_confirm_gap > 0
            )
            else np.nan
        )

        result[i] = (
            since_confirm,
            since_high,
            since_low,
            previous_leg,
            previous_confirm_gap,
            previous_confirm_delay,
            mean_5,
            median_10,
            std_10,
            min_10,
            max_10,
            cv_10,
            age_ratio,
            confirm_age_ratio,
            len(leg_history),
        )

    return pd.DataFrame(
        result,
        columns=DURATION_FEATURE_COLUMNS,
    )


def attach_duration_features(
    frame: pd.DataFrame,
    swings,
    min_completed_legs: int = 5,
) -> pd.DataFrame:
    """
    Attach duration features to a full,
    chronological, zero-based dataset.
    """

    if not 1 <= min_completed_legs <= 10:
        raise ValueError(
            "min_completed_legs must be 1 to 10"
        )

    expected_bars = np.arange(len(frame))

    if not np.array_equal(
        frame["bar_index"].to_numpy(),
        expected_bars,
    ):
        raise ValueError(
            "Expected chronological zero-based bars"
        )

    frame = frame.copy()

    features = build_duration_features(
        n_bars=len(frame),
        swings=swings,
    )

    for name in DURATION_FEATURE_COLUMNS:

        frame[name] = features[name].to_numpy(
            dtype=float
        )

    matrix = frame[
        list(DURATION_FEATURE_COLUMNS)
    ].to_numpy(dtype=float)

    frame["duration_features_ready"] = (
        frame["ready"].astype(bool)
        & np.isfinite(matrix).all(axis=1)
        & frame["dur_history_count"].ge(
            min_completed_legs
        )
    )

    return frame


def feature_matrix(
    frame: pd.DataFrame,
) -> np.ndarray:
    """
    Explicit feature whitelist.

    Future event labels are never included.
    """

    return frame[
        list(FEATURE_COLUMNS)
    ].to_numpy(dtype=np.float64)
