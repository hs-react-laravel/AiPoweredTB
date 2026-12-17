
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.structure_forecast.dataset import (
    prepare_dataset,
    chronological_masks,
    feature_matrix,
)

from features.indicators import atr
from structure.multi_scale import detect_scales

from ml.swing_duration.features import (
    attach_duration_features,
    feature_matrix as duration_matrix,
)


REQUIRED_COLUMNS = (
    "bar_index",
    "ready",
    "event",
    "event_id",
    "event_direction",
    "pivot_bars",
    "confirm_bars",
    "observed_bars",
    "label_end",
    "pivot_is_future",
    "pivot_is_existing",
)


def attach_duration_targets(
    frame: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """
    Extend the existing structure dataset with
    Week 12 duration targets.

    All new columns are labels or evaluation
    metadata, never model input features.
    """

    if (
        not isinstance(horizon, (int, np.integer))
        or horizon <= 0
    ):
        raise ValueError("Horizon must be a positive integer")

    missing = [
        name
        for name in REQUIRED_COLUMNS
        if name not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    frame = frame.copy()

    if not frame["event"].isin([0, 1]).all():
        raise ValueError("Invalid event indicator")

    event = frame["event"].eq(1)
    ready = frame["ready"].fillna(False).astype(bool)

    observed = frame["observed_bars"].to_numpy(
        dtype=float
    )

    pivot = frame["pivot_bars"].to_numpy(
        dtype=float
    )

    confirm = frame["confirm_bars"].to_numpy(
        dtype=float
    )

    # Validate observation duration.
    invalid_observed = (
        ~np.isfinite(observed)
        | (observed < 0)
        | (observed > horizon)
        | (observed != np.floor(observed))
    )

    if invalid_observed.any():
        raise ValueError(
            "Invalid observed_bars values"
        )

    # Validate observed events.
    invalid_event = event.to_numpy() & (
        ~np.isfinite(pivot)
        | ~np.isfinite(confirm)
        | (confirm <= 0)
        | (confirm > horizon)
        | (pivot > confirm)
        | (confirm != observed)
        | (pivot != np.floor(pivot))
        | (confirm != np.floor(confirm))
    )

    if invalid_event.any():
        raise ValueError(
            "Invalid event duration labels"
        )

    # Validate event identity.
    invalid_identity = event & (
        frame["event_id"].lt(0)
        | frame["event_id"].isna()
        | frame["event_id"].ne(
            frame["bar_index"] + frame["confirm_bars"]
        )
    )

    if invalid_identity.any():
        raise ValueError(
            "Invalid event identity"
        )

    if (
        event
        & ~frame["event_direction"].isin([-1, 1])
    ).any():
        raise ValueError("Invalid event direction")

    # Validate the label end used for split purging.
    expected_end = (
        frame["bar_index"]
        + frame["observed_bars"]
    )

    if not frame["label_end"].eq(expected_end).all():
        raise ValueError(
            "Invalid label_end values"
        )

    # ==================================================
    # TARGET 1: Future pivot duration
    # ==================================================

    future_pivot = (
        event
        & frame["pivot_bars"].gt(0)
    )

    existing_pivot = (
        event
        & frame["pivot_bars"].le(0)
    )

    if not frame["pivot_is_future"].eq(
        future_pivot
    ).all():
        raise ValueError("Inconsistent future pivot flags")

    if not frame["pivot_is_existing"].eq(
        existing_pivot
    ).all():
        raise ValueError("Inconsistent existing pivot flags")

    frame["target_pivot_duration"] = (
        frame["pivot_bars"].where(future_pivot)
    )

    frame["pivot_duration_ready"] = (
        ready
        & future_pivot
    )

    # ==================================================
    # TARGET 2: Confirmation duration
    # ==================================================

    frame["target_confirm_duration"] = (
        frame["confirm_bars"].where(event)
    )

    frame["confirm_duration_ready"] = (
        ready
        & event
    )

    # ==================================================
    # TARGET 3: Survival duration
    # ==================================================

    frame["survival_duration"] = (
        observed.astype(np.int64)
    )

    frame["survival_event"] = (
        event.astype(np.int8)
    )

    frame["survival_ready"] = (
        ready
        & frame["survival_duration"].gt(0)
    )

    # ==================================================
    # CENSORING
    # ==================================================

    frame["is_censored"] = ~event

    frame["is_horizon_censored"] = (
        ~event
        & frame["observed_bars"].eq(horizon)
    )

    frame["is_tail_censored"] = (
        ~event
        & frame["observed_bars"].lt(horizon)
    )

    # Is the event outcome within the complete
    # forecast horizon known?
    frame["horizon_outcome_known"] = (
        event
        | frame["observed_bars"].eq(horizon)
    )

    frame["duration_horizon"] = int(horizon)

    return frame



def prepare_duration_dataset(
    candles: pd.DataFrame,
    classifier,
    min_completed_legs: int = 5,
) -> dict[str, pd.DataFrame]:
    """
    Prepare Week 12 labels and causal
    duration-specific features.
    """

    candles = (
        candles.sort_values("open_time_ms")
        .reset_index(drop=True)
        .copy()
    )

    datasets = prepare_dataset(
        candles,
        classifier,
    )

    ranges = atr(
        candles["high"].to_numpy(dtype=float),
        candles["low"].to_numpy(dtype=float),
        candles["close"].to_numpy(dtype=float),
        14,
    )

    structures = {
        result.name: result.swings
        for result in detect_scales(
            candles,
            ranges,
        )
    }

    result = {}

    for scale, frame in datasets.items():

        print(
            f"Preparing duration features: {scale}",
            flush=True,
        )

        frame = attach_duration_targets(
            frame=frame,
            horizon=classifier.horizons[scale],
        )

        frame = attach_duration_features(
            frame=frame,
            swings=structures[scale],
            min_completed_legs=min_completed_legs,
        )

        result[scale] = frame

        print(
            f"  Total rows: {len(frame):,}",
            flush=True,
        )

        print(
            "  Duration features ready: "
            f"{frame['duration_features_ready'].sum():,}",
            flush=True,
        )

    return result



def duration_masks(
    frame: pd.DataFrame,
) -> dict:

    splits = chronological_masks(frame)

    # Maintain compatibility with Step 1
    # synthetic label-only tests.
    if "duration_features_ready" in frame:

        feature_ready = frame[
            "duration_features_ready"
        ].to_numpy(dtype=bool)

    else:

        feature_ready = frame[
            "ready"
        ].to_numpy(dtype=bool)

    target_masks = {
        "pivot": frame[
            "pivot_duration_ready"
        ].to_numpy(dtype=bool),

        "confirmation": frame[
            "confirm_duration_ready"
        ].to_numpy(dtype=bool),

        "survival": frame[
            "survival_ready"
        ].to_numpy(dtype=bool),
    }

    return {
        split_name: {
            target_name: (
                split_mask
                & target_mask
                & feature_ready
            )
            for target_name, target_mask
            in target_masks.items()
        }
        for split_name, split_mask
        in splits.items()
    }


def duration_feature_matrix(
    frame: pd.DataFrame,
) -> np.ndarray:

    return duration_matrix(frame)


def event_balanced_weights(
    frame: pd.DataFrame,
) -> np.ndarray:
    """
    Each unique swing event receives equal
    total weight, regardless of how many
    observations reference that event.

    Use only for observed-event regression.
    """

    if frame.empty:
        return np.empty(0, dtype=float)

    if (
        frame["event_id"].isna().any()
        or frame["event_id"].lt(0).any()
        or not frame["event"].eq(1).all()
    ):
        raise ValueError(
            "Event-balanced weights require "
            "observed events"
        )

    counts = (
        frame.groupby("event_id")["event_id"]
        .transform("size")
        .to_numpy(dtype=float)
    )

    weights = 1.0 / counts

    # Normalize mean weight to 1.
    weights /= weights.mean()

    return weights
