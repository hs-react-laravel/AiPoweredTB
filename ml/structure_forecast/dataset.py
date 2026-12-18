
from __future__ import annotations

import numpy as np
import pandas as pd

from features.indicators import atr
from structure.multi_scale import detect_scales
from ml.swing_classifier.train import point_in_time_all
from ml.swing_classifier.predict import FEATURE_COLUMNS
from ml.swing_events import (
    attach_prediction_sampling,
    event_config_from_swing_params,
    prediction_sample_mask,
)

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def resolve_event_config(classifier, horizon: int):
    """Build per-scale event sampling from the trained classifier contract."""

    return event_config_from_swing_params(
        getattr(classifier, "swing_params", None),
        horizon,
    )


def prepare_dataset(candles, classifier):
    candles = (
        candles.sort_values("open_time_ms")
        .reset_index(drop=True)
        .copy()
    )

    close = candles["close"].to_numpy(dtype=float)

    ranges = atr(
        candles["high"].to_numpy(dtype=float),
        candles["low"].to_numpy(dtype=float),
        close,
        14,
    )

    scales = tuple(classifier.horizons)

    features = point_in_time_all(
        candles,
        classifier.feature_params,
        scales,
    )

    structures = {
        result.name: result.swings
        for result in detect_scales(candles, ranges)
    }

    datasets = {}
    n = len(candles)
    bars = np.arange(n)

    for scale in scales:
        horizon = classifier.horizons[scale]
        frame = features[scale].copy()
        swings = structures[scale]

        confirms = np.array(
            [s.confirm_index for s in swings],
            dtype=int,
        )

        positions = np.searchsorted(
            confirms, bars, side="right"
        )

        frame["decision_close"] = close
        frame["decision_atr"] = ranges
        frame["bar_index"] = bars

        frame["event"] = 0
        frame["observed_bars"] = np.minimum(
            horizon, n - 1 - bars
        )

        frame["label_end"] = (
            bars + frame["observed_bars"].to_numpy()
        )

        for name in (
            "price_delta_atr",
            "leg_magnitude_atr",
            "pivot_bars",
            "confirm_bars",
            "event_direction",
        ):
            frame[name] = np.nan

        frame["event_id"] = -1
        frame["pivot_index"] = -1
        frame["confirm_index"] = -1

        matrix = frame[list(FEATURE_COLUMNS)].to_numpy(
            dtype=float
        )

        frame["ready"] = (
            np.isfinite(matrix).all(axis=1)
            & np.isfinite(ranges)
            & (ranges > 0)
            & (frame["has_swing"] == 1)
        )

        frame = attach_prediction_sampling(
            frame,
            resolve_event_config(classifier, horizon),
        )
        predict = prediction_sample_mask(frame)

        for i, pos in enumerate(positions):
            if not predict[i]:
                continue
            if pos >= len(swings):
                continue

            swing = swings[pos]
            delay = swing.confirm_index - i

            if delay > horizon:
                continue

            frame.at[i, "event_id"] = swing.confirm_index
            frame.at[i, "pivot_index"] = swing.pivot_index
            frame.at[i, "confirm_index"] = swing.confirm_index

            frame.at[i, "event"] = 1
            frame.at[i, "observed_bars"] = delay
            frame.at[i, "label_end"] = swing.confirm_index
            frame.at[i, "confirm_bars"] = delay
            frame.at[i, "pivot_bars"] = (
                swing.pivot_index - i
            )

            frame.at[i, "event_direction"] = (
                1 if swing.direction == "up" else -1
            )

            if np.isfinite(ranges[i]) and ranges[i] > 0:
                frame.at[i, "price_delta_atr"] = (
                    swing.pivot_price - close[i]
                ) / ranges[i]

                frame.at[i, "leg_magnitude_atr"] = (
                    swing.magnitude / ranges[i]
                )
        
        frame["pivot_is_future"] = (
            (frame["event"] == 1)
            & (frame["pivot_bars"] > 0)
        )

        frame["pivot_is_existing"] = (
            (frame["event"] == 1)
            & (frame["pivot_bars"] <= 0)
        )

        frame = attach_event_identity(frame)

        datasets[scale] = frame

    return datasets


def chronological_masks(frame):
    """
    60% training
    10% validation
    15% calibration
    15% final test

    Labels crossing a split boundary are purged.
    """
    n = len(frame)

    bar = frame["bar_index"].to_numpy()
    end = frame["label_end"].to_numpy()
    ready = frame["ready"].to_numpy(dtype=bool)
    sample = prediction_sample_mask(frame)

    boundaries = (
        0,
        int(n * 0.60),
        int(n * 0.70),
        int(n * 0.85),
        n,
    )

    masks = {}

    for name, start, stop in zip(
        ("train", "validation", "calibration", "test"),
        boundaries[:-1],
        boundaries[1:],
    ):
        masks[name] = (
            ready
            & sample
            & (bar >= start)
            & (bar < stop)
            & (end < stop)
        )

    return masks


def feature_matrix(frame):
    return frame[list(FEATURE_COLUMNS)].to_numpy(
        dtype=np.float64
    )


def attach_event_identity(frame):
    """
    Attach swing event identifiers to the dataset.

    These columns are labels and evaluation metadata.
    They must never be used as model input features.
    """

    frame = frame.copy()

    event = (
        frame["event"].eq(1)
        & np.isfinite(frame["pivot_bars"])
        & np.isfinite(frame["confirm_bars"])
    )

    frame["event_id"] = -1
    frame["pivot_index"] = -1
    frame["confirm_index"] = -1

    decision = frame.loc[
        event, "bar_index"
    ].to_numpy(dtype=np.int64)

    pivot_bars = frame.loc[
        event, "pivot_bars"
    ].to_numpy(dtype=np.int64)

    confirm_bars = frame.loc[
        event, "confirm_bars"
    ].to_numpy(dtype=np.int64)

    pivot_index = decision + pivot_bars
    confirm_index = decision + confirm_bars

    frame.loc[event, "pivot_index"] = pivot_index

    frame.loc[event, "confirm_index"] = confirm_index

    # Confirmation index identifies an event
    # within one scale and one dataset.
    frame.loc[event, "event_id"] = confirm_index

    frame["pivot_is_future"] = (
        event
        & frame["pivot_bars"].gt(0)
    )

    frame["pivot_is_existing"] = (
        event
        & frame["pivot_bars"].le(0)
    )

    return frame
