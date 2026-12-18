"""Causal inference helpers: timestamp alignment and pivot status."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


LABEL_COLUMNS = frozenset(
    {
        "event",
        "event_id",
        "event_direction",
        "pivot_bars",
        "confirm_bars",
        "pivot_is_future",
        "pivot_is_existing",
        "price_delta_atr",
        "leg_magnitude_atr",
        "observed_bars",
        "label_end",
        "pivot_index",
        "confirm_index",
        "target_pivot_duration",
        "target_confirm_duration",
        "survival_duration",
    }
)


@dataclass(frozen=True)
class AlignedDecision:
    bar_index: int
    open_time_ms: int
    available_at_ms: int | None
    classifier_row: pd.Series
    structure_row: pd.Series
    duration_row: pd.Series


def decision_bar_index(candles: pd.DataFrame) -> int:
    return len(candles) - 1


def decision_open_time_ms(candles: pd.DataFrame) -> int:
    return int(candles.iloc[-1]["open_time_ms"])


def infer_pivot_status_causal(structure_row: pd.Series) -> str:
    """
    Pivot lifecycle hint from causal structure features only.

    Does not use pivot_is_future / pivot_is_existing training labels.
    """

    has_swing = float(structure_row.get("has_swing", 0.0))
    if has_swing != 1.0:
        return "no_active_structure"

    bars_since = float(structure_row.get("bars_since_swing", float("nan")))
    if np.isfinite(bars_since) and bars_since <= 0:
        return "at_confirmed_swing"

    return "forward"


def _row_at_bar(
    frame: pd.DataFrame,
    bar_index: int,
    *,
    ready_column: str | None = None,
) -> pd.Series:
    subset = frame.loc[frame["bar_index"] == bar_index]
    if ready_column is not None:
        subset = subset.loc[subset[ready_column].astype(bool)]
    if subset.empty:
        raise ValueError(
            f"No row at bar_index={bar_index}"
            + (f" with {ready_column}=True" if ready_column else "")
        )
    return subset.iloc[-1]


def align_decision_rows(
    *,
    candles: pd.DataFrame,
    classifier_frame: pd.DataFrame,
    structure_frame: pd.DataFrame,
    duration_frame: pd.DataFrame,
    scale: str,
    bar_index: int | None = None,
) -> AlignedDecision:
    if bar_index is None:
        bar_index = decision_bar_index(candles)
    else:
        bar_index = int(bar_index)

    if bar_index < 0 or bar_index >= len(candles):
        raise ValueError(f"bar_index {bar_index} outside candle range [0, {len(candles)})")
    open_time_ms = int(candles.iloc[bar_index]["open_time_ms"])

    scale_classifier = classifier_frame.loc[
        classifier_frame["scale"] == scale
    ]
    if scale_classifier.empty:
        raise ValueError(f"No classifier predictions for scale {scale}")

    classifier_matches = scale_classifier.loc[
        scale_classifier["open_time_ms"] == open_time_ms
    ]
    if classifier_matches.empty:
        raise ValueError(
            f"Classifier has no prediction at decision open_time_ms="
            f"{open_time_ms} for scale {scale}"
        )
    classifier_row = classifier_matches.iloc[-1]

    structure_row = _row_at_bar(
        structure_frame,
        bar_index,
        ready_column="ready",
    )
    duration_row = _row_at_bar(
        duration_frame,
        bar_index,
        ready_column="duration_features_ready",
    )

    available_at_ms = None
    if "available_at_ms" in classifier_row.index:
        value = classifier_row["available_at_ms"]
        if pd.notna(value):
            available_at_ms = int(value)

    structure_open = structure_row.get("open_time_ms")
    if structure_open is not None and pd.notna(structure_open):
        if int(structure_open) != open_time_ms:
            raise ValueError(
                "Structure open_time_ms does not match decision candle"
            )

    return AlignedDecision(
        bar_index=bar_index,
        open_time_ms=open_time_ms,
        available_at_ms=available_at_ms,
        classifier_row=classifier_row,
        structure_row=structure_row,
        duration_row=duration_row,
    )


def timestamp_metadata(aligned: AlignedDecision) -> dict[str, Any]:
    return {
        "bar_index": aligned.bar_index,
        "open_time_ms": aligned.open_time_ms,
        "available_at_ms": aligned.available_at_ms,
        "classifier_open_time_ms": int(aligned.classifier_row["open_time_ms"]),
        "timestamps_aligned": (
            int(aligned.classifier_row["open_time_ms"]) == aligned.open_time_ms
        ),
    }