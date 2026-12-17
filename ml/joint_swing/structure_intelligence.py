"""Structural levels, HH/HL reconciliation, and pivot timing."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from ml.joint_swing.config import PROBABILITY_TOLERANCE
from ml.swing_classifier.predict import SwingClassifier


def _finite(value) -> float | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def confirmed_structural_levels(
    structure_row: pd.Series,
    *,
    current_price: float,
    atr: float,
) -> dict[str, Any]:
    """
    Causal reference levels available at the decision bar.

    Uses ATR-normalized support/resistance distances from the classifier
    feature vector (not training labels).
    """

    support_dist = _finite(structure_row.get("support_dist"))
    resistance_dist = _finite(structure_row.get("resistance_dist"))

    levels: dict[str, Any] = {
        "current_price": float(current_price),
        "atr": float(atr),
        "nearest_support": None,
        "nearest_resistance": None,
        "previous_confirmed_high": None,
        "previous_confirmed_low": None,
        "last_confirmed_high": None,
        "last_confirmed_low": None,
    }

    if atr > 0:
        if support_dist is not None:
            levels["nearest_support"] = float(current_price - support_dist * atr)
        if resistance_dist is not None:
            levels["nearest_resistance"] = float(
                current_price + resistance_dist * atr
            )

    return levels


def _swing_levels_at_bar(
    candles: pd.DataFrame,
    classifier: SwingClassifier,
    scale: str,
    bar_index: int,
) -> dict[str, float | None]:
    from ml.swing_classifier.train import SCALE_BY_NAME, _atr, _ordered_candles
    from structure.directional_change import DirectionalChange

    if scale not in SCALE_BY_NAME:
        raise ValueError(f"Unknown classifier scale {scale}")

    ordered = _ordered_candles(candles)
    atr_values = _atr(ordered)
    dc = DirectionalChange(
        SCALE_BY_NAME[scale].atr_multiple,
        SCALE_BY_NAME[scale].name,
    )
    swings = dc.detect(ordered, atr_values)

    last_high: float | None = None
    last_low: float | None = None
    prior_high: float | None = None
    prior_low: float | None = None

    for swing in sorted(swings, key=lambda item: item.confirm_index):
        if swing.confirm_index > bar_index:
            break
        if swing.direction == "up":
            prior_high = last_high
            last_high = float(swing.pivot_price)
        elif swing.direction == "down":
            prior_low = last_low
            last_low = float(swing.pivot_price)

    return {
        "previous_confirmed_high": prior_high,
        "previous_confirmed_low": prior_low,
        "last_confirmed_high": last_high,
        "last_confirmed_low": last_low,
    }


def enrich_confirmed_levels(
    levels: dict[str, Any],
    candles: pd.DataFrame,
    classifier: SwingClassifier,
    scale: str,
    bar_index: int,
) -> dict[str, Any]:
    swing_levels = _swing_levels_at_bar(
        candles,
        classifier,
        scale,
        bar_index,
    )
    levels.update(swing_levels)
    return levels


def price_implied_high_structure(
    target_price: Mapping[str, float],
    reference_high: float | None,
) -> tuple[float, float]:
    """Return (P(HH), P(LH)) implied by price quantiles vs last confirmed high."""

    if reference_high is None:
        return 0.5, 0.5

    keys = ("q10", "q25", "q50", "q75", "q90")
    above = sum(
        1.0
        for key in keys
        if float(target_price[key]) > reference_high
    ) / len(keys)
    return float(above), float(1.0 - above)


def price_implied_low_structure(
    target_price: Mapping[str, float],
    reference_low: float | None,
) -> tuple[float, float]:
    """Return (P(HL), P(LL)) implied by price quantiles vs last confirmed low."""

    if reference_low is None:
        return 0.5, 0.5

    keys = ("q10", "q25", "q50", "q75", "q90")
    below = sum(
        1.0
        for key in keys
        if float(target_price[key]) < reference_low
    ) / len(keys)
    return float(below), float(1.0 - below)


def reconcile_structure_probabilities(
    fused: Mapping[str, float],
    *,
    target_price_high: Mapping[str, float] | None,
    target_price_low: Mapping[str, float] | None,
    levels: Mapping[str, Any],
) -> dict[str, float]:
    """
    Blend classifier+fused structure probabilities with price placement.
    """

    p_hh = float(fused["HH"])
    p_hl = float(fused["HL"])
    p_lh = float(fused["LH"])
    p_ll = float(fused["LL"])
    p_no = float(fused["NO_EVENT"])

    ref_high = levels.get("last_confirmed_high")
    ref_low = levels.get("last_confirmed_low")

    if target_price_high is not None and ref_high is not None:
        ip_hh, ip_lh = price_implied_high_structure(
            target_price_high,
            float(ref_high),
        )
        p_hh *= ip_hh
        p_lh *= ip_lh

    if target_price_low is not None and ref_low is not None:
        ip_hl, ip_ll = price_implied_low_structure(
            target_price_low,
            float(ref_low),
        )
        p_hl *= ip_hl
        p_ll *= ip_ll

    total = p_hh + p_hl + p_lh + p_ll + p_no
    if total <= PROBABILITY_TOLERANCE:
        return dict(fused)

    scale = 1.0 / total
    return {
        "HH": p_hh * scale,
        "HL": p_hl * scale,
        "LH": p_lh * scale,
        "LL": p_ll * scale,
        "NO_EVENT": p_no * scale,
    }


def select_primary_outcome(probabilities: Mapping[str, float]) -> str:
    outcomes = {
        "HIGH": float(probabilities.get("HIGH", 0.0)),
        "LOW": float(probabilities.get("LOW", 0.0)),
        "NO_EVENT": float(probabilities.get("NO_EVENT", 0.0)),
    }
    return max(outcomes, key=outcomes.get)


def pivot_timing_probabilities(
    structure_row: pd.Series,
    *,
    primary_outcome: str,
    event_probability: float,
) -> dict[str, float]:
    """
    Split event mass between a future pivot versus an existing pivot leg.

    Uses only causal structure features (no pivot_is_future labels).
    """

    event_probability = float(min(1.0, max(0.0, event_probability)))
    if primary_outcome == "NO_EVENT":
        return {"future": 0.0, "existing": 0.0, "none": 1.0}

    has_swing = float(structure_row.get("has_swing", 0.0))
    bars_since = _finite(structure_row.get("bars_since_swing")) or 0.0
    last_direction = float(structure_row.get("last_direction", 0.0))

    if has_swing != 1.0:
        return {
            "future": event_probability,
            "existing": 0.0,
            "none": 1.0 - event_probability,
        }

    if bars_since <= 0.0:
        existing_share = 0.85
    elif primary_outcome == "HIGH" and last_direction > 0:
        existing_share = 0.70
    elif primary_outcome == "LOW" and last_direction < 0:
        existing_share = 0.70
    else:
        existing_share = 0.35

    existing = event_probability * existing_share
    future = event_probability - existing
    return {
        "future": float(future),
        "existing": float(existing),
        "none": float(1.0 - event_probability),
    }


def family_probabilities_from_structure(
    structure_probs: Mapping[str, float],
) -> dict[str, float]:
    return {
        "HIGH": float(structure_probs["HH"] + structure_probs["LH"]),
        "LOW": float(structure_probs["HL"] + structure_probs["LL"]),
        "NO_EVENT": float(structure_probs["NO_EVENT"]),
    }