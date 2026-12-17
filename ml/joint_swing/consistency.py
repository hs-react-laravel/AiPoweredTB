"""Structural and temporal validation for joint forecasts."""

from __future__ import annotations

from typing import Mapping

from ml.joint_swing.config import PROBABILITY_TOLERANCE
from ml.joint_swing.contracts import QUANTILE_KEYS


def quantiles_ordered(quantiles: Mapping[str, float]) -> bool:
    keys = [key for key in QUANTILE_KEYS if key in quantiles]
    if len(keys) < 2:
        return True
    values = [float(quantiles[key]) for key in keys]
    return all(left <= right for left, right in zip(values, values[1:]))


def confirmation_after_pivot(
    pivot_bars: Mapping[str, float],
    confirmation_bars: Mapping[str, float],
) -> bool:
    keys = [
        key
        for key in QUANTILE_KEYS
        if key in pivot_bars and key in confirmation_bars
    ]
    for key in keys:
        if float(confirmation_bars[key]) < float(pivot_bars[key]):
            return False
    return True


def probabilities_sum_to_one(
    probabilities: Mapping[str, float],
    *,
    keys: tuple[str, ...],
) -> bool:
    total = sum(float(probabilities[key]) for key in keys)
    return abs(total - 1.0) <= PROBABILITY_TOLERANCE


def validate_joint_forecast(forecast: Mapping) -> tuple[bool, list[str]]:
    violations: list[str] = []

    probabilities = forecast.get("probabilities", {})
    if not probabilities_sum_to_one(
        probabilities,
        keys=("HIGH", "LOW", "NO_EVENT"),
    ):
        violations.append("probabilities do not sum to 1")

    structure = forecast.get("structure_probabilities", {})
    if structure and not probabilities_sum_to_one(
        structure,
        keys=("HH", "HL", "LH", "LL", "NO_EVENT"),
    ):
        violations.append("structure_probabilities do not sum to 1")

    scenario = forecast.get("primary_scenario", {})
    outcome = scenario.get("outcome") or scenario.get("swing_family")
    if outcome == "NO_EVENT":
        return len(violations) == 0, violations

    price_delta = scenario.get("price_delta_atr") or scenario.get(
        "magnitude_atr"
    )
    if price_delta and not quantiles_ordered(price_delta):
        violations.append("price_delta quantiles are not ordered")

    target_price = scenario.get("target_price")
    if target_price and not quantiles_ordered(target_price):
        violations.append("target_price quantiles are not ordered")

    pivot = scenario.get("pivot_bars")
    confirmation = scenario.get("confirmation_bars")
    if pivot and confirmation and not confirmation_after_pivot(pivot, confirmation):
        violations.append("confirmation precedes pivot for some quantiles")

    return len(violations) == 0, violations