"""Convert conditional magnitude and duration into price-time scenarios."""

from __future__ import annotations

from typing import Mapping

from ml.joint_swing.contracts import QUANTILE_KEYS, quantile_dict_from_mapping


def signed_price_delta_to_target_price(
    *,
    current_price: float,
    atr: float,
    price_delta_atr: Mapping[str, float],
) -> dict[str, float]:
    """
    Convert signed ATR-normalized price deltas into absolute prices.

    Week 11 ``price_delta_atr`` models predict (pivot - decision_close) / ATR,
    already signed for the conditional high/low side.
    """

    if current_price <= 0 or atr <= 0:
        raise ValueError("current_price and atr must be positive")

    deltas = quantile_dict_from_mapping(price_delta_atr)
    return {
        key: float(current_price + deltas[key] * atr)
        for key in QUANTILE_KEYS
    }


def magnitude_to_target_price(
    *,
    current_price: float,
    atr: float,
    magnitude_atr: Mapping[str, float],
    swing_family: str,
) -> dict[str, float]:
    """Backward-compatible alias for signed price deltas."""

    _ = swing_family.upper()
    return signed_price_delta_to_target_price(
        current_price=current_price,
        atr=atr,
        price_delta_atr=magnitude_atr,
    )


def bars_to_hours(bars: Mapping[str, float]) -> dict[str, float]:
    return {
        key: float(value) / 4.0
        for key, value in bars.items()
    }


def select_primary_swing_family(probabilities: Mapping[str, float]) -> str:
    from ml.joint_swing.structure_intelligence import select_primary_outcome

    outcome = select_primary_outcome(probabilities)
    if outcome == "NO_EVENT":
        return "NO_EVENT"
    return outcome