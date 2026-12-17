"""Convert conditional magnitude and duration into price-time scenarios."""

from __future__ import annotations

from typing import Mapping

from ml.joint_swing.contracts import QUANTILE_KEYS, quantile_dict_from_mapping


def magnitude_to_target_price(
    *,
    current_price: float,
    atr: float,
    magnitude_atr: Mapping[str, float],
    swing_family: str,
) -> dict[str, float]:
    if current_price <= 0 or atr <= 0:
        raise ValueError("current_price and atr must be positive")

    magnitudes = quantile_dict_from_mapping(magnitude_atr)
    family = swing_family.upper()

    if family == "HIGH":
        return {
            key: float(current_price + magnitudes[key] * atr)
            for key in QUANTILE_KEYS
        }

    if family == "LOW":
        # Lower tail of the price distribution uses upper magnitude quantiles.
        return {
            "q10": float(current_price - magnitudes["q90"] * atr),
            "q25": float(current_price - magnitudes["q75"] * atr),
            "q50": float(current_price - magnitudes["q50"] * atr),
            "q75": float(current_price - magnitudes["q25"] * atr),
            "q90": float(current_price - magnitudes["q10"] * atr),
        }

    raise ValueError("magnitude_to_target_price requires swing_family HIGH or LOW")


def bars_to_hours(bars: Mapping[str, float]) -> dict[str, float]:
    return {
        key: float(value) / 4.0
        for key, value in bars.items()
    }


def select_primary_swing_family(probabilities: Mapping[str, float]) -> str:
    candidates = {
        "HIGH": float(probabilities.get("HIGH", 0.0)),
        "LOW": float(probabilities.get("LOW", 0.0)),
    }
    return max(candidates, key=candidates.get)