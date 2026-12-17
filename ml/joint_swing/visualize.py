"""Lightweight console summaries for joint forecasts."""

from __future__ import annotations

from typing import Any, Mapping


def print_forecast_summary(forecast: Mapping[str, Any]) -> None:
    probabilities = forecast["probabilities"]
    scenario = forecast["primary_scenario"]
    outcome = scenario.get("outcome") or scenario.get("swing_family")

    print(f"Scale: {forecast['scale']}")
    print(f"Price: {forecast['current_price']:.2f}")
    print(
        "Probabilities: "
        f"HIGH {probabilities['HIGH']:.1%}, "
        f"LOW {probabilities['LOW']:.1%}, "
        f"NO_EVENT {probabilities['NO_EVENT']:.1%}"
    )
    if outcome == "NO_EVENT":
        print(f"Primary outcome: NO_EVENT")
    else:
        prices = scenario["target_price"]
        pivot = scenario["pivot_bars"]
        print(
            f"Primary {outcome} "
            f"target q50={prices['q50']:.2f} "
            f"pivot q50={pivot['q50']:.0f} bars"
        )
    print(
        f"Structural consistency: {forecast.get('structural_consistency')}"
    )