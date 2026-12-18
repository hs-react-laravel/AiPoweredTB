"""Replay production JointSwingPredictor on historical decision bars."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ml.joint_swing.evaluate import (
    joint_success_for_row,
    multiclass_brier_score,
    multiclass_log_loss,
    predicted_family_from_forecast,
    realized_family_from_row,
)
from ml.joint_swing.labels import joint_success_row
from ml.joint_swing.predictor import JointSwingPredictor


def evaluate_production_on_partition(
    predictor: JointSwingPredictor,
    candles: pd.DataFrame,
    frame: pd.DataFrame,
    scale: str,
    *,
    partition: str = "test",
    research_mode: bool = True,
    max_rows: int | None = None,
) -> dict[str, Any]:
    subset = frame.loc[frame["partition"] == partition].sort_values("bar_index")
    if max_rows is not None and len(subset) > max_rows:
        subset = subset.iloc[:: max(1, len(subset) // max_rows)]

    context = predictor.build_inference_context(candles)
    fusion_weight = float(
        predictor._scale_joint_artifacts(scale).get(
            "classifier_weight",
            predictor.classifier_fusion_weight,
        )
    )

    successes: list[bool] = []
    log_losses: list[float] = []
    briers: list[float] = []
    family_hits: list[bool] = []

    for _, row in subset.iterrows():
        bar = int(row["bar_index"])
        try:
            forecast = predictor.forecast_at_bar(
                candles,
                context,
                scale,
                bar_index=bar,
                research_mode=research_mode,
            )
        except ValueError:
            continue

        realized = realized_family_from_row(row)
        if realized not in ("HIGH", "LOW", "NO_EVENT"):
            continue

        predicted = predicted_family_from_forecast(forecast)
        probs = forecast["probabilities"]
        log_losses.append(multiclass_log_loss(probs, realized))
        briers.append(multiclass_brier_score(probs, realized))

        primary = forecast.get("primary_scenario") or {}
        if predicted == "HIGH":
            d10 = primary.get("price_delta_atr", {}).get("q10")
            d90 = primary.get("price_delta_atr", {}).get("q90")
            p10 = primary.get("pivot_bars", {}).get("q10")
            p90 = primary.get("pivot_bars", {}).get("q90")
        elif predicted == "LOW":
            d10 = primary.get("price_delta_atr", {}).get("q10")
            d90 = primary.get("price_delta_atr", {}).get("q90")
            p10 = primary.get("pivot_bars", {}).get("q10")
            p90 = primary.get("pivot_bars", {}).get("q90")
        else:
            d10 = d90 = p10 = p90 = float("nan")

        success = joint_success_row(
            realized_family=realized,
            predicted_family=predicted,
            realized_price_delta_atr=float(row.get("realized_price_delta_atr", float("nan"))),
            pred_price_delta_q10=float(d10) if d10 is not None else float("nan"),
            pred_price_delta_q90=float(d90) if d90 is not None else float("nan"),
            realized_pivot_bars=float(row.get("realized_pivot_bars", float("nan"))),
            pred_pivot_q10=float(p10) if p10 is not None else float("nan"),
            pred_pivot_q90=float(p90) if p90 is not None else float("nan"),
        )
        successes.append(success)
        family_hits.append(predicted == realized)

    return {
        "partition": partition,
        "rows_scored": len(successes),
        "joint_type_price_time_success_rate": _mean(successes),
        "family_accuracy": _mean(family_hits),
        "family_log_loss": _mean(log_losses),
        "multiclass_brier": _mean(briers),
        "fusion_classifier_weight": fusion_weight,
        "pipeline": "joint_swing_predictor.forecast_at_bar",
    }


def _mean(values: list) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))