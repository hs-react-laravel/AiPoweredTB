"""Validation-fitted fusion, cost-gated positions, and the net-of-cost gate."""

import math

import numpy as np
import pandas as pd
import pytest

from backtest.costs import CostModel
from ml.signal_fusion import (
    ENGINE_VERSION,
    FusionParams,
    class_probabilities,
    feature_names,
    fit_ridge,
    forecast_frame,
    gated_position,
    nonoverlapping,
    round_trip_fraction,
    score_policy,
)
from ml.signal_fusion import LinearModel, PredictionEngine, _fit_horizon


def test_round_trip_counts_both_sides_and_the_gate_stays_flat_inside_the_hurdle():
    costs = CostModel(spread_bps=1.0, commission_bps=4.0, slippage_bps=1.0, funding_rate=0.0)
    assert round_trip_fraction(costs) == pytest.approx(0.0011)
    position = gated_position(np.array([0.2, 0.05, -0.4]), np.array([0.1, 0.1, 0.1]), hurdle=1.0)
    assert position.tolist() == [1.0, 0.0, -1.0]
    assert nonoverlapping(np.array([0, 1, 2, 5, 6, 10]), horizon=4).tolist() == [0, 5, 10]


def test_probabilities_respect_the_band():
    probabilities = class_probabilities(np.array([4.0, np.nan]), np.array([0.2, 0.2]), 0.5)
    assert probabilities[0, 2] > 0.99
    assert probabilities[0].sum() == pytest.approx(1.0)
    assert np.isnan(probabilities[1]).all()


def test_ridge_uses_only_the_rows_it_is_given():
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(40, 2))
    target = matrix @ np.array([1.5, -0.5])
    first, _, _ = fit_ridge(matrix[:20], target[:20], 0.1)
    mutated = target.copy()
    mutated[20:] += 100.0
    second, _, _ = fit_ridge(matrix[:20], mutated[:20], 0.1)
    np.testing.assert_allclose(first, second)


def test_a_trade_does_not_read_past_its_exit():
    close = np.linspace(100.0, 110.0, 12)
    frame = pd.DataFrame(
        {
            "close": close,
            "atr": np.full(12, 1.0),
            "available_at_ms": np.arange(12) * 900_000,
        }
    )
    expected = np.zeros(12)
    expected[0] = 2.0
    costs = CostModel(spread_bps=0.0, commission_bps=1.0, slippage_bps=0.0, funding_rate=0.0)
    original = score_policy(frame, np.array([0]), expected, horizon=4, hurdle=0.0, costs=costs)
    changed = frame.copy()
    changed.loc[8:, "close"] = 1.0
    later = score_policy(changed, np.array([0]), expected, horizon=4, hurdle=0.0, costs=costs)
    assert later["net_sum"] == pytest.approx(original["net_sum"])
    changed.loc[4, "close"] = close[4] * 1.05
    moved = score_policy(changed, np.array([0]), expected, horizon=4, hurdle=0.0, costs=costs)
    assert moved["net_sum"] != pytest.approx(original["net_sum"])


def test_regime_interactions_beat_either_signal_after_costs():
    frame, validation, test = _specialized_book()
    params = FusionParams(horizons=(1,), penalties=(0.1,), hurdles=(0.0, 1.0))
    costs = CostModel(spread_bps=0.0, commission_bps=1.0, slippage_bps=0.0, funding_rate=0.0)
    _fitted, block = _fit_horizon(
        frame,
        frame["y_1"].to_numpy(dtype=np.float64),
        validation,
        test,
        horizon=1,
        kept=("calm",),
        params=params,
        costs=costs,
        band=0.5,
    )
    nets = {row["model"]: row["net_sum"] for row in block["models"]}
    assert nets["ensemble"] > max(nets[name] for name in nets if name != "ensemble")
    assert block["coefficients"][0]["name"] == "intercept"
    names = [item["name"] for item in block["coefficients"]]
    assert "g_edge_x_calm" in names
    assert feature_names("ensemble", ("calm",))[-1] == "trend_edge_x_calm"


def test_prediction_frame_names_the_horizon_and_ignores_a_later_signal():
    frame = _specialized_book()[0].iloc[:30].reset_index(drop=True)
    model = LinearModel(
        names=feature_names("ensemble", ("calm",)),
        center=np.zeros(len(feature_names("ensemble", ("calm",)))),
        scale=np.ones(len(feature_names("ensemble", ("calm",)))),
        coefficients=np.zeros(len(feature_names("ensemble", ("calm",))) + 1),
        residual_std=0.4,
        hurdle=math.inf,
        penalty=1.0,
    )
    model.coefficients[1] = 0.5  # g_down weight, just to make the mean finite
    engine = PredictionEngine(
        FusionParams(horizons=(1,)),
        CostModel(),
        0.5,
        ("calm", "hot"),
        ("calm",),
        {1: model},
        {},
    )
    forecast = forecast_frame(frame, engine)
    assert list(forecast.columns) == [
        "open_time_ms",
        "available_at_ms",
        "horizon",
        "expected_return",
        "p_down",
        "p_sideways",
        "p_up",
        "uncertainty",
        "position",
        "engine_version",
    ]
    assert forecast["engine_version"].iloc[0] == ENGINE_VERSION
    assert forecast["horizon"].tolist() == [1] * len(frame)
    assert (forecast["position"] == 0).all()
    mutated = frame.copy()
    mutated.loc[mutated.index[-1], "g_up_1"] = 99.0
    changed = forecast_frame(mutated, engine)
    assert changed["expected_return"].iloc[0] == pytest.approx(forecast["expected_return"].iloc[0])


def _specialized_book():
    rng = np.random.default_rng(2)
    count = 500
    calm = np.zeros(count)
    calm[np.arange(count) % 40 < 20] = 1.0
    signal_a = rng.normal(size=count)
    signal_b = rng.normal(size=count)
    target = np.where(calm > 0.5, 0.8 * signal_a, 0.8 * signal_b)
    target = target + rng.normal(scale=0.05, size=count)
    close = np.empty(count)
    close[0] = 10_000.0
    atr = np.full(count, 100.0)
    for index in range(count - 1):
        close[index + 1] = close[index] * (1.0 + target[index] * atr[index] / close[index])
    frame = pd.DataFrame(
        {
            "open_time_ms": np.arange(count) * 900_000,
            "available_at_ms": np.arange(1, count + 1) * 900_000,
            "close": close,
            "atr": atr,
            "trend_edge": rng.normal(scale=0.1, size=count),
            "p_calm": calm,
            "p_hot": 1.0 - calm,
            "g_down_1": 0.5 - 0.5 * np.clip(signal_a, -1.0, 1.0),
            "g_side_1": np.zeros(count),
            "g_up_1": 0.5 + 0.5 * np.clip(signal_a, -1.0, 1.0),
            "c_down_1": 0.3 + rng.normal(scale=0.01, size=count),
            "c_side_1": np.full(count, 0.4),
            "c_up_1": 0.3 + rng.normal(scale=0.01, size=count),
            "r_mean_1": signal_b,
            "y_1": target,
        }
    )
    validation = np.arange(150, 350)
    test = np.arange(360, 490)
    return frame, validation, test
