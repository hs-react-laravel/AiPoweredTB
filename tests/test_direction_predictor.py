"""Fixed-horizon forecasts, validation MAE, and the precommitted cost hurdle."""

import math

import numpy as np
import pandas as pd
import pytest

from backtest.costs import CostModel
from features.indicators import atr as wilder_atr
from features.spec import FeatureParams
from ml.direction_predictor import (
    FORECAST_COLUMNS,
    HURDLE,
    PREDICTOR_VERSION,
    DirectionPredictor,
    PredictorError,
    PredictorParams,
    build_study_frame,
    class_probabilities,
    fit_from_frame,
    forecast_frame,
    kept_conditions,
    round_trip_fraction,
    score_book,
    select_location,
    validation_book,
)


def test_penalty_follows_validation_mae_and_the_test_block_cannot_change_it():
    matrix, target, train, validation, test = _mae_sample()
    chosen, rows = select_location(matrix, target, train, validation, (0.1, 100.0))
    by_penalty = {row["penalty"]: row["validation_mae"] for row in rows if row["kind"] == "ridge"}
    assert by_penalty[100.0] < by_penalty[0.1]
    assert chosen.penalty == min(rows, key=lambda row: row["validation_mae"])["penalty"]
    mutated = target.copy()
    mutated[test] += 50.0
    again, _rows = select_location(matrix, mutated, train, validation, (0.1, 100.0))
    np.testing.assert_allclose(chosen.coefficients, again.coefficients)


def test_a_perfect_supporting_forecast_stays_out_of_the_position():
    frame = _frame(returns=np.zeros(500), close_step=0.0)
    frame["signal"] = 0.0
    supporting = frame["return_1"].to_numpy(dtype=np.float64) + 4.0
    params = PredictorParams(horizons=(1,), penalties=(0.1, 100.0), probability_scales=(1.0,), min_trades=30)
    costs = _costs()
    model = fit_from_frame(
        frame,
        ("signal",),
        params,
        costs,
        supporting={1: supporting},
    )
    block = model.report["horizons_report"][0]
    assert model.report["protocol"]["hurdles_evaluated"] == [HURDLE]
    assert block["selected_return"]["kind"] != "tcn"
    supporting_row = next(row for row in block["return_selection"] if row["kind"] == "tcn")
    assert supporting_row["eligible"] is False
    assert supporting_row["validation_mae"] == pytest.approx(4.0)
    assert block["test"]["supporting_mae"] == pytest.approx(4.0)
    forecast = forecast_frame(frame, model)
    assert (forecast["position"] == 0).all()
    assert forecast["predictor_version"].iloc[0] == PREDICTOR_VERSION


def test_the_hurdle_stays_precommitted_when_a_lower_multiple_would_profit():
    """A small forecast that fails one round trip stays flat even if trading it would pay."""

    count = 500
    returns = np.full(count, 0.02)
    frame = _frame(returns=returns, close_step=50.0, atr=1.0, close0=10_000.0)
    frame["signal"] = 1.0
    params = PredictorParams(horizons=(1,), penalties=(1.0,), probability_scales=(1.0,), min_trades=30)
    costs = _costs()
    model = fit_from_frame(frame, ("signal",), params, costs)
    block = model.report["horizons_report"][0]
    assert block["hurdle"] is None
    assert block["validation_book"]["trades"] == 0
    opened = score_book(frame, np.arange(120, 200), np.full(count, 0.02), 1, 0.0, costs)
    assert opened["net_sum"] > 0
    forecast = forecast_frame(frame, model)
    assert (forecast["position"] == 0).all()


def test_a_clear_book_keeps_the_one_precommitted_hurdle():
    count = 500
    returns = np.full(count, 2.0)
    frame = _frame(returns=returns, close_step=2.0, atr=100.0, close0=200.0)
    frame["signal"] = 1.0
    params = PredictorParams(horizons=(1,), penalties=(1.0,), probability_scales=(1.0,), min_trades=30, hurdle=1.0)
    model = fit_from_frame(frame, ("signal",), params, _costs())
    block = model.report["horizons_report"][0]
    assert block["hurdle"] == 1.0
    assert block["validation_book"]["deployed"]
    assert block["validation_book"]["trades"] >= 30
    forecast = forecast_frame(frame, model)
    assert (forecast["position"] == 1).all()


def test_validation_book_deploys_on_cost_or_bootstrap_and_otherwise_stays_flat():
    costs = _costs()
    round_trip = round_trip_fraction(costs)
    fat = _book_from_gross(np.full(40, round_trip + 0.01), costs)
    assert fat["deployed"]
    assert fat["net_per_trade"] > round_trip

    steady = _book_from_gross(np.full(40, round_trip + 0.0003), costs)
    assert steady["trades"] >= 30
    assert steady["net_per_trade"] < round_trip
    assert steady["bootstrap_lower"] > 0.0
    assert steady["deployed"]

    noisy = _book_from_gross(np.array([0.01] * 20 + [-0.007] * 20), costs)
    assert noisy["trades"] >= 30
    assert 0.0 < noisy["net_per_trade"] < round_trip
    assert noisy["bootstrap_lower"] <= 0.0
    assert not noisy["deployed"]

    short = _book_from_gross(np.full(5, 0.05), costs)
    assert short["net_per_trade"] > round_trip
    assert not short["deployed"]


def test_ridge_that_beats_the_constant_disagrees_with_the_supporting_sign():
    count = 500
    signal = np.linspace(-2.0, 2.0, count)
    returns = 0.8 * signal
    frame = _frame(returns=returns, close_step=30.0, atr=100.0, close0=5_000.0)
    frame["signal"] = signal
    supporting = -np.abs(returns) - 1.0
    params = PredictorParams(horizons=(1,), penalties=(0.1, 100.0), probability_scales=(1.0,), min_trades=30)
    model = fit_from_frame(frame, ("signal",), params, _costs(), supporting={1: supporting})
    block = model.report["horizons_report"][0]
    assert block["selected_return"]["kind"] == "ridge"
    assert block["selected_return"]["penalty"] == 0.1
    forecast = forecast_frame(frame, model)
    last = forecast.iloc[-1]
    assert last["expected_return"] > 0
    assert last["position"] == 1
    assert last["q10"] <= last["q50"] <= last["q90"]
    assert last[["p_down", "p_sideways", "p_up"]].sum() == pytest.approx(1.0)


def test_a_later_row_does_not_change_an_earlier_forecast():
    frame = _frame(returns=np.linspace(-1.0, 1.0, 500), close_step=0.2, atr=50.0, close0=10_000.0)
    frame["signal"] = np.linspace(-1.0, 1.0, 500)
    params = PredictorParams(horizons=(1, 4), penalties=(1.0,), probability_scales=(1.0,), min_trades=5)
    model = fit_from_frame(frame, ("signal",), params, _costs())
    original = forecast_frame(frame, model)
    changed = frame.copy()
    changed.loc[changed.index[-1], "signal"] = 99.0
    changed.loc[changed.index[-1], "return_1"] = 99.0
    changed.loc[changed.index[-1], "close"] = 1.0
    updated = forecast_frame(changed, model)
    last = frame["open_time_ms"].iloc[-1]
    pd.testing.assert_frame_equal(
        original.loc[original["open_time_ms"] != last].reset_index(drop=True),
        updated.loc[updated["open_time_ms"] != last].reset_index(drop=True),
    )
    moved = updated.loc[updated["open_time_ms"].eq(last) & updated["horizon"].eq(1), "expected_return"].iloc[0]
    prior = original.loc[original["open_time_ms"].eq(last) & original["horizon"].eq(1), "expected_return"].iloc[0]
    assert moved != pytest.approx(prior)


def test_filtered_regime_probability_changes_the_forward_expectation():
    count = 500
    bull = np.zeros(count)
    bull[:250] = 1.0
    bull[250:] = 0.0
    returns = np.where(bull > 0.5, 1.5, -1.5)
    frame = _frame(returns=returns, close_step=0.0, atr=80.0, close0=10_000.0)
    frame["signal"] = 0.1
    frame["p_bull_trending"] = bull
    frame["p_range"] = 1.0 - bull
    frame["regime"] = np.where(bull > 0.5, "bull_trending", "range")
    params = PredictorParams(horizons=(1,), penalties=(0.1,), probability_scales=(1.0,), min_trades=5)
    model = fit_from_frame(
        frame,
        ("signal",),
        params,
        _costs(),
        condition_columns=kept_conditions(("p_bull_trending", "p_range")),
        reference_condition="p_range",
    )
    assert "p_bull_trending" in model.feature_names
    assert "p_range" not in model.feature_names
    forecast = forecast_frame(frame, model)
    bullish = forecast.loc[forecast["regime"].eq("bull_trending"), "expected_return"].mean()
    quiet = forecast.loc[forecast["regime"].eq("range"), "expected_return"].mean()
    assert bullish > 0
    assert quiet < 0
    assert "p_range" in model.report["reference_condition"]


def test_quantiles_and_direction_use_the_same_width():
    rng = np.random.default_rng(1)
    knots = np.quantile(rng.normal(size=2000), np.linspace(0, 1, 101))
    probs = np.linspace(0, 1, knots.size)
    probabilities = class_probabilities(np.array([6.0, np.nan]), np.array([0.4, 0.4]), 0.5, knots, probs)
    assert probabilities[0, 2] > 0.99
    assert probabilities[0].sum() == pytest.approx(1.0)
    assert np.isnan(probabilities[1]).all()


def test_study_frame_label_uses_the_current_atr_and_stops_at_the_horizon():
    candles = _market(160, seed=2)
    feature_params = FeatureParams(
        norm_window=20,
        swing_left=1,
        swing_right=1,
        ema_length=5,
        rsi_length=5,
        macd_fast=4,
        macd_slow=8,
        macd_signal=3,
        atr_length=14,
        volume_window=5,
        vol_window=5,
        momentum_length=5,
    )
    frame = build_study_frame(candles, feature_params, (4,), 0.5)
    close = candles["close"].to_numpy(dtype=np.float64)
    scale = wilder_atr(candles["high"].to_numpy(), candles["low"].to_numpy(), close, 14)
    assert frame.loc[40, "return_4"] == pytest.approx((close[44] - close[40]) / scale[40])
    changed = candles.copy()
    changed.loc[45, "close"] = float(changed.loc[45, "close"]) * 1.2
    changed.loc[45, "high"] = max(float(changed.loc[45, "high"]), float(changed.loc[45, "close"]))
    changed.loc[45, "low"] = min(float(changed.loc[45, "low"]), float(changed.loc[45, "close"]))
    rebuilt = build_study_frame(changed, feature_params, (4,), 0.5)
    assert rebuilt.loc[40, "return_4"] == pytest.approx(frame.loc[40, "return_4"])
    changed.loc[44, "close"] = float(candles.loc[44, "close"]) * 1.05
    changed.loc[44, "high"] = max(float(changed.loc[44, "high"]), float(changed.loc[44, "close"]))
    changed.loc[44, "low"] = min(float(changed.loc[44, "low"]), float(changed.loc[44, "close"]))
    moved = build_study_frame(changed, feature_params, (4,), 0.5)
    assert moved.loc[40, "return_4"] != pytest.approx(frame.loc[40, "return_4"])


def test_save_and_load_round_trip(tmp_path):
    frame = _frame(returns=np.linspace(-0.5, 0.8, 400), close_step=0.1, atr=40.0, close0=8_000.0)
    frame["signal"] = np.linspace(-1.0, 1.0, 400)
    params = PredictorParams(horizons=(4, 8), penalties=(1.0,), probability_scales=(1.0,), min_trades=5)
    model = fit_from_frame(frame, ("signal",), params, _costs(), symbol="BTCUSDT", timeframe="15m")
    path = model.save(tmp_path / "direction_predictor")
    text = (path / "direction_report.md").read_text(encoding="utf-8")
    assert "Horizon 4" in text and "Horizon 8" in text
    assert "precommitted at 1" in text
    loaded = DirectionPredictor.load(path)
    pd.testing.assert_frame_equal(forecast_frame(frame, model), forecast_frame(frame, loaded))
    assert list(forecast_frame(frame, loaded).columns) == list(FORECAST_COLUMNS)


def test_params_reject_a_missing_test_block():
    with pytest.raises(PredictorError):
        PredictorParams(train_fraction=0.8, validation_fraction=0.2).validate()
    with pytest.raises(PredictorError):
        PredictorParams(horizons=(8, 4)).validate()
    with pytest.raises(PredictorError):
        PredictorParams(hurdle=-1).validate()


def _costs() -> CostModel:
    return CostModel(spread_bps=1.0, commission_bps=4.0, slippage_bps=1.0, funding_rate=0.0)


def _mae_sample():
    rng = np.random.default_rng(0)
    count = 600
    signal = rng.normal(size=(count, 1))
    target = signal[:, 0].copy()
    train = np.arange(400)
    validation = np.arange(400, 520)
    test = np.arange(520, 600)
    target[validation] = 0.0
    signal[validation, 0] = 3.0
    return signal, target, train, validation, test


def _frame(*, returns: np.ndarray, close_step: float, atr: float = 1.0, close0: float = 10_000.0) -> pd.DataFrame:
    count = len(returns)
    close = close0 + np.arange(count) * close_step
    step = 900_000
    opens = 1_577_836_800_000 + np.arange(count) * step
    frame = pd.DataFrame(
        {
            "open_time_ms": opens,
            "available_at_ms": opens + step,
            "close": close,
            "atr": np.full(count, atr),
            "return_1": returns,
            "return_4": returns,
            "return_8": returns,
            "regime": "",
        }
    )
    return frame


def _book_from_gross(gross: np.ndarray, costs: CostModel) -> dict:
    moves = np.asarray(gross, dtype=np.float64)
    close = np.empty(moves.size + 1)
    close[0] = 10_000.0
    for index, move in enumerate(moves):
        close[index + 1] = close[index] * (1.0 + float(move))
    frame = pd.DataFrame(
        {
            "open_time_ms": np.arange(close.size) * 86_400_000,
            "available_at_ms": np.arange(1, close.size + 1) * 86_400_000,
            "close": close,
            "atr": np.full(close.size, 10_000.0),
        }
    )
    return validation_book(frame, np.arange(moves.size), np.full(close.size, 1.0), 1, 1.0, costs, 30)


def _market(count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = np.empty(count)
    price = 30_000.0
    for index in range(count):
        price *= math.exp(0.0002 + float(rng.normal(0.0, 0.001)))
        close[index] = price
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    step = 900_000
    opens = 1_577_836_800_000 + np.arange(count) * step
    return pd.DataFrame(
        {
            "open_time_ms": opens,
            "available_at_ms": opens + step,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(count, 20.0),
        }
    )
