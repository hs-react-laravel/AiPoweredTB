"""Return head, calibration, regime slices, and the comparison against return baselines."""

import math

import numpy as np
import pytest
import torch

from features.spec import FeatureParams
from ml.tcn_study import (
    choose_candidate,
    completed_return_forecast,
    default_grid,
    fit_std_scale,
    interval_coverage,
    render_comparison,
    run_comparison,
    save_comparison,
    train_mean_forecast,
)
from ml.temporal_cnn import ReturnCNN, TCNConfig, _probabilities_from_gaussian


def test_search_keeps_the_lower_validation_loss_and_the_earlier_tie():
    assert [name for name, _config in default_grid(TCNConfig())][0] == "baseline"
    for _name, config in default_grid(TCNConfig()):
        config.validate()
    chosen = choose_candidate(
        [
            {"order": 0, "name": "baseline", "best_validation_loss": 1.2},
            {"order": 1, "name": "later", "best_validation_loss": 1.2},
            {"order": 2, "name": "lower", "best_validation_loss": 0.9},
        ]
    )
    assert chosen["name"] == "lower"
    tie = choose_candidate(
        [
            {"order": 0, "name": "baseline", "best_validation_loss": 1.0},
            {"order": 1, "name": "later", "best_validation_loss": 1.0},
        ]
    )
    assert tie["name"] == "baseline"


def test_predictive_gaussian_respects_the_band_and_leaves_missing_rows():
    probabilities = _probabilities_from_gaussian(np.array([5.0, np.nan, -5.0]), np.array([0.2, 0.2, 0.2]), 0.5)
    assert probabilities[0, 2] > 0.99
    assert probabilities[2, 0] > 0.99
    assert np.isnan(probabilities[1]).all()
    assert probabilities[0].sum() == pytest.approx(1.0)


def test_interval_scale_matches_a_known_gaussian():
    rng = np.random.default_rng(0)
    actual = rng.normal(0.0, 2.0, 20_000)
    mean = np.zeros(20_000)
    std = np.full(20_000, 2.0)
    assert interval_coverage(actual, mean, std, 0.8) == pytest.approx(0.8, abs=0.02)
    assert fit_std_scale(actual, mean, np.full(20_000, 1.0)) == pytest.approx(2.0, rel=0.05)


def test_completed_return_uses_the_resolved_label_only():
    returns = np.arange(30, dtype=np.float64)
    train = np.array([10, 11, 12])
    test = np.array([20])
    forecast, width = completed_return_forecast(returns, train, test, horizon=4)
    assert forecast.tolist() == [16.0]
    assert width > 0
    changed = returns.copy()
    changed[20] = 999.0
    held, _width = completed_return_forecast(changed, train, test, horizon=4)
    assert held.tolist() == [16.0]
    changed[16] = 5.0
    moved, _width = completed_return_forecast(changed, train, test, horizon=4)
    assert moved.tolist() == [5.0]
    center, constant = train_mean_forecast(returns[:10], 3)
    assert center.tolist() == pytest.approx([4.5, 4.5, 4.5])
    assert constant[0] > 0


def test_return_head_does_not_read_future_inputs():
    torch.manual_seed(1)
    network = ReturnCNN(n_features=3, n_horizons=2, channels=4, kernel_size=2, dilations=(1, 2), dropout=0.2)
    network.eval()
    sequences = torch.randn(2, 3, 12)
    mutated = sequences.clone()
    mutated[:, :, 8:] = torch.randn(2, 3, 4)
    with torch.no_grad():
        original = network.forward_sequence(sequences)
        changed = network.forward_sequence(mutated)
    assert original.shape == (2, 12, 2, 2)
    assert torch.equal(original[:, :8], changed[:, :8])


def test_comparison_trains_both_heads_and_slices_regimes(tmp_path):
    candles = _market(700, seed=2)
    feature_params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    config = TCNConfig(
        sequence_length=8,
        channels=4,
        kernel_size=2,
        dilations=(1,),
        dropout=0.0,
        horizons=(1, 4),
        band=0.5,
        batch_size=64,
        max_epochs=1,
        patience=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        seed=7,
        device="cpu",
    )
    regimes = np.where(np.arange(len(candles)) % 2 == 0, "quiet", "uptrend")
    report, classifier, regression = run_comparison(
        candles,
        config,
        feature_params,
        symbol="BTCUSDT",
        timeframe="15m",
        search_epochs=1,
        search_stride=1,
        candidates=[("tiny", config)],
        regime_names=regimes,
        min_regime_rows=5,
    )
    assert report["selected"]["name"] == "tiny"
    assert report["reused_classifier"] is False
    assert report["search_protocol"] == {"epochs": 1, "stride": 1}
    names = [row["name"] for row in report["horizons"][0]["models"]]
    assert names == ["tcn_classification", "tcn_regression", "class_frequency", "train_mean", "completed_return"]
    classified = report["horizons"][0]["models"][0]["direction"]
    assert classified["log_loss"] > 0
    assert 0 <= classified["ece"] <= 1
    returns = report["horizons"][0]["models"][1]["returns"]
    assert returns["mae"] > 0
    assert 0 <= returns["coverage_80"] <= 1
    assert {row["regime"] for row in report["regimes"]} == {"quiet", "uptrend"}
    text = render_comparison(report)
    assert "completed_return" in text
    assert "quiet" in text

    path = save_comparison(tmp_path / "tcn", report, classifier, regression)
    assert (path / "comparison_report.md").is_file()
    assert (path / "return_checkpoint.pt").is_file()
    loaded = type(regression).load(path)
    original = regression.predict_distribution(candles)
    reloaded = loaded.predict_distribution(candles)
    for horizon in (1, 4):
        np.testing.assert_allclose(original[horizon], reloaded[horizon], equal_nan=True)
    probabilities = regression.predict_proba(candles)
    assert probabilities[1][-1].sum() == pytest.approx(1.0)

    mutated = candles.copy()
    end = len(mutated) - 1
    mutated.loc[end, "close"] = float(mutated.loc[end, "close"]) * 0.5
    mutated.loc[end, "low"] = min(float(mutated.loc[end, "low"]), float(mutated.loc[end, "close"]))
    changed = loaded.predict_distribution(mutated)
    for horizon in (1, 4):
        np.testing.assert_allclose(original[horizon][end - 1], changed[horizon][end - 1], equal_nan=True)
        assert classifier.temperature[horizon] > 0
        assert regression.std_scale[horizon] > 0


def _market(count: int, seed: int):
    import pandas as pd

    rng = np.random.default_rng(seed)
    close = np.empty(count)
    price = 30_000.0
    for index in range(count):
        block = (index // 40) % 3
        if block == 2:
            drift, shock = 0.0, 1e-5
        else:
            drift, shock = (0.004, -0.004)[block], 0.0004
        price *= math.exp(drift + float(rng.normal(0.0, shock)))
        close[index] = price
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.001, count))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.001, count))
    start = 1_577_750_400_000
    step = 900_000
    opens = start + np.arange(count) * step
    return pd.DataFrame(
        {
            "open_time_ms": opens,
            "available_at_ms": opens + step,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(10.0, 100.0, count),
        }
    )
