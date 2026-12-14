"""Causal windows, dilated convolutions, and a seeded training run."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from features.spec import FeatureParams, output_columns
from ml.gaussian_direction import FEATURE_COLUMNS
from ml.tcn_dataset import (
    TCNError,
    encode_labels,
    finite_windows,
    fit_scale,
    gather_windows,
    sequence_ends,
    split_ends,
    supervised_sequences,
)
from ml.temporal_cnn import (
    DEFAULT_CONFIG,
    CausalConv1d,
    EarlyStop,
    TCNConfig,
    TemporalCNN,
    receptive_field_width,
    train_temporal_cnn,
)


def test_model_features_are_pipeline_columns():
    assert set(FEATURE_COLUMNS) <= set(output_columns(FeatureParams()))


def test_window_ends_on_the_current_bar_and_ignores_later_rows():
    features = np.arange(20, dtype=np.float64).reshape(10, 2)
    labels = np.zeros((10, 2))
    labels[:, 0] = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1, np.nan])
    labels[:, 1] = np.array([1, 1, 0, 0, -1, -1, 1, np.nan, 0, 0])
    features[4, 0] = np.nan
    ends = sequence_ends(features, labels, 3)
    # Bar 4 is missing a feature, so every window that includes it is out.
    # Bar 7 is missing the second horizon. Bar 9 is missing the first.
    assert 2 in ends
    assert 4 not in ends and 5 not in ends and 6 not in ends
    assert 7 not in ends and 9 not in ends
    assert 3 in ends
    window = gather_windows(features, np.array([3]), 3)
    assert window.shape == (1, 2, 3)
    # Rows 1, 2, 3. Column 0 is 2, 4, 6 and column 1 is 3, 5, 7.
    assert window[0, 0].tolist() == pytest.approx([2.0, 4.0, 6.0])
    assert window[0, 1].tolist() == pytest.approx([3.0, 5.0, 7.0])

    mutated = features.copy()
    mutated[4:] = 99.0
    same = gather_windows(mutated, np.array([3]), 3)
    np.testing.assert_array_equal(window, same)
    assert finite_windows(features, 3).tolist() == [t for t in range(2, 10) if t not in (4, 5, 6)]


def test_scale_stops_at_the_training_row():
    features = np.arange(20, dtype=np.float64).reshape(10, 2)
    scale = fit_scale(features, last_row=6)
    mutated = features.copy()
    mutated[7:] += 100.0
    changed = fit_scale(mutated, last_row=6)
    np.testing.assert_array_equal(scale.center, changed.center)
    np.testing.assert_array_equal(scale.scale, changed.scale)
    np.testing.assert_allclose(scale.center, features[:7].mean(axis=0))
    flat = np.ones((6, 1))
    assert fit_scale(flat, last_row=5).scale[0] == 1.0


def test_purge_keeps_each_forward_label_inside_its_block():
    train, validation, test, purged_train, purged_validation = split_ends(
        np.arange(120),
        embargo=4,
        train_fraction=0.7,
        validation_fraction=0.15,
    )
    assert purged_train == 4
    assert purged_validation == 4
    assert int(train[-1]) + 4 < int(validation[0])
    assert int(validation[-1]) + 4 < int(test[0])
    assert train[-1] < validation[0] < test[0]


def test_a_later_close_changes_only_windows_that_include_it():
    candles = _market(500, seed=1)
    feature_params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    original = supervised_sequences(candles, feature_params, (1, 4), 0.5, length=4)
    mutated = candles.copy()
    last = len(mutated) - 1
    mutated.loc[last, "close"] = float(mutated.loc[last, "close"]) * 0.5
    mutated.loc[last, "low"] = min(float(mutated.loc[last, "low"]), float(mutated.loc[last, "close"]))
    changed = supervised_sequences(mutated, feature_params, (1, 4), 0.5, length=4)
    np.testing.assert_allclose(original.features[:last], changed.features[:last], equal_nan=True)
    earlier = original.ends[original.ends < last]
    assert earlier.size > 0
    stop = int(earlier[-1])
    left = gather_windows(original.features, np.array([stop]), 4)
    right = gather_windows(changed.features, np.array([stop]), 4)
    np.testing.assert_array_equal(left, right)
    np.testing.assert_allclose(original.labels[last - 2], changed.labels[last - 2], equal_nan=True)


def test_causal_convolution_does_not_read_future_inputs():
    layer = CausalConv1d(1, 1, kernel_size=3, dilation=1)
    with torch.no_grad():
        layer.conv.weight.fill_(1.0)
        layer.conv.bias.zero_()
    impulse = torch.zeros(1, 1, 6)
    impulse[0, 0, 4] = 1.0
    output = layer(impulse)
    assert output.shape[-1] == 6
    assert torch.equal(output[0, 0, :4], torch.zeros(4))
    assert float(output[0, 0, 4].detach()) == pytest.approx(1.0)

    torch.manual_seed(1)
    network = TemporalCNN(
        n_features=3,
        n_horizons=2,
        n_classes=3,
        channels=4,
        kernel_size=2,
        dilations=(1, 2),
        dropout=0.2,
    )
    network.eval()
    sequences = torch.randn(2, 3, 12)
    mutated = sequences.clone()
    mutated[:, :, 8:] = torch.randn(2, 3, 4)
    with torch.no_grad():
        original = network.forward_sequence(sequences)
        changed = network.forward_sequence(mutated)
    assert original.shape == (2, 12, 2, 3)
    assert torch.equal(original[:, :8], changed[:, :8])
    assert receptive_field_width(2, (1, 2)) == 7
    assert receptive_field_width(3, (1, 2, 4, 8)) == 61


def test_early_stopping_keeps_the_best_epoch():
    stopper = EarlyStop(patience=2, min_delta=0.0)
    assert stopper.update(1, 1.0) == (True, False)
    assert stopper.update(2, 1.0) == (False, False)
    assert stopper.update(3, 0.5) == (True, False)
    assert stopper.best_epoch == 3
    assert stopper.update(4, 0.5) == (False, False)
    assert stopper.update(5, 0.6) == (False, True)
    assert stopper.best == pytest.approx(0.5)
    with pytest.raises(TCNError):
        stopper.update(6, math.nan)


def test_training_config_matches_the_committed_file():
    loaded = TCNConfig.from_json(DEFAULT_CONFIG)
    assert loaded == TCNConfig()
    assert loaded.horizons == (1, 4, 8)
    assert loaded.sequence_length >= receptive_field_width(loaded.kernel_size, loaded.dilations)
    assert TCNConfig.from_dict(loaded.to_dict()) == loaded
    with pytest.raises(TCNError):
        TCNConfig(sequence_length=8, kernel_size=3, dilations=(1, 2, 4, 8)).validate()
    with pytest.raises(TCNError):
        TCNConfig(dilations=(4, 1)).validate()
    with pytest.raises(TCNError):
        TCNConfig.from_dict({**TCNConfig().to_dict(), "momentum": 0.9})


def test_same_seed_replays_the_checkpoint_and_ignores_a_later_close(tmp_path):
    candles = _market(700, seed=2)
    feature_params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    config = TCNConfig(
        sequence_length=8,
        channels=8,
        kernel_size=2,
        dilations=(1,),
        dropout=0.1,
        horizons=(1, 4),
        band=0.5,
        batch_size=64,
        max_epochs=1,
        patience=3,
        learning_rate=1e-3,
        weight_decay=0.0,
        seed=7,
        device="cpu",
    )
    first = train_temporal_cnn(candles, config, feature_params, symbol="BTCUSDT", timeframe="15m")
    second = train_temporal_cnn(candles, config, feature_params, symbol="BTCUSDT", timeframe="15m")
    for key, value in first.network.state_dict().items():
        assert torch.equal(value, second.network.state_dict()[key])
    assert first.best_epoch == 1
    assert first.report["training"]["stopped_early"] is False
    assert first.report["training"]["seed"] == 7
    for block in first.report["test"]:
        metrics = block["metrics"]
        assert metrics["log_loss"] > 0
        assert metrics["brier"] >= 0
        assert 0 <= metrics["balanced_accuracy"] <= 1

    probabilities = first.predict_proba(candles)
    assert list(probabilities) == [1, 4]
    assert np.isnan(probabilities[1][0]).all()
    assert np.isfinite(probabilities[1][-1]).all()
    assert probabilities[4][-1].sum() == pytest.approx(1.0)
    prediction = first.predict(candles)
    last = prediction.iloc[-1]
    chosen = int(np.argmax([last["p_down_1"], last["p_sideways_1"], last["p_up_1"]]))
    assert last["direction_1"] == (-1.0, 0.0, 1.0)[chosen]
    assert last["direction_name_1"] == ("down", "sideways", "up")[chosen]

    path = first.save(tmp_path / "tcn")
    assert (path / "checkpoint.pt").is_file()
    assert (path / "tcn_config.json").is_file()
    assert (path / "tcn_report.md").is_file()
    loaded = type(first).load(path)
    reloaded = loaded.predict_proba(candles)
    for horizon in (1, 4):
        np.testing.assert_allclose(probabilities[horizon], reloaded[horizon], equal_nan=True)

    mutated = candles.copy()
    end = len(mutated) - 1
    mutated.loc[end, "close"] = float(mutated.loc[end, "close"]) * 0.5
    mutated.loc[end, "low"] = min(float(mutated.loc[end, "low"]), float(mutated.loc[end, "close"]))
    changed = loaded.predict_proba(mutated)
    for horizon in (1, 4):
        np.testing.assert_allclose(probabilities[horizon][end - 1], changed[horizon][end - 1], equal_nan=True)

    encoded = encode_labels(np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0]]))
    assert encoded.tolist() == [[0, 1], [2, 1], [1, 0]]


def _market(count: int, seed: int) -> pd.DataFrame:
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
