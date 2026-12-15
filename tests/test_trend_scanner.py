"""Volatility-scaled trend labels, purged splits, and the boosted scanner."""

import math

import numpy as np
import pandas as pd
import pytest

from features.spec import FeatureParams, output_columns
from ml.trend_scanner import (
    FEATURE_COLUMNS,
    STRUCTURE_COLUMNS,
    TrendScanError,
    TrendScanParams,
    apply_temperature,
    class_frequency_baseline,
    classification_metrics,
    ema_trend,
    expected_calibration_error,
    fit_temperature,
    persistence_labels,
    ribbon_trend,
    split_samples,
    train_trend_scanner,
    trend_labels,
)
from ml.trend_scanner import assemble_frame


def test_model_features_are_pipeline_columns_plus_structure():
    columns = set(output_columns(FeatureParams()))
    assert set(FEATURE_COLUMNS) - set(STRUCTURE_COLUMNS) <= columns
    assert set(STRUCTURE_COLUMNS) <= set(FEATURE_COLUMNS)
    assert "leap_d" in FEATURE_COLUMNS
    assert "leap_d_z" not in FEATURE_COLUMNS


def test_scaled_return_picks_the_strongest_horizon_and_the_short_tie():
    close = np.array([100.0, 100.0 * math.exp(0.02), 101.0, 102.0, 100.0 * math.exp(0.04)])
    vol = np.full(5, 0.01)
    labels = trend_labels(close, vol, (4, 1), z_min=1.0)
    # |z_1| = 0.02 / 0.01 and |z_4| = 0.04 / (0.01 * 2), so the tie keeps the short horizon.
    assert labels.loc[0, "horizon"] == 1
    assert labels.loc[0, "strength"] == pytest.approx(2.0)
    assert labels.loc[0, "label"] == 1

    rising = np.array([100.0, 101.0, 102.0, 130.0])
    scanned = trend_labels(rising, np.full(4, 0.01), (1, 3), z_min=1.0)
    long_score = math.log(1.3) / (0.01 * math.sqrt(3))
    assert scanned.loc[0, "horizon"] == 3
    assert scanned.loc[0, "strength"] == pytest.approx(long_score)
    assert scanned.loc[0, "label"] == 1
    assert scanned.loc[1, "label"] != scanned.loc[1, "label"]

    quiet = np.array([100.0, 100.1, 100.0, 100.05, 99.95])
    flat = trend_labels(quiet, np.full(5, 0.02), (1, 2), z_min=1.0)
    assert flat.loc[0, "label"] == 0
    assert abs(flat.loc[0, "strength"]) < 1

    down = np.array([100.0, 99.0, 98.0, 90.0, 80.0])
    bear = trend_labels(down, np.full(5, 0.01), (1, 4), z_min=1.0)
    assert bear.loc[0, "label"] == -1
    assert bear.loc[0, "strength"] < 0


def test_persistence_uses_the_completed_move_and_frequency_repeats_the_mode():
    close = np.array([100.0, 110.0, 120.0, 130.0, 140.0])
    vol = np.full(5, 0.01)
    persisted = persistence_labels(close, vol, (4, 1), z_min=1.0)
    # The full rise beats the last step, so the longer completed window is the persistent trend.
    assert persisted.loc[4, "horizon"] == 4
    assert persisted.loc[4, "strength"] == pytest.approx(math.log(1.4) / 0.02)
    assert persisted.loc[4, "label"] == 1
    assert math.isnan(persisted.loc[3, "label"])
    changed = close.copy()
    changed[4] = 100.0
    untouched = persistence_labels(changed, vol, (4, 1), z_min=1.0)
    assert math.isnan(untouched.loc[3, "label"])
    assert class_frequency_baseline(np.array([-1, -1, 0, 1]), 3).tolist() == [-1, -1, -1]


def test_rules_use_an_atr_band_and_stack_depth():
    ema = ema_trend(np.array([1.0, 0.2, -0.2, -1.0, np.nan]), 0.5)
    assert ema[:4].tolist() == [1.0, 0.0, 0.0, -1.0]
    assert math.isnan(ema[4])
    assert ribbon_trend(np.array([12.0, 8.0, 3.0, -8.0, -12.0]), 8).tolist() == [1, 1, 0, -1, -1]
    assert ribbon_trend(np.array([12.0, 8.0, -12.0]), 12).tolist() == [1, 0, -1]


def test_classification_scores_match_a_hand_count():
    actual = np.array([-1, -1, 0, 1])
    predicted = np.array([-1, 0, 0, 1])
    scores = classification_metrics(actual, predicted)
    assert scores["accuracy"] == pytest.approx(0.75)
    assert scores["balanced_accuracy"] == pytest.approx((0.5 + 1.0 + 1.0) / 3.0)
    assert scores["macro_f1"] == pytest.approx((2.0 / 3.0 + 2.0 / 3.0 + 1.0) / 3.0)
    assert scores["directional_precision"] == pytest.approx(1.0)
    assert scores["directional_recall"] == pytest.approx(2.0 / 3.0)
    assert scores["confusion"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert scores["per_class"]["bearish"]["support"] == 2


def test_temperature_softens_overconfident_probabilities():
    probabilities = np.tile([0.9, 0.05, 0.05], (99, 1))
    actual = np.array([0, 1, 2] * 33)
    temperature = fit_temperature(probabilities, actual)
    assert temperature > 1
    softened = apply_temperature(probabilities, temperature)
    assert softened[:, 0].mean() < 0.9
    assert softened.sum(axis=1) == pytest.approx(np.ones(99))
    error, rows = expected_calibration_error(probabilities, actual)
    assert 0 <= error <= 1
    assert sum(row["rows"] for row in rows) == 99


def test_purge_keeps_forward_labels_inside_their_block():
    frame = _labeled_frame(120)
    params = TrendScanParams(
        horizons=(4, 5),
        train_fraction=0.70,
        calibration_fraction=0.15,
        min_child_samples=5,
    )
    parts = split_samples(frame, params)
    embargo = 5
    assert int(parts.train["bar_index"].iloc[-1]) + embargo < int(parts.calibration["bar_index"].iloc[0])
    assert int(parts.calibration["bar_index"].iloc[-1]) + embargo < int(parts.test["bar_index"].iloc[0])
    assert parts.purged_train > 0
    assert parts.purged_calibration > 0
    assert parts.train["open_time_ms"].is_monotonic_increasing
    assert parts.train["open_time_ms"].iloc[-1] < parts.calibration["open_time_ms"].iloc[0]
    assert parts.calibration["open_time_ms"].iloc[-1] < parts.test["open_time_ms"].iloc[0]


def test_a_later_close_changes_the_label_and_leaves_earlier_features():
    candles = _market(700, seed=3)
    feature_params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    scan = TrendScanParams(horizons=(4, 8), z_min=1.0, min_child_samples=5)
    original = assemble_frame(candles, feature_params, scan)
    mutated = candles.copy()
    last = len(mutated) - 1
    mutated.loc[last, "close"] = float(mutated.loc[last, "close"]) * 1.08
    mutated.loc[last, "high"] = max(float(mutated.loc[last, "high"]), float(mutated.loc[last, "close"]))
    changed = assemble_frame(mutated, feature_params, scan)
    earlier = last - 8 - 1
    pd.testing.assert_frame_equal(
        original.loc[:earlier, list(FEATURE_COLUMNS)],
        changed.loc[:earlier, list(FEATURE_COLUMNS)],
    )
    assert original.loc[earlier, "strength_target"] == pytest.approx(changed.loc[earlier, "strength_target"])
    assert original.loc[last - 8, "strength_target"] != pytest.approx(changed.loc[last - 8, "strength_target"])


def test_scanner_trains_calibrates_and_reloads(tmp_path):
    candles = _market(1100, seed=2)
    feature_params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    scan = TrendScanParams(
        horizons=(4, 8),
        z_min=0.5,
        train_fraction=0.60,
        calibration_fraction=0.20,
        n_estimators=40,
        learning_rate=0.1,
        num_leaves=15,
        min_child_samples=5,
        early_stopping_rounds=8,
    )
    scanner = train_trend_scanner(candles, feature_params, scan, symbol="BTCUSDT", timeframe="15m")
    report = scanner.report
    assert report["test"]["model"]["balanced_accuracy"] >= 0
    assert 0 <= report["calibration"]["ece_after"] <= 1
    assert report["calibration"]["temperature"] > 0
    assert set(report["test"]["baselines"]) == {
        "ema",
        "ribbon_depth",
        "ribbon_full",
        "class_frequency",
        "trend_persistence",
    }
    assert 0 <= report["gate"]["ece"] <= 1
    assert report["gate"]["macro_f1"] == pytest.approx(report["test"]["model"]["macro_f1"])
    prediction = scanner.predict(candles)
    ready = prediction["trend"].notna()
    assert ready.any()
    probabilities = prediction.loc[ready, ["p_bearish", "p_neutral", "p_bullish"]].to_numpy()
    assert probabilities.sum(axis=1) == pytest.approx(np.ones(ready.sum()))
    assert set(prediction.loc[ready, "trend"].unique()) <= {-1.0, 0.0, 1.0}
    assert set(prediction.loc[ready, "horizon"].unique()) <= set(scan.horizons)
    assert prediction.loc[ready, "persistence"].between(0.0, 1.0).all()
    assert pd.notna(prediction["trend"].iloc[-1])

    path = scanner.save(tmp_path / "scanner")
    assert (path / "classifier.txt").is_file()
    assert (path / "calibration_report.md").is_file()
    assert "pearson" in report["strength"]
    loaded = type(scanner).load(path)
    reloaded = loaded.predict(candles)
    pd.testing.assert_frame_equal(prediction, reloaded)


def test_rejects_a_split_that_consumes_the_test_block():
    with pytest.raises(TrendScanError):
        TrendScanParams(horizons=(8, 4)).validate()
    with pytest.raises(TrendScanError):
        TrendScanParams(train_fraction=0.8, calibration_fraction=0.2).validate()


def _labeled_frame(count: int) -> pd.DataFrame:
    data = {name: np.linspace(0.1, 1.0, count) for name in FEATURE_COLUMNS}
    data.update(
        {
            "bar_index": np.arange(count, dtype=np.int64),
            "open_time_ms": np.arange(count, dtype=np.int64) * 900_000,
            "label": np.array([-1, 0, 1] * count)[:count],
            "strength_target": np.linspace(-1.0, 1.0, count),
        }
    )
    return pd.DataFrame(data)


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
