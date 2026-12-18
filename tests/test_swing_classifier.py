"""Next-swing labels, the transition mask, and the calibrated classifier."""

import math

import numpy as np
import pandas as pd
import pytest

from features.spec import FeatureParams
from ml.swing_classifier.calibrate import apply_temperature, fit_temperature, legal_mask
from ml.swing_classifier.evaluate import fit_transition_baseline, probability_skill
from ml.swing_classifier.predict import FEATURE_COLUMNS, PROBABILITY_COLUMNS
from ml.swing_classifier.train import (
    SwingError,
    SwingParams,
    _block_masks,
    assign_event_labels,
    point_in_time,
    recent_candles,
    train_swing_classifier,
)


def test_a_finished_horizon_without_a_named_swing_is_no_swing():
    next_type = np.array(["HH", "HH", "", "", "LL", "LL", "LL", "LL", "LL", "LL"], dtype=object)
    next_confirm = np.array([2, 2, 4, 4, 9, 9, 9, 9, 9, 9], dtype=np.int64)
    label, label_end = assign_event_labels(next_type, next_confirm, horizon=3, count=10)
    assert label[0] == "HH"
    assert label_end[0] == 2
    assert label[1] == "HH"
    assert label[2] == ""
    assert label[4] == "no_swing"
    assert label_end[4] == 7
    assert label[6] == "LL"
    assert label_end[6] == 9
    assert label[9] == ""


def test_the_mask_keeps_only_the_opposite_side():
    probabilities = np.array([[0.40, 0.10, 0.30, 0.10, 0.10]])
    masked = legal_mask(probabilities, np.array([1.0]))
    assert masked[0, 0] == 0.0
    assert masked[0, 2] == 0.0
    assert masked[0, [1, 3, 4]] == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert masked.sum(axis=1) == pytest.approx([1.0])
    after_low = legal_mask(probabilities, np.array([-1.0]))
    assert after_low[0, [1, 3]] == pytest.approx([0.0, 0.0])
    assert after_low.sum() == pytest.approx(1.0)


def test_transition_baseline_follows_the_last_relation_and_the_mask():
    relation = np.array(["HH", "HH", "HH"], dtype=object)
    direction = np.array([1.0, 1.0, 1.0])
    labels = np.array(["HL", "HL", "LL"], dtype=object)
    baseline = fit_transition_baseline(relation, direction, labels)
    proba = baseline.predict(np.array(["HH"], dtype=object), np.array([1.0]))
    assert proba[0, 0] == 0.0
    assert proba[0, 2] == 0.0
    assert proba[0, 1] == pytest.approx(2.5 / 4.5)
    assert proba[0, 3] == pytest.approx(1.5 / 4.5)
    assert proba[0, 4] == pytest.approx(0.5 / 4.5)
    assert probability_skill(0.4, 0.8) == pytest.approx(0.5)
    assert probability_skill(0.8, 0.4) < 0


def test_temperature_softens_overconfident_probabilities():
    probabilities = np.tile([0.9, 0.025, 0.025, 0.025, 0.025], (80, 1))
    actual = np.array([0, 1, 2, 3] * 20)
    temperature = fit_temperature(probabilities, actual)
    assert temperature > 1
    softened = apply_temperature(probabilities, temperature)
    assert softened[:, 0].mean() < 0.9
    assert softened.sum(axis=1) == pytest.approx(np.ones(80))


def test_purge_keeps_label_windows_inside_their_block():
    bar = np.arange(20, dtype=np.int64)
    label = np.array(["HH"] * 20, dtype=object)
    label_end = bar + 2
    masks = _block_masks(bar, label, label_end, train_end=14, cal_end=17, validation_fraction=0.25)
    assert np.flatnonzero(masks["purged_train"]).tolist() == [12, 13]
    assert int(label_end[masks["fit"]].max()) < int(bar[masks["validation"]].min())
    assert int(label_end[masks["calibration"]].max()) < 17
    assert masks["test"].sum() > 0


def test_a_later_candle_does_not_rewrite_an_earlier_swing_state():
    candles = _market(420, seed=1)
    params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    full = point_in_time(candles, params, "micro")
    prefix = point_in_time(candles.iloc[:300].reset_index(drop=True), params, "micro")
    columns = ["last_direction", "last_relation", "bars_since_swing", "ema_dist_z"]
    pd.testing.assert_frame_equal(full.loc[:250, columns], prefix.loc[:250, columns])
    assert "next_type" not in full.columns
    assert set(FEATURE_COLUMNS) <= set(full.columns)


def test_recent_candles_keeps_the_tail_window():
    frame = _market(500, seed=3)
    trimmed = recent_candles(frame, 2)
    latest = int(frame["open_time_ms"].max())
    start_ms = latest - 2 * 24 * 60 * 60 * 1000
    assert int(trimmed["open_time_ms"].min()) > start_ms
    assert int(trimmed["open_time_ms"].max()) == latest
    assert len(trimmed) < len(frame)


def test_classifier_trains_masks_transitions_and_reloads(tmp_path):
    candles = _market(1100, seed=2)
    feature_params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    params = SwingParams(
        scales=("micro",),
        coverage_quantile=0.6,
        train_fraction=0.60,
        calibration_fraction=0.20,
        n_estimators=30,
        learning_rate=0.1,
        num_leaves=15,
        min_child_samples=5,
        early_stopping_rounds=8,
    )
    classifier = train_swing_classifier(candles, feature_params, params, symbol="BTCUSDT", timeframe="15m")
    scale = classifier.report["scales"][0]
    assert scale["splits"]["fit"]["max_label_end"] < scale["splits"]["validation"]["first_bar"]
    assert scale["splits"]["calibration"]["max_label_end"] < scale["splits"]["test"]["first_bar"]
    assert "skill" in scale["test"]
    prediction = classifier.predict(candles)
    ready = prediction["swing"].astype(str) != ""
    assert ready.any()
    probabilities = prediction.loc[ready, list(PROBABILITY_COLUMNS)].to_numpy(dtype=float)
    assert probabilities.sum(axis=1) == pytest.approx(np.ones(int(ready.sum())))
    up = ready & (prediction["last_direction"] > 0)
    assert up.any()
    assert prediction.loc[up, ["p_HH", "p_LH"]].to_numpy(dtype=float) == pytest.approx(0.0)
    down = ready & (prediction["last_direction"] < 0)
    assert down.any()
    assert prediction.loc[down, ["p_HL", "p_LL"]].to_numpy(dtype=float) == pytest.approx(0.0)

    path = classifier.save(tmp_path / "swing")
    assert (path / "micro.txt").is_file()
    assert (path / "swing_report.md").is_file()
    reloaded = type(classifier).load(path).predict(candles)
    pd.testing.assert_frame_equal(prediction, reloaded)


def test_rejects_a_split_that_consumes_the_test_block():
    with pytest.raises(SwingError):
        SwingParams(train_fraction=0.8, calibration_fraction=0.2).validate()
    with pytest.raises(SwingError):
        SwingParams(scales=("weekly",)).validate()


def _market(count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = np.empty(count)
    price = 30_000.0
    for index in range(count):
        block = (index // 30) % 4
        if block == 3:
            drift, shock = 0.0, 0.0004
        else:
            drift, shock = (0.003, -0.003, 0.0015)[block], 0.0008
        price *= math.exp(drift + float(rng.normal(0.0, shock)))
        close[index] = price
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.002, count))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.002, count))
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
