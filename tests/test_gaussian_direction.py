"""ATR-scaled direction labels, Gaussian discriminants, and calibrated probabilities."""

import math

import numpy as np
import pandas as pd
import pytest

from features.indicators import atr as wilder_atr
from features.spec import FeatureParams, output_columns
from ml.gaussian_direction import (
    FEATURE_COLUMNS,
    DirectionError,
    DirectionParams,
    GaussianDirection,
    assemble_frame,
    class_probabilities,
    direction_labels,
    direction_metrics,
    expected_calibration_error,
    fit_discriminant,
    fit_temperature,
    probability_columns,
    split_samples,
    train_gaussian_direction,
)


def test_model_features_are_pipeline_columns():
    columns = set(output_columns(FeatureParams()))
    assert set(FEATURE_COLUMNS) <= columns
    assert "label_1" not in FEATURE_COLUMNS
    assert "return_1" not in FEATURE_COLUMNS


def test_atr_scaled_labels_mark_up_down_and_sideways():
    close = np.array([100.0, 101.0, 100.5, 99.0, 100.0])
    atr = np.full(5, 2.0)
    labels = direction_labels(close, atr, (1, 2), band=0.5)
    # (101-100)/2 = 0.5 sits on the up boundary. (100.5-101)/2 = -0.25 stays sideways.
    assert labels["return_1"].tolist()[:4] == pytest.approx([0.5, -0.25, -0.75, 0.5])
    assert labels["label_1"].tolist()[:4] == [1.0, 0.0, -1.0, 1.0]
    assert math.isnan(labels["label_1"].iloc[-1])
    assert labels["label_2"].tolist()[:3] == [0.0, -1.0, 0.0]
    assert math.isnan(labels["return_2"].iloc[-2])
    assert math.isnan(labels["return_2"].iloc[-1])

    flat = atr.copy()
    flat[0] = 0.0
    missing = direction_labels(close, flat, (1,), band=0.5)
    assert math.isnan(missing["label_1"].iloc[0])
    with pytest.raises(DirectionError):
        direction_labels(close, atr[:-1], (1,), band=0.5)


def test_forward_return_uses_wilder_atr_and_a_later_close_stops_at_its_horizon():
    candles = _market(80, seed=1)
    feature_params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    direction = DirectionParams(horizons=(1, 4, 8), band=0.5)
    frame = assemble_frame(candles, feature_params, direction)
    close = candles["close"].to_numpy(dtype=np.float64)
    scale = wilder_atr(
        candles["high"].to_numpy(dtype=np.float64),
        candles["low"].to_numpy(dtype=np.float64),
        close,
        feature_params.atr_length,
    )
    # Wilder ATR is missing until a full length has closed. Bar 20 is past that.
    expected = (close[21] - close[20]) / scale[20]
    assert frame.loc[20, "return_1"] == pytest.approx(expected)
    if expected >= direction.band:
        assert frame.loc[20, "label_1"] == 1
    elif expected <= -direction.band:
        assert frame.loc[20, "label_1"] == -1
    else:
        assert frame.loc[20, "label_1"] == 0
    assert np.isnan(frame["label_1"].iloc[-1])
    assert np.isnan(frame["return_8"].iloc[-8])
    assert np.isfinite(frame["return_8"].iloc[-9])

    mutated = candles.copy()
    last = len(mutated) - 1
    mutated.loc[last, "close"] = float(mutated.loc[last, "close"]) * 1.08
    mutated.loc[last, "high"] = max(float(mutated.loc[last, "high"]), float(mutated.loc[last, "close"]))
    changed = assemble_frame(mutated, feature_params, direction)
    pd.testing.assert_frame_equal(
        frame.loc[: last - 1, list(FEATURE_COLUMNS)],
        changed.loc[: last - 1, list(FEATURE_COLUMNS)],
    )
    assert frame.loc[last - 8, "return_8"] != pytest.approx(changed.loc[last - 8, "return_8"])
    assert frame.loc[last - 9, "return_8"] == pytest.approx(changed.loc[last - 9, "return_8"])
    assert frame.loc[last - 1, "return_1"] != pytest.approx(changed.loc[last - 1, "return_1"])
    assert frame.loc[last - 2, "return_1"] == pytest.approx(changed.loc[last - 2, "return_1"])


def test_discriminant_separates_three_directions():
    rng = np.random.default_rng(0)
    down = rng.normal(loc=[-2.0, 0.0], scale=0.35, size=(90, 2))
    sideways = rng.normal(loc=[0.0, 2.0], scale=0.35, size=(90, 2))
    up = rng.normal(loc=[2.0, 0.0], scale=0.35, size=(90, 2))
    features = np.vstack([down, sideways, up])
    labels = np.array([0] * 90 + [1] * 90 + [2] * 90)
    params = DirectionParams()
    for kind in ("gaussian", "lda", "qda"):
        fit = fit_discriminant(features, labels, kind, params)
        assert fit.priors.sum() == pytest.approx(1.0)
        probabilities = class_probabilities(features, fit)
        assert probabilities.sum(axis=1) == pytest.approx(np.ones(len(features)))
        assert (probabilities.argmax(axis=1) == labels).mean() > 0.9
        point = class_probabilities(np.array([[2.0, 0.0]]), fit)[0]
        assert int(point.argmax()) == 2
        assert point[2] > 0.5


def test_temperature_softens_overconfident_scores_and_ece_is_the_confidence_gap():
    logits = np.tile([5.0, 0.0, 0.0], (99, 1))
    actual = np.array([0, 1, 2] * 33)
    temperature = fit_temperature(logits, actual)
    assert temperature > 1
    softened = _softmax(logits / temperature)
    peaked = _softmax(logits)
    assert softened[:, 0].mean() < peaked[:, 0].mean()
    assert softened.sum(axis=1) == pytest.approx(np.ones(99))

    probabilities = np.tile([0.9, 0.05, 0.05], (99, 1))
    error, rows = expected_calibration_error(probabilities, actual)
    assert error == pytest.approx(abs(1.0 / 3.0 - 0.9))
    assert sum(row["rows"] for row in rows) == 99


def test_metrics_match_a_hand_count():
    actual = np.array([-1, -1, 0, 1])
    predicted = np.array([-1, 0, 0, 1])
    probabilities = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.4, 0.4, 0.2],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    scores = direction_metrics(actual, predicted, probabilities)
    true_probability = np.array([0.7, 0.4, 0.8, 0.7])
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(4), [0, 0, 1, 2]] = 1.0
    assert scores["log_loss"] == pytest.approx(-np.mean(np.log(true_probability)))
    assert scores["brier"] == pytest.approx(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    assert scores["balanced_accuracy"] == pytest.approx((0.5 + 1.0 + 1.0) / 3.0)
    assert scores["confusion"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert scores["per_class"]["down"]["support"] == 2


def test_purge_keeps_each_forward_label_inside_its_block():
    frame = _labeled_frame(120)
    params = DirectionParams(horizons=(4,), train_fraction=0.70, validation_fraction=0.15)
    parts = split_samples(frame, 4, params)
    assert parts.purged_train == 4
    assert parts.purged_validation == 4
    assert int(parts.train["bar_index"].iloc[-1]) + 4 < int(parts.validation["bar_index"].iloc[0])
    assert int(parts.validation["bar_index"].iloc[-1]) + 4 < int(parts.test["bar_index"].iloc[0])
    assert parts.train["open_time_ms"].is_monotonic_increasing
    assert parts.train["open_time_ms"].iloc[-1] < parts.validation["open_time_ms"].iloc[0]
    assert parts.validation["open_time_ms"].iloc[-1] < parts.test["open_time_ms"].iloc[0]


def test_classifier_calibrates_each_horizon_and_reloads(tmp_path):
    candles = _market(1000, seed=2)
    feature_params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    direction = DirectionParams(horizons=(1, 4, 8), band=0.5)
    model = train_gaussian_direction(candles, feature_params, direction, symbol="BTCUSDT", timeframe="15m")
    report = model.report
    assert [block["horizon"] for block in report["horizons"]] == [1, 4, 8]
    for block in report["horizons"]:
        assert set(block["models"]) == {"gaussian", "lda", "qda"}
        for kind in ("gaussian", "lda", "qda"):
            item = block["models"][kind]
            validation = item["validation"]
            test = item["test"]
            assert item["temperature"] > 0
            assert validation["log_loss"] <= validation["log_loss_before"] + 1e-8
            assert test["log_loss"] > 0
            assert test["brier"] >= 0
            assert 0 <= test["balanced_accuracy"] <= 1
            assert 0 <= test["ece"] <= 1
            assert 0 <= test["ece_before"] <= 1
        assert "reliability" in block["models"]["gaussian"]["test"]
        assert sum(row["rows"] for row in block["models"]["gaussian"]["test"]["reliability"]) == block["models"]["gaussian"]["test"]["rows"]

    probabilities = model.predict_proba(candles)
    assert list(probabilities) == [1, 4, 8]
    assert np.isnan(probabilities[1][0]).all()
    for horizon in (1, 4, 8):
        assert probabilities[horizon].shape == (len(candles), 3)
        assert np.isfinite(probabilities[horizon][-1]).all()
        assert probabilities[horizon][-1].sum() == pytest.approx(1.0)
    lda = model.predict_proba(candles, kind="lda")
    qda = model.predict_proba(candles, kind="qda")
    assert np.isfinite(lda[8][-1]).all()
    assert qda[4][-1].sum() == pytest.approx(1.0)
    with pytest.raises(DirectionError):
        model.predict_proba(candles, kind="tree")

    prediction = model.predict(candles)
    assert list(prediction.columns) == probability_columns((1, 4, 8))
    last = prediction.iloc[-1]
    chosen = int(np.argmax([last["p_down_1"], last["p_sideways_1"], last["p_up_1"]]))
    assert last["direction_1"] == (-1.0, 0.0, 1.0)[chosen]
    assert last["direction_name_1"] == ("down", "sideways", "up")[chosen]
    assert prediction["direction_name_1"].iloc[0] == ""
    assert np.isnan(prediction["direction_8"].iloc[0])

    mutated = candles.copy()
    end = len(mutated) - 1
    mutated.loc[end, "close"] = float(mutated.loc[end, "close"]) * 1.08
    mutated.loc[end, "high"] = max(float(mutated.loc[end, "high"]), float(mutated.loc[end, "close"]))
    changed = model.predict_proba(mutated)
    for horizon in (1, 4, 8):
        np.testing.assert_allclose(probabilities[horizon][end - 1], changed[horizon][end - 1], rtol=0.0, atol=0.0)

    path = model.save(tmp_path / "direction")
    assert (path / "direction.json").is_file()
    assert (path / "direction_report.md").is_file()
    text = (path / "direction_report.md").read_text(encoding="utf-8")
    assert "Horizon 1" in text and "Horizon 4" in text and "Horizon 8" in text
    loaded = GaussianDirection.load(path)
    reloaded = loaded.predict(candles)
    pd.testing.assert_frame_equal(prediction, reloaded)


def test_rejects_a_split_that_consumes_the_test_block():
    with pytest.raises(DirectionError):
        DirectionParams(horizons=(8, 1, 4)).validate()
    with pytest.raises(DirectionError):
        DirectionParams(horizons=(1, 1, 4)).validate()
    with pytest.raises(DirectionError):
        DirectionParams(band=0).validate()
    with pytest.raises(DirectionError):
        DirectionParams(train_fraction=0.8, validation_fraction=0.2).validate()
    with pytest.raises(DirectionError):
        DirectionParams(gaussian_lambda=1.5).validate()
    restored = DirectionParams.from_dict(DirectionParams().to_dict())
    assert restored == DirectionParams()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _labeled_frame(count: int) -> pd.DataFrame:
    data = {name: np.linspace(0.1, 1.0, count) for name in FEATURE_COLUMNS}
    data.update(
        {
            "bar_index": np.arange(count, dtype=np.int64),
            "open_time_ms": np.arange(count, dtype=np.int64) * 900_000,
            "label_4": np.array([-1, 0, 1] * count)[:count],
            "return_4": np.linspace(-1.0, 1.0, count),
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
