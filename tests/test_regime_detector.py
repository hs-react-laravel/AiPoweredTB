"""Gaussian regime HMMs, filtered probabilities, and the supervised comparison."""

import numpy as np
import pandas as pd
import pytest

from ml.regime_detector import (
    CHART_REGIMES,
    OBSERVATION_COLUMNS,
    RegimeParams,
    _interpret_names,
    _stationary,
    build_observations,
    evaluate_swing_lift,
    filtered_probabilities,
    fit_regimes,
    parameter_count,
    render_report,
    rule_labels,
    train_regime_detector,
    transition_diagnostics,
)


def test_parameter_count_matches_a_full_covariance_hmm():
    assert parameter_count(3, 4) == 2 + 6 + 12 + 30
    assert parameter_count(4, 4) == 3 + 12 + 16 + 40


def test_rule_labels_use_the_supplied_training_thresholds():
    trend = np.array([-2.0, -0.2, 0.1, 2.0, 0.0])
    vol = np.array([0.01, 0.01, 0.05, 0.01, 0.02])
    labels = rule_labels(trend, vol, trend_low=-0.5, trend_high=0.5, vol_cut=0.04)
    assert labels.tolist() == ["downtrend", "range", "volatile", "uptrend", "range"]
    missing = rule_labels(np.array([np.nan, 1.0]), np.array([0.1, np.nan]), trend_low=0, trend_high=0.5, vol_cut=1)
    assert missing.tolist() == ["", ""]


def test_filtered_probabilities_ignore_future_observations():
    means = np.array([[0.0, 0.0], [4.0, 4.0]])
    covars = np.stack([np.eye(2), np.eye(2)])
    transmat = np.array([[0.9, 0.1], [0.1, 0.9]])
    startprob = np.array([0.6, 0.4])
    observations = np.vstack([np.zeros((25, 2)), np.full((25, 2), 4.0)])
    full, full_loglik = filtered_probabilities(observations, means, covars, transmat, startprob)
    prefix, prefix_loglik = filtered_probabilities(observations[:30], means, covars, transmat, startprob)
    assert full.shape == (50, 2)
    assert np.allclose(full.sum(axis=1), 1.0)
    assert np.allclose(full[:30], prefix)
    assert np.isfinite(full_loglik) and np.isfinite(prefix_loglik)
    assert np.argmax(full[10]) == 0
    assert np.argmax(full[40]) == 1


def test_transition_diagnostics_read_the_diagonal_as_persistence():
    transmat = np.array([[0.8, 0.2], [0.25, 0.75]])
    path = np.array([0, 0, 0, 1, 1, 0])
    diagnostics = transition_diagnostics(path, transmat)
    assert diagnostics["persistence"].tolist() == [0.8, 0.75]
    assert diagnostics["expected_duration_bars"][0] == pytest.approx(5.0)
    assert diagnostics["empirical_mean_duration_bars"][0] == pytest.approx(2.0)
    assert diagnostics["empirical_transition"][0, 0] == pytest.approx(2.0 / 3.0)
    assert np.allclose(diagnostics["stationary"].sum(), 1.0)


def test_four_states_take_the_chart_regime_names():
    profiles = [
        {"log_return": 1.0e-4, "realized_vol": 0.003, "trend_strength": 1.2, "volume_behavior": 0.0},
        {"log_return": -1.0e-4, "realized_vol": 0.003, "trend_strength": -1.1, "volume_behavior": 0.0},
        {"log_return": 0.0, "realized_vol": 0.001, "trend_strength": 0.05, "volume_behavior": 0.0},
        {"log_return": 0.0, "realized_vol": 0.008, "trend_strength": -0.02, "volume_behavior": 0.0},
    ]
    assert _interpret_names(profiles) == list(CHART_REGIMES)


def test_filtered_regime_probabilities_can_improve_the_next_swing_forecast():
    count = 240
    direction = np.array(["up" if index % 80 < 40 else "down" for index in range(count)], dtype=object)
    features = np.zeros((count, 2))
    probabilities = np.column_stack(
        [
            np.where(direction == "up", 0.92, 0.08),
            np.where(direction == "up", 0.08, 0.92),
        ]
    )
    horizon = np.full(count, 8, dtype=np.float64)
    test_start = 180
    study = evaluate_swing_lift(
        features,
        probabilities,
        direction,
        horizon,
        test_start,
        RegimeParams(n_estimators=40, min_child_samples=5, early_stopping_rounds=8, num_leaves=7),
    )
    assert study["purged_rows"] == 8
    assert study["train_rows"] == 180 - 8
    assert study["test_rows"] == 60
    assert study["improves"]
    assert study["regime_logloss"] < study["baseline_logloss"]


def test_state_names_follow_volatility_and_the_sign_of_drift():
    profiles = [
        {"log_return": 2.3e-5, "realized_vol": 0.0028, "trend_strength": 0.044, "volume_behavior": -0.2},
        {"log_return": 1.6e-5, "realized_vol": 0.0013, "trend_strength": 0.050, "volume_behavior": -0.2},
        {"log_return": -1.2e-5, "realized_vol": 0.0063, "trend_strength": -0.018, "volume_behavior": -0.2},
    ]
    assert _interpret_names(profiles) == ["uptrend", "quiet", "selloff"]


def test_stationary_distribution_is_not_forced_to_be_uniform():
    transmat = np.array([[0.9, 0.1], [0.2, 0.8]])
    stationary = _stationary(transmat)
    assert stationary.sum() == pytest.approx(1.0)
    assert stationary[0] == pytest.approx(2.0 / 3.0)
    assert stationary[1] == pytest.approx(1.0 / 3.0)


def test_observations_do_not_change_when_later_bars_arrive():
    early = _candles(160)
    later = _candles(200)
    first = build_observations(early)
    extended = build_observations(later)
    shared = first.merge(extended, on="open_time_ms", suffixes=("_early", "_later"))
    for column in OBSERVATION_COLUMNS:
        early_values = shared[f"{column}_early"].to_numpy(dtype=np.float64)
        later_values = shared[f"{column}_later"].to_numpy(dtype=np.float64)
        known = np.isfinite(early_values)
        assert known.any()
        assert np.allclose(early_values[known], later_values[known])


def test_hmm_recovers_persistent_regimes_and_compares_them_with_the_classifier():
    frame = _persistent_regimes()
    params = RegimeParams(
        n_restarts=2,
        n_iter=25,
        n_estimators=40,
        min_child_samples=5,
        early_stopping_rounds=10,
        num_leaves=7,
    )
    detector = fit_regimes(frame, params)
    assert {model.states for model in detector.models} == {3, 4}
    three = next(model for model in detector.models if model.states == 3)
    assert min(np.diag(three.transmat)) > 0.7
    three_report = next(item for item in detector.report["models"] if item["states"] == 3)
    assert three_report["comparison"]["agreement_vs_rule"] > 0.7
    assert 0.0 <= detector.report["classifier"]["test_accuracy"] <= 1.0
    scored = detector.predict(_candles_from_observations(frame))
    ready = scored["regime"].astype(str) != ""
    assert ready.any()
    probabilities = scored.loc[ready, [f"p_state_{index}" for index in range(detector.selected_states)]].to_numpy()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert detector.selected_model().bic == min(model.bic for model in detector.models)
    assert "selloff" in render_report(detector.report) or "quiet" in render_report(detector.report)


def test_training_records_a_filtered_filter_and_leaves_the_hsmm_for_later():
    params = RegimeParams(
        states=(4,),
        n_restarts=1,
        n_iter=12,
        n_estimators=20,
        min_child_samples=5,
        early_stopping_rounds=5,
        num_leaves=7,
    )
    detector = train_regime_detector(_candles(420), regime_params=params)
    assert detector.report["inference"] == "filtered"
    assert detector.report["later_experiment"]["name"] == "hidden_semi_markov"
    assert detector.report["later_experiment"]["status"] == "later"
    assert set(detector.selected_model().names) == set(CHART_REGIMES)
    text = render_report(detector.report)
    assert "forward filter" in text
    assert "hidden semi-Markov" in text
    assert "Swing forecast" in text
    scored = detector.predict(_candles(80))
    ready = scored["regime"].astype(str) != ""
    if ready.any():
        probabilities = scored.loc[ready, [f"p_state_{index}" for index in range(4)]].to_numpy()
        assert np.allclose(probabilities.sum(axis=1), 1.0)


def _persistent_regimes() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    specs = (
        np.array([-0.03, 0.04, -2.5, 0.6]),
        np.array([0.0, 0.01, 0.0, -0.1]),
        np.array([0.03, 0.012, 2.5, 0.2]),
    )
    noise = np.array([0.003, 0.001, 0.15, 0.04])
    blocks = []
    for _ in range(8):
        for spec in specs:
            blocks.append(spec + rng.normal(0.0, 1.0, size=(40, 4)) * noise)
    values = np.vstack(blocks)
    return pd.DataFrame(
        {
            "open_time_ms": np.arange(values.shape[0], dtype=np.int64) * 15 * 60 * 1000,
            "log_return": values[:, 0],
            "realized_vol": values[:, 1],
            "trend_strength": values[:, 2],
            "volume_behavior": values[:, 3],
        }
    )


def _candles_from_observations(frame: pd.DataFrame) -> pd.DataFrame:
    """A rising price path is only used when predict rebuilds observations; the fit test does not call it for scoring."""

    return _candles(len(frame))


def _candles(count: int) -> pd.DataFrame:
    step = 15 * 60 * 1000
    rng = np.random.default_rng(3)
    price = 100.0
    rows = []
    for index in range(count):
        previous = price
        price = max(1.0, price * float(np.exp(rng.normal(0.0, 0.01))))
        open_ms = index * step
        high = max(previous, price) + 0.2
        low = min(previous, price) - 0.2
        rows.append(
            {
                "open_time_ms": open_ms,
                "available_at_ms": open_ms + step,
                "open": previous,
                "high": high,
                "low": low,
                "close": price,
                "volume": 8.0 + (index % 5),
            }
        )
    return pd.DataFrame(rows)
