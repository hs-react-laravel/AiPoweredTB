"""Fixed and learned strategy routes, confidence gates, and the M2 checks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.strategy_selector import (
    ELIGIBLE,
    EXCLUDED_FEATURES,
    INTELLIGENCE_NAME,
    LEARNED_FEATURES,
    SelectorParams,
    assess_regime_mappings,
    assess_trend_baselines,
    build_learned_matrix,
    eligible_families,
    fit_strategy_selector,
    normalized_entropy,
    primary_family,
    render_report,
    route_fixed,
    score_policies,
)

ROOT = Path(__file__).resolve().parents[1]
TREND_LOW = -0.5
TREND_HIGH = 0.5
VOL_CUT = 0.04
STATE_NAMES = ("uptrend", "quiet")


def test_eligibility_is_a_stable_map_with_a_flat_fallback():
    assert eligible_families("uptrend") == eligible_families("uptrend")
    assert primary_family("uptrend") == "trend"
    assert eligible_families("selloff") == frozenset({"trend", "flat"})
    assert primary_family("quiet") == "reversion"
    assert eligible_families("volatile") == frozenset({"flat"})
    assert primary_family("volatile") == "flat"
    assert eligible_families("uptrend_2") == frozenset({"flat"})
    for regime, families in ELIGIBLE.items():
        assert "flat" in families
        trading = families - {"flat"}
        assert len(trading) <= 1
        assert primary_family(regime) == (next(iter(trading)) if trading else "flat")


def test_normalized_entropy_is_zero_at_a_point_mass_and_one_when_uniform():
    point = np.array([[1.0, 0.0, 0.0]])
    uniform = np.full((1, 4), 0.25)
    assert normalized_entropy(point)[0] == pytest.approx(0.0)
    assert normalized_entropy(uniform)[0] == pytest.approx(1.0)


def test_uncertain_and_disagreeing_regimes_stand_aside():
    params = SelectorParams()
    names = ("uptrend", "quiet", "selloff", "drift")
    diffuse = np.array([[0.25, 0.25, 0.25, 0.25]])
    family, side, fallback, confidence, uncertainty = route_fixed(
        np.array(["uptrend"], dtype=object),
        diffuse,
        names,
        np.array([1.0]),
        params,
    )
    assert family[0] == "flat"
    assert side[0] == ""
    assert fallback[0]
    assert confidence[0] == pytest.approx(0.25)
    assert uncertainty[0] == pytest.approx(1.0)

    opposed = np.array([[0.92, 0.04, 0.02, 0.02]])
    family, side, fallback, _, _ = route_fixed(
        np.array(["uptrend"], dtype=object),
        opposed,
        names,
        np.array([-1.0]),
        params,
    )
    assert family[0] == "flat"
    assert bool(fallback[0])

    family, side, fallback, _, _ = route_fixed(
        np.array(["uptrend"], dtype=object),
        opposed,
        names,
        np.array([1.2]),
        params,
    )
    assert (family[0], side[0], bool(fallback[0])) == ("trend", "long", False)

    quiet = np.array([[0.08, 0.90, 0.01, 0.01]])
    family, side, fallback, _, _ = route_fixed(
        np.array(["quiet"], dtype=object),
        quiet,
        names,
        np.array([0.8]),
        params,
    )
    assert (family[0], side[0], bool(fallback[0])) == ("reversion", "short", False)

    family, side, fallback, _, _ = route_fixed(
        np.array(["volatile"], dtype=object),
        np.array([[0.91, 0.03, 0.03, 0.03]]),
        ("volatile", "quiet", "uptrend", "selloff"),
        np.array([0.2]),
        params,
    )
    assert family[0] == "flat"
    assert bool(fallback[0]) is False

    family, _, fallback, _, _ = route_fixed(
        np.array(["uptrend_2"], dtype=object),
        opposed,
        names,
        np.array([1.0]),
        params,
    )
    assert family[0] == "flat"
    assert bool(fallback[0])

    blank, _, fallback, confidence, _ = route_fixed(
        np.array([""], dtype=object),
        np.array([[np.nan, np.nan, np.nan, np.nan]]),
        names,
        np.array([np.nan]),
        params,
    )
    assert blank[0] == ""
    assert bool(fallback[0]) is False
    assert np.isnan(confidence[0])


def test_thin_family_mass_stands_aside_while_confidence_still_clears():
    params = SelectorParams(max_uncertainty=1.0, min_family_mass=0.75)
    family, _, fallback, confidence, _ = route_fixed(
        np.array(["uptrend"], dtype=object),
        np.array([[0.60, 0.40]]),
        STATE_NAMES,
        np.array([1.0]),
        params,
    )
    assert confidence[0] == pytest.approx(0.60)
    assert family[0] == "flat"
    assert bool(fallback[0])


def test_learned_router_beats_the_fixed_map_without_reading_later_prices():
    frame = _pattern_frame(200)
    params = _fast_params()
    rising = np.geomspace(100.0, 180.0, len(frame))
    falling = np.geomspace(180.0, 100.0, len(frame))
    fitted = fit_strategy_selector(
        frame,
        state_names=STATE_NAMES,
        trend_low=TREND_LOW,
        trend_high=TREND_HIGH,
        vol_cut=VOL_CUT,
        close=rising,
        params=params,
    )
    other = fit_strategy_selector(
        frame,
        state_names=STATE_NAMES,
        trend_low=TREND_LOW,
        trend_high=TREND_HIGH,
        vol_cut=VOL_CUT,
        close=falling,
        params=params,
    )
    routed = fitted.route(frame)
    rerouted = other.route(frame)
    pd.testing.assert_series_equal(routed["fixed_family"], rerouted["fixed_family"])
    pd.testing.assert_series_equal(routed["learned_family"], rerouted["learned_family"])
    assert fitted.report["utility"]["policies"]["always_trend"]["mean_utility"] > 0
    assert other.report["utility"]["policies"]["always_trend"]["mean_utility"] < 0
    assert fitted.report["routing_uses_future_trade_outcomes"] is False
    assert fitted.report["gate_m2"]["passed"] is None

    test = routed["split"].to_numpy(dtype=object) == "test"
    learned_hit = np.mean(routed.loc[test, "learned_family"].to_numpy() == routed.loc[test, "rule_family"].to_numpy())
    fixed_hit = np.mean(routed.loc[test, "fixed_family"].to_numpy() == routed.loc[test, "rule_family"].to_numpy())
    assert learned_hit > 0.90
    assert learned_hit > fixed_hit + 0.30

    groups = np.arange(len(routed)) % 3
    group_a = test & (groups == 0)
    group_b = test & (groups == 1)
    group_c = test & (groups == 2)
    assert set(routed.loc[group_a, "fixed_family"]) == {"trend"}
    assert set(routed.loc[group_a, "learned_family"]) == {"reversion"}
    assert set(routed.loc[group_a, "agreed_family"]) == {"flat"}
    assert set(routed.loc[group_b, "fixed_family"]) == {"reversion"}
    assert set(routed.loc[group_b, "learned_family"]) == {"trend"}
    assert set(routed.loc[group_c, "fixed_family"]) == {"flat"}
    assert set(routed.loc[group_c, "learned_family"]) == {"flat"}
    for regime, family in zip(routed["regime"], routed["fixed_family"]):
        if family != "":
            assert family in eligible_families(str(regime))
    assert "future trade outcomes" in render_report(fitted.report)


def test_a_later_bar_does_not_change_an_earlier_route():
    frame = _pattern_frame(80)
    fitted = fit_strategy_selector(
        frame,
        state_names=STATE_NAMES,
        trend_low=TREND_LOW,
        trend_high=TREND_HIGH,
        vol_cut=VOL_CUT,
        params=_fast_params(),
    )
    full = fitted.route(frame)
    head = fitted.route(frame.iloc[:40].copy())
    for column in ("fixed_family", "learned_family", "agreed_family", "confidence"):
        left = head[column].to_numpy()
        right = full[column].iloc[:40].to_numpy()
        if column == "confidence":
            assert np.allclose(left, right, equal_nan=True)
        else:
            assert list(left) == list(right)
    tweaked = frame.copy()
    tweaked.loc[tweaked.index[-1], "p_state_0"] = 0.05
    tweaked.loc[tweaked.index[-1], "p_state_1"] = 0.95
    tweaked.loc[tweaked.index[-1], "regime"] = "quiet"
    tweaked.loc[tweaked.index[-1], "trend_strength"] = 1.0
    changed = fitted.route(tweaked)
    assert list(changed["fixed_family"].iloc[:-1]) == list(full["fixed_family"].iloc[:-1])
    assert list(changed["learned_family"].iloc[:-1]) == list(full["learned_family"].iloc[:-1])
    assert changed["fixed_family"].iloc[-1] != full["fixed_family"].iloc[-1]


def test_an_extra_future_return_column_cannot_lift_a_blind_router():
    frame = _identical_frame(120)
    encoded = frame.copy()
    encoded["future_return"] = np.where(
        encoded["trend_strength"] > 1.0,
        1.0,
        np.where(encoded["realized_vol"] >= VOL_CUT, 0.0, -1.0),
    )
    permuted = encoded.copy()
    permuted["future_return"] = np.roll(encoded["future_return"].to_numpy(), 1)
    params = _fast_params()
    kwargs = {
        "state_names": STATE_NAMES,
        "trend_low": TREND_LOW,
        "trend_high": TREND_HIGH,
        "vol_cut": VOL_CUT,
        "params": params,
    }
    first = fit_strategy_selector(encoded, **kwargs).route(encoded)
    second = fit_strategy_selector(permuted, **kwargs).route(permuted)
    pd.testing.assert_series_equal(first["learned_family"], second["learned_family"])
    test = first["split"].to_numpy(dtype=object) == "test"
    hit = np.mean(first.loc[test, "learned_family"].to_numpy() == first.loc[test, "rule_family"].to_numpy())
    assert hit < 0.55
    assert set(LEARNED_FEATURES).isdisjoint(EXCLUDED_FEATURES)
    matrix = build_learned_matrix(frame.loc[:, ["p_state_0", "p_state_1"]].to_numpy(dtype=np.float64))
    assert matrix.shape[1] == len(LEARNED_FEATURES)


def test_proxy_utility_is_the_signed_forward_return_after_the_route_is_chosen():
    close = np.array([100.0, 110.0, 121.0, 133.1])
    trend = np.array([1.0, 1.0, 1.0, 1.0])
    families = {
        "fixed": np.array(["trend", "reversion", "flat", "trend"], dtype=object),
        "always_trend": np.array(["trend"] * 4, dtype=object),
        "always_reversion": np.array(["reversion"] * 4, dtype=object),
        "always_flat": np.array(["flat"] * 4, dtype=object),
    }
    scored = score_policies(close, trend, families, horizon=1, mask=np.array([True, True, True, False]))
    step = float(np.log(1.1))
    assert scored["policies"]["always_trend"]["mean_utility"] == pytest.approx(step)
    assert scored["policies"]["always_reversion"]["mean_utility"] == pytest.approx(-step)
    assert scored["policies"]["always_flat"]["mean_utility"] == pytest.approx(0.0)
    assert scored["policies"]["fixed"]["mean_utility"] == pytest.approx(0.0)
    assert scored["policies"]["always_trend"]["selection_skill"] == pytest.approx(1.0)
    assert scored["policies"]["fixed"]["selection_skill"] == pytest.approx(0.5)
    assert scored["best_constant_mean_utility"] == pytest.approx(step)
    assert scored["incremental_vs_best_constant"]["fixed"] == pytest.approx(-step)


def test_selector_round_trip_keeps_the_route(tmp_path: Path):
    frame = _pattern_frame(80)
    fitted = fit_strategy_selector(
        frame,
        state_names=STATE_NAMES,
        trend_low=TREND_LOW,
        trend_high=TREND_HIGH,
        vol_cut=VOL_CUT,
        params=_fast_params(),
    )
    path = fitted.save(tmp_path)
    loaded = type(fitted).load(path)
    assert loaded.name == INTELLIGENCE_NAME
    original = fitted.route(frame)
    restored = loaded.route(frame)
    pd.testing.assert_series_equal(original["family"], restored["family"])
    assert "SmartBS Market Intelligence v1" in (path / "intelligence_report.md").read_text(encoding="utf-8")


def test_saved_trend_and_regime_reports_clear_the_baseline_gate():
    trend = json.loads((ROOT / "models" / "trend_scanner" / "calibration_report.json").read_text(encoding="utf-8"))
    regime = json.loads((ROOT / "models" / "regime_detector" / "regime_report.json").read_text(encoding="utf-8"))
    trend_gate = assess_trend_baselines(trend)
    regime_gate = assess_regime_mappings(regime)
    assert trend_gate["beats_baselines"]
    assert trend_gate["model_accuracy"] > trend_gate["baselines"]["ribbon_full"]
    assert regime_gate["beats_majority_baseline"]
    assert regime_gate["names_interpretable"]
    assert regime_gate["stable"]
    assert regime_gate["min_persistence"] >= 0.90


def test_selector_params_reject_an_unknown_policy():
    with pytest.raises(Exception):
        SelectorParams(policy="yolo").validate()


def _fast_params() -> SelectorParams:
    return SelectorParams(
        n_estimators=40,
        learning_rate=0.1,
        num_leaves=7,
        min_child_samples=5,
        early_stopping_rounds=10,
    )


def _pattern_frame(repeats: int) -> pd.DataFrame:
    specs = (
        (0.90, 0.10, 0.20, 0.01, "uptrend"),
        (0.10, 0.90, 1.50, 0.01, "quiet"),
        (0.52, 0.48, 0.10, 0.05, "uptrend"),
    )
    rows = []
    step = 15 * 60 * 1000
    for index in range(repeats * 3):
        probability_0, probability_1, strength, vol, regime = specs[index % 3]
        rows.append(
            {
                "open_time_ms": index * step,
                "regime": regime,
                "trend_strength": strength,
                "realized_vol": vol,
                "p_state_0": probability_0,
                "p_state_1": probability_1,
            }
        )
    frame = pd.DataFrame(rows)
    split_at = int(len(frame) * 0.70)
    split = np.array(["train"] * len(frame), dtype=object)
    split[split_at:] = "test"
    frame["split"] = split
    return frame


def _identical_frame(repeats: int) -> pd.DataFrame:
    specs = (
        (1.50, 0.01),
        (0.20, 0.01),
        (0.10, 0.05),
    )
    rows = []
    step = 15 * 60 * 1000
    for index in range(repeats * 3):
        strength, vol = specs[index % 3]
        rows.append(
            {
                "open_time_ms": index * step,
                "regime": "uptrend",
                "trend_strength": strength,
                "realized_vol": vol,
                "p_state_0": 0.80,
                "p_state_1": 0.20,
            }
        )
    frame = pd.DataFrame(rows)
    split_at = int(len(frame) * 0.70)
    split = np.array(["train"] * len(frame), dtype=object)
    split[split_at:] = "test"
    frame["split"] = split
    return frame
