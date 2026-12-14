"""Indicators, ribbon state, swing structure, and the shared pipeline."""

import numpy as np
import pandas as pd
import pytest

from data.availability import interval_ms, timestamp_ms
from data.errors import DataError
from features import FEATURE_SPEC_VERSION, FeatureError, FeatureParams, FeaturePipeline
from features.indicators import atr, ema, macd, momentum, realized_volatility, rsi, volume_ratio
from features.ribbon import ENVELOPE_CODE, RIBBON_LENGTHS, ribbon_envelope, signed_leaps
from features.ribbon import _direction_stack, _trend_stack
from features.scaling import rolling_zscore
from features.spec import output_columns
from features.structure import structure_features


def test_ema_seeds_with_the_sma_then_smooths():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    out = ema(values, 3)
    assert np.isnan(out[:2]).all()
    assert out[2] == pytest.approx(2.0)
    assert out[3] == pytest.approx(3.0)


def test_wilder_rsi_and_atr_match_hand_calculation():
    rsi_out = rsi(np.array([10.0, 11.0, 12.0, 11.0, 13.0]), 3)
    assert np.isnan(rsi_out[:3]).all()
    assert rsi_out[3] == pytest.approx(100.0 - 100.0 / 3.0)
    assert rsi_out[4] == pytest.approx(100.0 - 100.0 / 6.0)
    assert rsi(np.array([1.0, 2.0, 3.0, 4.0]), 2)[-1] == pytest.approx(100.0)

    high = np.array([10.0, 11.0, 12.0])
    low = np.array([8.0, 9.0, 7.0])
    close = np.array([9.0, 10.0, 8.0])
    atr_out = atr(high, low, close, 2)
    assert np.isnan(atr_out[0])
    assert atr_out[1] == pytest.approx(2.0)
    assert atr_out[2] == pytest.approx(3.5)


def test_macd_line_is_the_ema_gap_and_ratios_use_trailing_windows():
    close = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    line, signal, hist = macd(close, 3, 5, 2)
    expected = ema(close, 3) - ema(close, 5)
    finite = np.isfinite(expected)
    assert np.allclose(line[finite], expected[finite])
    assert np.isnan(line[~finite]).all()
    assert np.allclose(hist[np.isfinite(signal)], (line - signal)[np.isfinite(signal)])

    ratio = volume_ratio(np.array([1.0, 3.0, 5.0]), 2)
    assert ratio[0] != ratio[0]
    assert ratio[1] == pytest.approx(1.5)
    assert ratio[2] == pytest.approx(1.25)
    assert momentum(np.array([10.0, 11.0, 12.0, 13.0]), 2)[2] == pytest.approx(0.2)

    vol = realized_volatility(np.array([100.0, 110.0, 100.0]), 2)
    returns = np.log(np.array([110.0 / 100.0, 100.0 / 110.0]))
    assert vol[2] == pytest.approx(float(np.std(returns, ddof=1)))


def test_ribbon_stack_envelope_and_leap_rules():
    assert RIBBON_LENGTHS == (14, 19, 26, 35, 48, 65, 88, 120, 163, 221, 300, 400)
    assert ENVELOPE_CODE == {
        "same": 0.0,
        "d_above": 1.0,
        "t_above": 2.0,
        "d_wraps": 3.0,
        "t_wraps": 4.0,
        "overlap": 5.0,
    }
    bull = [float(12 - i) for i in range(12)]
    assert _direction_stack(bull) == ("bull", 12)
    assert _trend_stack(bull) == ("bull", 12)
    assert ribbon_envelope(bull, 12, 12) == "same"
    bear = [float(i + 1) for i in range(12)]
    assert _direction_stack(bear) == ("bear", 12)
    assert _trend_stack(bear) == ("bear", 12)
    assert _direction_stack([5.0, 4.0, 6.0] + [1.0] * 9) == ("bull", 2)

    separated = [20.0, 19.0] + [1.0] * 10
    assert ribbon_envelope(separated, 2, 2) == "d_above"

    ready = np.array([False, True, True, True])
    envelope = np.array([np.nan, 1.0, 1.0, 5.0])
    d_signed = np.array([np.nan, 4.0, 4.0, 7.0])
    t_signed = np.array([np.nan, 2.0, 2.0, 2.0])
    leap_d, leap_t = signed_leaps(ready, envelope, d_signed, t_signed)
    assert np.isnan(leap_d[0])
    assert leap_d[1:] == pytest.approx([0.0, 0.0, 3.0])
    assert leap_t[1:] == pytest.approx([0.0, 0.0, 0.0])

    reset_d, _reset_t = signed_leaps(
        np.array([True, False, True]),
        np.array([1.0, np.nan, 2.0]),
        np.array([3.0, np.nan, 8.0]),
        np.array([1.0, np.nan, 1.0]),
    )
    assert reset_d[2] == pytest.approx(0.0)


def test_swings_confirm_on_a_later_bar_and_label_structure():
    high = np.array([5, 8, 5, 6, 11, 6, 7, 9, 7, 6], dtype=float)
    low = np.array([4, 3, 4, 2, 5, 1, 4, 3, 4, 2], dtype=float)
    close = np.array([4.5, 7, 4.5, 5, 10, 5, 6, 8, 5, 2], dtype=float)
    out = structure_features(high, low, close, np.ones(10), left=1, right=1)

    assert out["swing_high"][2] == 1.0
    assert out["swing_high"][1] == 0.0
    assert out["swing_low"][3] == 0.0
    assert out["swing_low"][4] == 1.0
    assert list(out["hh"]) == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    assert list(out["lh"]) == [0, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    assert list(out["ll"]) == [0, 0, 0, 0, 1, 0, 1, 0, 0, 0]
    assert list(out["hl"]) == [0, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    assert list(out["bos_up"]) == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    assert list(out["bos_down"]) == [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    assert out["support_dist"][2] == pytest.approx(1.5)
    assert out["resistance_dist"][2] == pytest.approx(3.5)
    assert out["resistance_dist"][5] == pytest.approx(6.0)
    assert np.isnan(out["support_dist"][:2]).all()


def test_historical_rows_match_the_live_prefix():
    frame = _walk(450)
    pipeline = FeaturePipeline()
    historical = pipeline.generate(frame)
    assert historical.attrs["feature_spec_version"] == FEATURE_SPEC_VERSION
    assert list(historical.columns) == list(output_columns(FeatureParams()))
    assert "rsi_z" in historical.columns
    assert "dstack_z" not in historical.columns
    assert "hh_z" not in historical.columns
    assert np.isnan(historical["dstack"].iloc[:399]).all()
    assert np.isfinite(historical["dstack"].iloc[399])
    assert historical["leap_d"].iloc[399] == 0.0
    phase = historical["phase"].to_numpy()
    assert set(np.unique(phase[np.isfinite(phase)])).issubset(set(ENVELOPE_CODE.values()))

    for end in (10, 50, 200, 399, 420, 449):
        as_of = int(frame.loc[end, "available_at_ms"])
        live = pipeline.generate(frame, as_of_ms=as_of)
        pd.testing.assert_frame_equal(live, historical.iloc[: end + 1], check_exact=True)
        pd.testing.assert_series_equal(
            pipeline.latest(frame, as_of_ms=as_of),
            historical.iloc[end],
            check_exact=True,
        )
        withheld = pipeline.generate(frame, as_of_ms=as_of - 1)
        pd.testing.assert_frame_equal(withheld, historical.iloc[:end], check_exact=True)

    untouched = frame.copy()
    untouched.iloc[-1, untouched.columns.get_loc("close")] += 1000
    untouched.iloc[-1, untouched.columns.get_loc("high")] += 1000
    revised = pipeline.generate(untouched)
    pd.testing.assert_frame_equal(revised.iloc[:-1], historical.iloc[:-1], check_exact=True)
    assert revised["ema_dist"].iloc[-1] != historical["ema_dist"].iloc[-1]


def test_rolling_zscore_uses_only_the_current_window():
    values = np.arange(30, dtype=float)
    full = rolling_zscore(values, 5)
    prefix = rolling_zscore(values[:12], 5)
    assert np.array_equal(full[:12], prefix, equal_nan=True)
    assert np.isnan(full[:4]).all()
    assert np.isfinite(full[4])


def test_manifest_versions_the_definitions_and_custom_lengths():
    pipeline = FeaturePipeline()
    description = pipeline.manifest()
    assert description["feature_spec_version"] == "1.0.0"
    assert description["bundle_version"] == "1.0.0"
    versions = {item["name"]: item["version"] for item in description["features"]}
    assert versions["rsi"] == "1.0.0"
    assert versions["leap_d"] == "1.0.0"
    assert versions["bos_up"] == "1.0.0"
    assert all(item["formula"] for item in description["features"])

    custom = FeaturePipeline(FeatureParams(ema_length=8, norm_window=4))
    assert custom.version.startswith("1.0.0+")
    short = custom.generate(_walk(40, seed=1))
    assert short.attrs["feature_spec_version"] == custom.version
    assert np.isfinite(short["ema_dist"].iloc[-1])
    with pytest.raises(FeatureError, match="macd_fast"):
        FeaturePipeline(FeatureParams(macd_fast=12, macd_slow=12))


def test_pipeline_rejects_candles_that_break_the_clock_or_the_bar():
    pipeline = FeaturePipeline()
    frame = _walk(5)
    with pytest.raises(FeatureError, match="volume"):
        pipeline.generate(frame.drop(columns=["volume"]))

    duplicate = frame.copy()
    duplicate.loc[1, "open_time_ms"] = duplicate.loc[0, "open_time_ms"]
    with pytest.raises(FeatureError, match="strictly increasing"):
        pipeline.generate(duplicate)

    crossed = frame.copy()
    crossed.loc[2, "high"] = crossed.loc[2, "low"] - 1
    with pytest.raises(FeatureError, match="positive-price"):
        pipeline.generate(crossed)

    empty = pipeline.generate(frame, as_of_ms=int(frame.loc[0, "available_at_ms"]) - 1)
    assert empty.empty
    assert list(empty.columns) == list(frame_columns())
    with pytest.raises(FeatureError, match="no closed candle"):
        pipeline.latest(frame, as_of_ms=int(frame.loc[0, "available_at_ms"]) - 1)
    assert issubclass(FeatureError, DataError)


def frame_columns():
    return output_columns(FeatureParams())


def _walk(count: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    step = interval_ms("15m")
    start = timestamp_ms(2024, 1, 1)
    opens = start + np.arange(count, dtype=np.int64) * step
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, count)))
    open_ = np.empty(count)
    open_[0] = close[0]
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) + rng.random(count) + 0.01
    low = np.minimum(open_, close) - rng.random(count) - 0.01
    return pd.DataFrame(
        {
            "open_time_ms": opens,
            "available_at_ms": opens + step,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.random(count) * 10 + 0.1,
        }
    )
