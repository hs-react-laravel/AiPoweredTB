"""Future swing labels, censorship, and the leakage gate."""

import math

import numpy as np
import pandas as pd
import pytest

from features.structure import structure_features
from labels import (
    LABEL_COLUMNS,
    LabelError,
    assert_no_leakage,
    audit_feature_causality,
    audit_feature_isolation,
    audit_labels,
    future_structure_labels,
    purge_label_windows,
)
from research.purged_split import purge_and_embargo
from structure import directional_change, visible_swings
from structure.swing_geometry import Swing


def test_forward_window_labels_the_next_three_swings_in_decision_atr():
    candles, atr, swings = _spec_book()
    labels = future_structure_labels(candles, atr, swings)

    assert list(labels.columns) == list(LABEL_COLUMNS)
    row = labels.loc[12]
    assert row["next_swing_type"] == "HH"
    assert row["next_swing_direction"] == "up"
    assert row["next_swing_magnitude_atr"] == pytest.approx(4.0)
    assert row["next_swing_duration"] == pytest.approx(10)
    assert row["next_swing_price"] == pytest.approx(97_000)
    assert row["second_swing_type"] == "HL"
    assert row["second_swing_magnitude_atr"] == pytest.approx(-1.6)
    assert row["second_swing_duration"] == pytest.approx(8)
    assert row["third_swing_type"] == "HH"
    assert row["third_swing_magnitude_atr"] == pytest.approx(4.6)
    assert row["third_swing_duration"] == pytest.approx(20)
    assert row["maximum_favorable_excursion"] == pytest.approx(7.2)
    assert row["maximum_adverse_excursion"] == pytest.approx(1.3)
    assert row["no_swing"] == False
    assert row["swing_sequence"] == "HH-HL-HH"
    assert row["sequence_complete"] == True
    assert row["scenario"] == "bullish"
    assert row["swings_ahead"] == 3
    assert row["censored"] == False
    assert row["next_pivot_unconfirmed"] == False
    assert row["label_end"] == 49
    assert row["horizon"] == 37
    # The stored swing magnitude is not the label. Decision ATR is.
    assert swings[2].magnitude == 0
    assert atr[48] == pytest.approx(1.0)

    cold = atr.copy()
    cold[:13] = np.nan
    unlabeled = future_structure_labels(candles, cold, swings).loc[12]
    assert math.isnan(unlabeled["next_swing_magnitude_atr"])
    assert math.isnan(unlabeled["maximum_favorable_excursion"])
    assert unlabeled["next_swing_type"] == "HH"
    assert unlabeled["next_swing_duration"] == pytest.approx(10)
    assert_no_leakage(audit_labels(candles, atr, swings, labels))


def test_unconfirmed_pivot_is_a_future_label_until_its_confirmation():
    candles, atr, swings = _spec_book()
    labels = future_structure_labels(candles, atr, swings)

    pending = labels.loc[20]
    assert pending["next_swing_price"] == pytest.approx(97_000)
    assert pending["next_pivot_unconfirmed"] == True
    as_of = int(candles.loc[20, "available_at_ms"])
    assert all(swing.confirm_index <= 20 for swing in visible_swings(swings, as_of))
    assert 97_000 not in [swing.pivot_price for swing in visible_swings(swings, as_of)]

    confirmed = labels.loc[21]
    assert confirmed["next_swing_price"] == pytest.approx(96_984)
    assert confirmed["next_pivot_unconfirmed"] == False
    assert confirmed["censored"] == True
    assert math.isnan(confirmed["third_swing_magnitude_atr"])
    assert confirmed["third_swing_duration"] != confirmed["third_swing_duration"]
    assert confirmed["label_end"] == len(candles) - 1

    # The excursion stops on the last real confirmation, not on the censored tail.
    tail = labels.loc[30]
    assert tail["censored"] == True
    assert tail["maximum_favorable_excursion"] == pytest.approx(7.2)
    assert tail["maximum_adverse_excursion"] == pytest.approx(0.0)
    assert labels.loc[len(candles) - 1, "no_swing"] == True


def test_a_drift_that_never_reverses_is_not_a_swing_label():
    prices = [0.0, 0.5, 2.0, 3.0, 2.2, 1.5, 4.0, 4.2, 4.4]
    candles = _line(prices)
    atr = np.ones(len(prices))
    swings = directional_change(candles, atr, 1.0, scale="micro")
    labels = future_structure_labels(candles, atr, swings)

    assert [swing.pivot_price for swing in swings] == pytest.approx([0.0, 3.0, 1.5])
    assert 4.4 not in set(labels["next_swing_price"].dropna())
    assert labels.loc[4, "next_pivot_unconfirmed"] == True
    assert labels.loc[4, "next_swing_price"] == pytest.approx(3.0)
    assert labels.loc[4, "censored"] == True
    assert labels.loc[6, "no_swing"] == True
    assert math.isnan(labels.loc[6, "next_swing_magnitude_atr"])
    assert_no_leakage(audit_labels(candles, atr, swings, labels))

    prefix = candles.iloc[:5].reset_index(drop=True)
    visible = visible_swings(swings, int(prefix.iloc[-1]["available_at_ms"]))
    early = future_structure_labels(prefix, atr[:5], visible)
    assert early.loc[4, "no_swing"] == True
    assert labels.loc[4, "next_swing_price"] == pytest.approx(3.0)


def test_overlapping_windows_purge_rows_that_reach_the_test():
    candles, atr, swings = _spec_book()
    labels = future_structure_labels(candles, atr, swings)
    train = np.arange(49, dtype=np.int64)
    kept, purged = purge_label_windows(train, labels, 49, len(candles))

    assert 11 in kept
    assert 12 in purged
    assert labels.loc[11, "label_end"] == 29
    assert labels.loc[12, "label_end"] == 49
    fixed, fixed_purged, _embargoed = purge_and_embargo(
        train,
        49,
        len(candles),
        label_horizon=int(labels["horizon"].max()),
        embargo=0,
    )
    assert set(purged).issubset(set(fixed_purged))
    assert set(kept).issuperset(set(fixed))


def test_features_stay_causal_and_do_not_copy_targets():
    candles, atr, swings = _spec_book()
    labels = future_structure_labels(candles, atr, swings)
    high = candles["high"].to_numpy(dtype=np.float64)
    low = candles["low"].to_numpy(dtype=np.float64)
    close = candles["close"].to_numpy(dtype=np.float64)
    full = pd.DataFrame(structure_features(high, low, close, atr, left=2, right=2))

    def replay(end: int) -> pd.DataFrame:
        return pd.DataFrame(
            structure_features(high[: end + 1], low[: end + 1], close[: end + 1], atr[: end + 1], left=2, right=2)
        )

    assert_no_leakage(audit_feature_causality(full, replay))
    assert_no_leakage(audit_feature_isolation(full, labels))
    stolen = full.copy()
    stolen["stolen"] = labels["next_swing_price"]
    report = audit_feature_isolation(stolen, labels)
    assert report.ok == False
    assert any("stolen" in failure for failure in report.failures)


def test_audit_rejects_a_zero_filled_censor_and_a_short_window():
    candles, atr, swings = _spec_book()
    labels = future_structure_labels(candles, atr, swings)
    filled = labels.copy()
    filled.loc[21, "third_swing_magnitude_atr"] = 0.0
    assert audit_labels(candles, atr, swings, filled).ok == False

    shortened = labels.copy()
    shortened.loc[12, "horizon"] = 0
    assert audit_labels(candles, atr, swings, shortened).ok == False


def test_a_reversal_completes_even_when_later_swings_are_missing():
    candles = _flat(12, price=100.0)
    swings = (
        _swing(candles, "down", 100, 0, 1),
        _swing(candles, "down", 80, 2, 3),
        _swing(candles, "up", 90, 4, 5),
        _swing(candles, "down", 85, 6, 7),
        _swing(candles, "up", 110, 8, 9),
    )
    labels = future_structure_labels(candles, np.ones(len(candles)), swings)
    row = labels.loc[7]
    assert row["next_swing_type"] == "HH"
    assert row["swings_ahead"] == 1
    assert row["censored"] == True
    assert row["scenario"] == "bullish_reversal"
    assert row["sequence_complete"] == False
    assert_no_leakage(audit_labels(candles, np.ones(len(candles)), swings, labels))


def test_labels_reject_a_backward_path_and_a_bad_series():
    candles = _flat(6, price=10.0)
    backward = (
        _swing(candles, "down", 9, 3, 4),
        _swing(candles, "up", 12, 1, 5),
    )
    with pytest.raises(LabelError):
        future_structure_labels(candles, np.ones(6), backward)
    broken = candles.copy()
    broken.loc[1, "high"] = broken.loc[1, "low"] - 1
    with pytest.raises(LabelError):
        future_structure_labels(broken, np.ones(6), ())
    with pytest.raises(LabelError):
        future_structure_labels(candles, np.ones(5), ())


def _spec_book() -> tuple[pd.DataFrame, np.ndarray, tuple[Swing, ...]]:
    """Decision bar 12 sees swings of 4 ATR, -1.6 ATR, and 4.6 ATR.

    The path after that confirmation includes a 7.2 ATR favorable wick and a
    1.3 ATR adverse wick. A later spike sits outside the label window.
    """

    candles = _flat(55, price=96_960.0)
    candles.loc[30, "low"] = 96_947.0
    candles.loc[30, "high"] = 96_970.0
    candles.loc[48, "high"] = 97_032.0
    candles.loc[48, "low"] = 97_020.0
    candles.loc[48, "close"] = 97_030.0
    candles.loc[52, "high"] = 99_000.0
    candles.loc[52, "low"] = 96_000.0
    swings = (
        _swing(candles, "up", 96_970, 0, 1),
        _swing(candles, "down", 96_960, 10, 12),
        _swing(candles, "up", 97_000, 20, 21),
        _swing(candles, "down", 96_984, 28, 29),
        _swing(candles, "up", 97_030, 48, 49),
    )
    atr = np.full(len(candles), 10.0)
    atr[48] = 1.0
    return candles, atr, swings


def _flat(count: int, price: float) -> pd.DataFrame:
    return _line([price] * count)


def _line(closes: list[float]) -> pd.DataFrame:
    count = len(closes)
    opens = np.arange(count, dtype=np.int64) * 60_000
    prices = np.asarray(closes, dtype=np.float64)
    return pd.DataFrame(
        {
            "open_time_ms": opens,
            "available_at_ms": opens + 60_000,
            "high": prices,
            "low": prices,
            "close": prices,
        }
    )


def _swing(candles: pd.DataFrame, direction: str, price: float, pivot: int, confirm: int) -> Swing:
    return Swing(
        scale="micro",
        direction=direction,
        pivot_price=price,
        pivot_time_ms=int(candles.loc[pivot, "open_time_ms"]),
        confirmed_at_ms=int(candles.loc[confirm, "available_at_ms"]),
        magnitude=0.0,
        duration_ms=0,
        pivot_index=pivot,
        confirm_index=confirm,
    )
