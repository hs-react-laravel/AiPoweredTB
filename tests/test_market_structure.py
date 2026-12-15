"""HH/HL labels, breaks, ownership, and prefix replay of the structure reader."""

import numpy as np
import pandas as pd
import pytest

from structure import StructureError, directional_change, read_structure, state_frame, visible_swings
from structure.structure_state import STATE_COLUMNS
from structure.swing_geometry import Swing


def test_hh_hl_is_bullish_and_measures_the_pullback():
    candles = _candles([100, 100, 108, 110, 109, 106, 107, 118, 115, 121, 104])
    swings = (
        _swing(candles, "down", 100, 1, 2, 0),
        _swing(candles, "up", 110, 3, 4, 10),
        _swing(candles, "down", 105, 5, 6, 5),
        _swing(candles, "up", 120, 7, 8, 15),
    )
    states = read_structure(candles, swings)

    assert states[6].relation == "HL"
    assert states[6].structure == "neutral"
    assert states[6].quality == "one_sided"
    assert states[8].relation == "HH"
    assert states[8].structure == "bullish"
    assert states[8].pattern == "bullish"
    assert states[8].reversal == ""
    assert states[8].persistence == 2
    assert states[8].strength == pytest.approx(2 / 3)
    assert states[8].quality == "agreement"
    assert states[8].impulse == pytest.approx(15)
    assert states[8].retracement == pytest.approx(0.5)
    assert states[8].support == pytest.approx(105)
    assert states[8].resistance == pytest.approx(120)
    assert states[8].ownership == "buyer"
    assert states[8].bos == ""
    assert states[9].bos == "up"
    assert states[9].ownership == "buyer"
    assert states[9].resistance is None
    assert states[10].choch == "down"
    assert states[10].ownership == "seller"
    assert states[10].support == pytest.approx(100)
    assert list(state_frame(states).columns) == list(STATE_COLUMNS)


def test_lh_ll_is_bearish_structure():
    candles = _candles([100, 100, 90, 95, 94, 80, 82])
    swings = (
        _swing(candles, "up", 100, 0, 1, 0),
        _swing(candles, "down", 90, 2, 3, 10),
        _swing(candles, "up", 95, 4, 5, 5),
        _swing(candles, "down", 80, 6, 6, 15),
    )
    states = read_structure(candles, swings)
    assert states[5].relation == "LH"
    assert states[6].relation == "LL"
    assert states[6].structure == "bearish"
    assert states[6].pattern == "bearish"
    assert states[6].ownership == "seller"


def test_reversal_sequences_complete_on_the_last_label():
    bullish = _candles([100, 95, 90, 88, 92, 86, 80, 84, 85, 87, 110, 100])
    swings = (
        _swing(bullish, "up", 100, 0, 1, 0),
        _swing(bullish, "down", 90, 2, 3, 10),
        _swing(bullish, "up", 95, 4, 5, 5),
        _swing(bullish, "down", 80, 6, 7, 15),
        _swing(bullish, "up", 92, 8, 8, 12),
        _swing(bullish, "down", 85, 9, 9, 7),
        _swing(bullish, "up", 110, 10, 11, 25),
    )
    states = read_structure(bullish, swings)
    assert states[5].relation == "LH"
    assert states[7].relation == "LL"
    assert states[7].structure == "bearish"
    assert states[9].relation == "HL"
    assert states[9].reversal == ""
    assert states[11].relation == "HH"
    assert states[11].reversal == "bullish"
    assert states[11].pattern == "bullish_reversal"
    assert states[11].structure == "bullish"

    bearish = _candles([80, 80, 90, 120, 100, 90, 110, 100, 70, 75])
    down = (
        _swing(bearish, "up", 100, 0, 1, 0),
        _swing(bearish, "down", 80, 1, 2, 20),
        _swing(bearish, "up", 120, 3, 3, 40),
        _swing(bearish, "down", 90, 4, 5, 30),
        _swing(bearish, "up", 110, 6, 7, 20),
        _swing(bearish, "down", 70, 8, 9, 40),
    )
    states = read_structure(bearish, down)
    assert [state.relation for state in states if state.relation] == ["HH", "HL", "LH", "LL"]
    assert states[9].reversal == "bearish"
    assert states[9].pattern == "bearish_reversal"
    assert states[9].structure == "bearish"
    assert states[5].pattern == "bullish"


def test_a_swing_cannot_break_itself_and_equals_stay_equal():
    candles = _candles([100, 110, 115, 119, 119])
    base = (
        _swing(candles, "down", 100, 0, 0, 0),
        _swing(candles, "up", 110, 1, 1, 10),
        _swing(candles, "down", 105, 2, 2, 5),
        _swing(candles, "up", 120, 2, 3, 15),
    )
    states = read_structure(candles, base)
    assert states[3].bos == ""
    assert states[3].relation == "HH"
    assert states[3].structure == "bullish"

    # Pivot 130 is above the protected high, but the close at 119 has not taken 120.
    held = read_structure(candles, base + (_swing(candles, "up", 130, 3, 4, 11),))
    assert held[4].bos == ""
    assert held[4].choch == ""
    assert held[4].relation == "HH"
    assert held[4].resistance == pytest.approx(120)

    equal = read_structure(candles, base + (_swing(candles, "up", 120, 3, 4, 0),))
    assert equal[4].relation == "EH"
    assert equal[4].structure == "neutral"


def test_replay_matches_the_prefix_and_the_live_swings():
    closes = [0.0, 0.5, 2.0, 3.0, 2.2, 1.5, 4.0, 4.0]
    candles = _candles(closes)
    atr = np.ones(len(closes))
    swings = directional_change(candles, atr, 1.0, scale="micro")
    full = read_structure(candles, swings)
    assert full[6].relation == "HL"
    assert all(state.structure == "neutral" for state in full)
    assert all(state.confirmed_at_ms == int(candles.loc[state.index, "available_at_ms"]) for state in full)

    for end in range(len(candles)):
        as_of = int(candles.loc[end, "available_at_ms"])
        replayed = read_structure(candles.iloc[: end + 1], visible_swings(swings, as_of))
        assert replayed == full[: end + 1]
        assert all(state.relation == "" or state.confirmed_at_ms <= as_of for state in replayed)

    with pytest.raises(StructureError):
        read_structure(candles.iloc[:3], swings)


def _candles(closes: list[float]) -> pd.DataFrame:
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


def _swing(candles: pd.DataFrame, direction: str, price: float, pivot: int, confirm: int, magnitude: float) -> Swing:
    return Swing(
        scale="micro",
        direction=direction,
        pivot_price=price,
        pivot_time_ms=int(candles.loc[pivot, "open_time_ms"]),
        confirmed_at_ms=int(candles.loc[confirm, "available_at_ms"]),
        magnitude=magnitude,
        duration_ms=0,
        pivot_index=pivot,
        confirm_index=confirm,
    )
