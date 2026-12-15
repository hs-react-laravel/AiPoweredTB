"""ATR directional change, zigzag, and confirmation-time replay."""

import numpy as np
import pandas as pd
import pytest

from structure import (
    SCALES,
    DirectionalChange,
    StructureError,
    ZigZag,
    detect_scales,
    directional_change,
    prefix_until,
    swing_frame,
    visible_swings,
    zigzag,
)
from structure.swing_geometry import SWING_COLUMNS


def test_directional_change_confirms_on_the_close_and_keeps_the_leg():
    # Closes: the low at 0 is proved by the close at 2. The high at 3 is proved
    # by the close at 5. The low at 1.5 is proved by the close at 6.
    prices = [0.0, 0.5, 2.0, 3.0, 2.2, 1.5, 4.0]
    candles = _line(prices)
    atr = np.ones(len(prices))
    swings = directional_change(candles, atr, 1.0, scale="micro")

    assert [(swing.direction, swing.pivot_price, swing.pivot_index, swing.confirm_index) for swing in swings] == [
        ("down", 0.0, 0, 2),
        ("up", 3.0, 3, 5),
        ("down", 1.5, 5, 6),
    ]
    assert swings[0].magnitude == pytest.approx(0.0)
    assert swings[0].duration_ms == 0
    assert swings[1].magnitude == pytest.approx(3.0)
    assert swings[1].duration_ms == 3 * 60_000
    assert swings[2].magnitude == pytest.approx(1.5)
    assert swings[2].duration_ms == 2 * 60_000
    assert swings[1].pivot_time_ms == int(candles.loc[3, "open_time_ms"])
    assert swings[1].confirmed_at_ms == int(candles.loc[5, "available_at_ms"])
    assert set(swings[0].record()) == {
        "scale",
        "direction",
        "pivot_price",
        "pivot_time_ms",
        "confirmed_at_ms",
        "magnitude",
        "duration_ms",
    }

    exact = directional_change(_line([0.0, 1.0]), np.ones(2), 1.0)
    assert len(exact) == 1
    assert exact[0].confirm_index == 1
    assert directional_change(_line([0.0, 0.5]), np.ones(2), 1.0) == ()
    assert directional_change(_line([0.0, -1.0]), np.ones(2), 1.0)[0].direction == "up"

    warmup = np.array([np.nan, np.nan, 1.0, 1.0])
    warmed = directional_change(_line([0.0, 0.0, 0.0, 2.0]), warmup, 1.0)
    assert [(swing.pivot_index, swing.confirm_index, swing.pivot_price) for swing in warmed] == [(0, 3, 0.0)]


def test_replay_hides_a_swing_until_its_confirmation_close():
    prices = [0.0, 0.5, 2.0, 3.0, 2.2, 1.5, 4.0, 4.0]
    candles = _line(prices)
    atr = np.ones(len(prices))
    full = directional_change(candles, atr, 1.0, scale="micro")
    assert full

    for swing in full:
        assert swing.confirmed_at_ms > swing.pivot_time_ms
        assert swing not in visible_swings(full, swing.pivot_time_ms)
        assert swing in visible_swings(full, swing.confirmed_at_ms)
        at_pivot_open = prefix_until(candles, swing.pivot_time_ms)
        early = directional_change(at_pivot_open, atr[: len(at_pivot_open)], 1.0, scale="micro")
        assert swing not in early
        assert early == visible_swings(full, swing.pivot_time_ms)

    for end in range(len(candles)):
        as_of = int(candles.loc[end, "available_at_ms"])
        replayed = directional_change(candles.iloc[: end + 1], atr[: end + 1], 1.0, scale="micro")
        assert replayed == visible_swings(full, as_of)
        assert all(swing.confirmed_at_ms <= as_of for swing in replayed)

    moved = candles.copy()
    moved.loc[moved.index[-1], "close"] = 100.0
    moved.loc[moved.index[-1], "high"] = 100.0
    revised = directional_change(moved, atr, 1.0, scale="micro")
    frozen = [swing for swing in full if swing.confirm_index < len(candles) - 1]
    assert revised[: len(frozen)] == tuple(frozen)
    assert full[1].pivot_price == pytest.approx(3.0)
    assert full[1] in revised


def test_same_bar_wick_does_not_become_the_next_extreme():
    # The high is confirmed from its own wick. The next down extreme is the
    # close, not the unordered low of that candle.
    rows = [(0.0, 0.0, 0.0), (2.0, 2.0, 2.0), (5.0, 3.0, 3.5), (3.5, 3.5, 3.5), (5.0, 5.0, 5.0)]
    candles = _ohlc(rows)
    atr = np.ones(len(rows))
    swings = DirectionalChange(1.0, "micro").detect(candles, atr)
    confirmed_low = swings[-1]
    assert confirmed_low.direction == "down"
    assert confirmed_low.pivot_price == pytest.approx(3.5)
    assert confirmed_low.pivot_index == 2


def test_scales_use_the_experimental_atr_thresholds():
    assert [(scale.name, scale.atr_multiple, scale.purpose) for scale in SCALES] == [
        ("micro", 1.0, "entry timing"),
        ("intermediate", 2.5, "trade management"),
        ("major", 5.0, "major trend detection"),
    ]
    prices = [0.0, 0.5, 2.0, 3.0, 2.2, 1.5, 4.0]
    candles = _line(prices)
    atr = np.ones(len(prices))
    book = detect_scales(candles, atr)
    counts = {result.name: len(result.swings) for result in book}
    assert counts == {"micro": 3, "intermediate": 1, "major": 0}
    assert book[1].swings[0].confirm_index == 3
    assert book[1].swings[0].scale == "intermediate"

    major = detect_scales(_line([0.0, 5.0]), np.ones(2))
    assert [len(result.swings) for result in major] == [1, 1, 1]
    assert major[2].atr_multiple == 5.0
    frame = swing_frame(book[0].swings)
    assert list(frame.columns) == list(SWING_COLUMNS)
    assert frame["scale"].tolist() == ["micro", "micro", "micro"]


def test_zigzag_reverses_by_a_fraction_of_the_extreme():
    candles = _line([100.0, 100.0, 112.0, 130.0, 114.0])
    swings = zigzag(candles, deviation=0.10)
    assert [(swing.direction, swing.pivot_price, swing.pivot_index, swing.confirm_index) for swing in swings] == [
        ("down", 100.0, 0, 2),
        ("up", 130.0, 3, 4),
    ]
    assert swings[1].magnitude == pytest.approx(30.0)
    assert swings[1].scale == "zigzag"
    assert ZigZag(0.10).name == "zigzag"
    with pytest.raises(StructureError):
        zigzag(candles, deviation=0)


def test_structure_rejects_a_broken_candle_series():
    candles = _line([1.0, 2.0, 3.0])
    atr = np.ones(3)
    broken = candles.copy()
    broken.loc[1, "high"] = 0.0
    with pytest.raises(StructureError):
        directional_change(broken, atr, 1.0)
    unordered = candles.iloc[::-1].reset_index(drop=True)
    with pytest.raises(StructureError):
        directional_change(unordered, atr, 1.0)
    with pytest.raises(StructureError):
        directional_change(candles, atr[:-1], 1.0)
    with pytest.raises(StructureError):
        DirectionalChange(True)


def _line(closes: list[float]) -> pd.DataFrame:
    return _ohlc([(price, price, price) for price in closes])


def _ohlc(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    count = len(rows)
    opens = np.arange(count, dtype=np.int64) * 60_000
    return pd.DataFrame(
        {
            "open_time_ms": opens,
            "available_at_ms": opens + 60_000,
            "high": [row[0] for row in rows],
            "low": [row[1] for row in rows],
            "close": [row[2] for row in rows],
        }
    )
