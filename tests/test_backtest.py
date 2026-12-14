"""Event order, costs, intrabar ambiguity, and the RollE baseline."""

import math

import numpy as np
import pandas as pd
import pytest

from backtest import BACKTESTER_VERSION, BacktestError, Backtester, CostModel, RollE
from backtest.costs import execution_price, funding_times
from backtest.events import Signal
from backtest.report import summarize
from backtest.strategies.rolle import DENSITY_TAU, arm_marks, forward_flags, phase_letters
from data.availability import interval_ms, timestamp_ms
from data.errors import DataError

FLAT = CostModel(spread_bps=0, commission_bps=0, slippage_bps=0, funding_rate=0)


class Scripted:
    name = "script"
    version = "test"

    def __init__(self, signals: dict[int, Signal]) -> None:
        self.signals = signals

    def bind(self, candles: pd.DataFrame) -> None:
        del candles

    def on_close(self, index: int, bar) -> Signal | None:
        del bar
        return self.signals.get(index)


def test_target_stop_and_next_open_fill():
    signal = Signal("long", stop_distance=10, target_r=2, name="script")
    hit = _run(Scripted({0: signal}), [(100, 101, 99, 100), (100, 101, 99, 100), (100, 130, 95, 110)])
    assert hit.summary["backtester"] == "SmartBS Backtester v1"
    assert hit.summary["version"] == BACKTESTER_VERSION
    assert hit.summary["final_equity"] == pytest.approx(10_200)
    assert hit.summary["expectancy"] == pytest.approx(200)
    assert hit.summary["max_drawdown"] == pytest.approx(0)
    assert hit.trades.iloc[0]["exit_reason"] == "target"
    assert hit.trades.iloc[0]["r_multiple"] == pytest.approx(2)
    assert hit.fills.iloc[0]["time_ms"] == hit.equity.iloc[1]["open_time_ms"]
    assert hit.fills.iloc[0]["price"] == pytest.approx(100)
    assert hit.fills.iloc[0]["reason"] == "entry"
    assert int((hit.fills["time_ms"] == hit.equity.iloc[0]["open_time_ms"]).sum()) == 0

    stopped = _run(Scripted({0: signal}), [(100, 500, 99, 100), (100, 101, 99, 100), (100, 101, 80, 90)])
    assert stopped.summary["final_equity"] == pytest.approx(9_900)
    assert stopped.summary["max_drawdown"] == pytest.approx(-0.01)
    assert stopped.trades.iloc[0]["exit_reason"] == "stop"
    assert stopped.fills.iloc[0]["price"] == pytest.approx(100)

    short = _run(
        Scripted({0: Signal("short", stop_distance=10, target_r=1)}),
        [(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 90, 95)],
    )
    assert short.summary["final_equity"] == pytest.approx(10_100)
    assert short.trades.iloc[0]["side"] == "short"
    assert short.equity.iloc[1]["position_qty"] == pytest.approx(-10)
    assert short.equity.iloc[1]["exposure"] < 0


def test_intrabar_ambiguity_and_partial_exits():
    signal = Signal("long", stop_distance=10, target_r=2)
    both = [(100, 101, 99, 100), (100, 101, 99, 100), (100, 130, 80, 100)]
    worst = _run(Scripted({0: signal}), both, CostModel(0, 0, 0, 0, ambiguity="worst"))
    best = _run(Scripted({0: signal}), both, CostModel(0, 0, 0, 0, ambiguity="best"))
    near_stop = _run(Scripted({0: signal}), both, CostModel(0, 0, 0, 0, ambiguity="open_proximity"))
    assert worst.summary["final_equity"] == pytest.approx(9_900)
    assert best.summary["final_equity"] == pytest.approx(10_200)
    assert near_stop.summary["final_equity"] == pytest.approx(9_900)

    nearer_target = [(100, 101, 99, 100), (100, 101, 99, 100), (115, 130, 80, 110)]
    proximity = _run(Scripted({0: signal}), nearer_target, CostModel(0, 0, 0, 0, ambiguity="open_proximity"))
    assert proximity.trades.iloc[0]["exit_reason"] == "target"
    assert proximity.summary["final_equity"] == pytest.approx(10_200)

    gapped = _run(Scripted({0: signal}), [(100, 101, 99, 100), (100, 101, 99, 100), (85, 86, 84, 85)])
    assert gapped.trades.iloc[0]["exit_reason"] == "gap"
    assert gapped.trades.iloc[0]["net_pnl"] == pytest.approx(-150)
    assert gapped.fills.iloc[-1]["time_ms"] == gapped.equity.iloc[-1]["open_time_ms"]

    partial = Signal("long", 10, 2, partial_fraction=0.5, partial_r=1)
    scaled = _run(Scripted({0: partial}), [(100, 101, 99, 100), (100, 101, 99, 100), (100, 130, 95, 110)])
    assert scaled.summary["final_equity"] == pytest.approx(10_150)
    assert scaled.trades.iloc[0]["r_multiple"] == pytest.approx(1.5)
    assert list(scaled.fills["reason"]) == ["entry", "partial", "target"]
    assert scaled.fills.iloc[1]["qty"] == pytest.approx(5)

    skipped = _run(Scripted({0: partial}), [(100, 101, 99, 100), (100, 101, 99, 100), (100, 130, 80, 100)])
    assert skipped.summary["final_equity"] == pytest.approx(9_900)
    assert list(skipped.fills["reason"]) == ["entry", "stop"]

    runner = [(100, 101, 99, 100), (100, 101, 99, 100), (104, 130, 80, 100)]
    mixed = _run(Scripted({0: partial}), runner, CostModel(0, 0, 0, 0, ambiguity="open_proximity"))
    assert mixed.summary["final_equity"] == pytest.approx(10_000)
    assert list(mixed.fills["reason"]) == ["entry", "partial", "stop"]


def test_costs_funding_and_ignored_second_signal():
    wide = CostModel(spread_bps=100, slippage_bps=50, commission_bps=0, funding_rate=0)
    assert execution_price(100, "long", "entry", wide) == pytest.approx(101)
    assert execution_price(100, "long", "exit", wide) == pytest.approx(99)
    assert execution_price(100, "short", "entry", wide) == pytest.approx(99)

    charged = _run(
        Scripted({0: Signal("long", 10, 2)}),
        [(100, 101, 99, 100), (100, 101, 99, 100), (100, 130, 95, 110)],
        CostModel(0, 10, 0, 0),
    )
    assert charged.summary["final_equity"] == pytest.approx(10_197.8)
    assert charged.summary["fees"] == pytest.approx(2.2)

    marked = _run(
        Scripted({0: Signal("long", 10, 2)}),
        [(100, 101, 99, 100), (100, 100, 99, 100)],
        CostModel(spread_bps=100, commission_bps=0, slippage_bps=0, funding_rate=0),
    )
    assert marked.equity.iloc[1]["equity"] == pytest.approx(9_990)
    assert marked.fills.iloc[0]["price"] == pytest.approx(100.5)

    start = timestamp_ms(2024, 1, 1, 22)
    held = _run(
        Scripted({0: Signal("long", 10, 2)}),
        [(100, 101, 99, 100), (100, 101, 99, 100)],
        CostModel(0, 0, 0, funding_rate=0.0001),
        start=start,
    )
    assert held.summary["funding"] == pytest.approx(-0.1)
    assert held.summary["final_equity"] == pytest.approx(9_999.9)
    assert any(event.kind == "funding" for event in held.events)

    flat = _run(
        Scripted({0: Signal("long", 10, 2)}),
        [(100, 101, 99, 100), (100, 101, 80, 90)],
        CostModel(0, 0, 0, funding_rate=0.0001),
        start=start,
    )
    assert flat.summary["funding"] == pytest.approx(0)
    assert not any(event.kind == "funding" for event in flat.events)

    crowded = _run(
        Scripted({0: Signal("long", 10, 2), 1: Signal("short", 10, 2)}),
        [(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100), (100, 130, 95, 110)],
    )
    assert crowded.summary["trade_count"] == 1
    assert list(crowded.fills["action"]) == ["entry", "exit"]

    expired = _run(Scripted({0: Signal("long", 10, 1)}), [(100, 101, 99, 100)])
    assert expired.summary["trade_count"] == 0
    assert any(event.kind == "expire" for event in expired.events)
    assert expired.fills.empty


def test_prefix_matches_the_full_run_and_reports_expectancy():
    candles = _frame([(100, 101, 99, 100), (100, 101, 99, 100), (100, 130, 95, 110), (110, 112, 108, 111)])
    strategy = Scripted({0: Signal("long", 10, 2)})
    full = Backtester(strategy, costs=FLAT).run(candles)
    prefix = Backtester(strategy, costs=FLAT).run(candles.iloc[:2])
    pd.testing.assert_frame_equal(prefix.equity, full.equity.iloc[:2], check_exact=True)

    summary = summarize(
        pd.DataFrame({"equity": [100.0, 80.0, 90.0], "exposure": [0.0, 1.0, -0.5], "drawdown": [0.0, -0.2, -0.1]}),
        pd.DataFrame({"net_pnl": [10.0, -5.0, 5.0], "r_multiple": [1.0, -0.5, 0.5], "fees": [1.0, 1.0, 1.0], "funding": [0.0, 0.0, -0.2]}),
        initial_equity=100,
        backtester="SmartBS Backtester v1",
        version="1.0.0",
        strategy="script",
        strategy_version="test",
        ambiguity="worst",
    )
    assert summary["max_drawdown"] == pytest.approx(-0.2)
    assert summary["expectancy"] == pytest.approx(10 / 3)
    assert summary["expectancy_r"] == pytest.approx(1 / 3)
    assert summary["win_rate"] == pytest.approx(2 / 3)
    assert summary["avg_exposure"] == pytest.approx(0.5)
    assert summary["funding"] == pytest.approx(-0.2)

    open_ms = timestamp_ms(2024, 1, 1, 23, 45)
    close_ms = timestamp_ms(2024, 1, 2, 0, 0)
    assert funding_times(open_ms, close_ms, 8 * 60 * 60 * 1000) == [close_ms]
    assert funding_times(close_ms, close_ms + 15 * 60 * 1000, 8 * 60 * 60 * 1000) == []

    empty = Backtester(Scripted({}), costs=FLAT).run(candles.iloc[:0])
    assert empty.equity.empty
    assert math.isnan(empty.summary["expectancy"])
    with pytest.raises(BacktestError, match="positive-price"):
        _run(Scripted({}), [(100, 90, 95, 100)])
    assert issubclass(BacktestError, DataError)


def test_rolle_arm_is_causal_and_runs_in_the_engine():
    labels = ["bull", "bull", "bull", "mixed"]
    high = np.array([5.0, 4.0, 6.0, 7.0])
    low = np.array([4.0, 3.0, 3.5, 2.0])
    fwd_h, fwd_l = forward_flags(high, low, labels)
    assert list(fwd_h) == [True, False, True, True]
    assert list(fwd_l) == [True, True, False, True]
    later = forward_flags(np.array([5.0, 4.0, 6.0, 1.0]), low, labels)
    assert list(fwd_h[:3]) == list(later[0][:3])
    assert list(fwd_l[:3]) == list(later[1][:3])

    letters = phase_letters(fwd_h, fwd_l, labels)
    # Bar 0 prints both sides, so its density score is 0 and the letter is C.
    # Bar 1 is an exclusive low. Bull opposite mass over two bars is 0.5, below 0.25 same-side, so C.
    assert letters[0] == "C"
    assert DENSITY_TAU == 0.25
    assert letters[1] == "C"
    assert letters[3] == ""

    bullish = phase_letters(
        np.array([True, True, True]),
        np.array([True, False, False]),
        ["bull", "bull", "bull"],
    )
    assert bullish[1] == "T"

    marks = arm_marks(
        labels,
        np.array([False, False, False, False]),
        np.array([True, False, False, False]),
        ["C", "T", "T", ""],
        np.array([9.0, 12.0, 12.0, 12.0]),
        np.array([9.0, 13.0, 13.0, 13.0]),
        np.array([10.0, 10.0, 10.0, 10.0]),
    )
    assert marks == ["R1", None, "T1", None]

    refreshed = arm_marks(
        ["bull", "bull"],
        np.array([False, False]),
        np.array([True, True]),
        ["C", "C"],
        np.array([9.0, 9.0]),
        np.array([9.0, 9.0]),
        np.array([10.0, 10.0]),
    )
    assert refreshed == ["R1", "R1"]

    frame = _walk(450)
    rolle = RollE()
    rolle.bind(frame)
    earlier = RollE()
    earlier.bind(frame.iloc[:420])
    assert earlier._signals == rolle._signals[:420]

    changed = frame.copy()
    changed.loc[changed.index[-1], "close"] += 1_000
    changed.loc[changed.index[-1], "high"] += 1_000
    moved = RollE()
    moved.bind(changed)
    assert moved._signals[:-1] == rolle._signals[:-1]

    result = Backtester(RollE(), costs=FLAT).run(frame)
    assert result.summary["strategy"] == "rolle"
    assert result.summary["strategy_version"] == "1.0.0"
    assert len(result.equity) == len(frame)
    assert result.summary["bars"] == len(frame)


def _run(strategy, ohlc, costs: CostModel = FLAT, start: int | None = None) -> object:
    return Backtester(strategy, costs=costs).run(_frame(ohlc, start=start))


def _frame(ohlc, start: int | None = None, timeframe: str = "1h") -> pd.DataFrame:
    step = interval_ms(timeframe)
    opened = timestamp_ms(2024, 1, 1) if start is None else start
    rows = []
    for index, (open_, high, low, close) in enumerate(ohlc):
        open_ms = opened + index * step
        rows.append(
            {
                "open_time_ms": open_ms,
                "available_at_ms": open_ms + step,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
            }
        )
    return pd.DataFrame(rows)


def _walk(count: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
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
        }
    )
