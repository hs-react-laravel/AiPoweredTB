"""Normalization and candle-close rules."""

from data.availability import available_at_ms, is_available, latest_closed_open, timestamp_ms, to_epoch_ms
from data.schema import INTERVAL_MS, MAX_GAP_FILL_MS
from tests.candles import normalize_rows, raw_candle


def test_timestamp_units_and_close_rule():
    assert to_epoch_ms(1_577_836_800_000) == 1_577_836_800_000
    assert to_epoch_ms(1_577_836_800_000_000) == 1_577_836_800_000

    opened = timestamp_ms(2024, 1, 1, 0, 0)
    assert is_available(opened, "4h", timestamp_ms(2024, 1, 1, 3, 45)) is False
    assert is_available(opened, "4h", timestamp_ms(2024, 1, 1, 4, 0)) is True
    assert latest_closed_open("4h", timestamp_ms(2024, 1, 1, 3, 45)) == timestamp_ms(2023, 12, 31, 20, 0)
    assert latest_closed_open("4h", timestamp_ms(2024, 1, 1, 4, 0)) == opened
    assert latest_closed_open("1h", timestamp_ms(2024, 1, 1, 0, 15)) == timestamp_ms(2023, 12, 31, 23, 0)
    assert latest_closed_open("1h", timestamp_ms(2024, 1, 1, 1, 0)) == timestamp_ms(2024, 1, 1, 0, 0)
    step = INTERVAL_MS["4h"]
    as_of = timestamp_ms(2024, 1, 1, 4, 0)
    assert latest_closed_open("4h", as_of) == ((as_of - step) // step) * step


def test_duplicates_keep_the_latest_real_bar():
    opened = timestamp_ms(2024, 1, 1)
    first = raw_candle(opened, "1h", 10)
    second = raw_candle(opened, "1h", 12)
    synthetic = raw_candle(opened, "1h", 99)
    synthetic["is_synthetic"] = True
    frame, stats = normalize_rows([first, synthetic, second], "1h", now_ms=available_at_ms(opened, "1h"))
    assert stats.duplicate_rows_removed == 2
    assert len(frame) == 1
    assert frame.iloc[0]["close"] == 12
    assert bool(frame.iloc[0]["is_synthetic"]) is False


def test_unaligned_and_forming_bars_are_dropped():
    opened = timestamp_ms(2024, 1, 1)
    step = INTERVAL_MS["15m"]
    real = raw_candle(opened, "15m", 100)
    off_grid = raw_candle(opened + 60_000, "15m", 101)
    forming = raw_candle(opened + step, "15m", 102)
    now = available_at_ms(opened, "15m")
    frame, stats = normalize_rows([real, off_grid, forming], "15m", now_ms=now)
    assert stats.unaligned_rows_dropped == 1
    assert stats.forming_rows_dropped == 1
    assert list(frame["open_time_ms"]) == [opened]
    assert int(frame.iloc[0]["available_at_ms"]) == now


def test_short_gaps_are_flagged_and_long_gaps_stay_open():
    opened = timestamp_ms(2024, 1, 1)
    step = INTERVAL_MS["15m"]
    fill_bars = MAX_GAP_FILL_MS // step
    short_end = opened + (fill_bars + 1) * step
    long_end = opened + (fill_bars + 2) * step
    now = available_at_ms(long_end, "15m")

    filled, filled_stats = normalize_rows(
        [raw_candle(opened, "15m", 100), raw_candle(short_end, "15m", 110)],
        "15m",
        now_ms=now,
    )
    assert filled_stats.missing_candles_filled == fill_bars
    assert filled_stats.unfilled_gap_bars == 0
    assert len(filled) == fill_bars + 2
    synthetic = filled.loc[filled["is_synthetic"]]
    assert len(synthetic) == fill_bars
    assert set(synthetic["close"]) == {100}
    assert set(synthetic["volume"]) == {0}
    assert list(filled["open_time_ms"]) == [opened + i * step for i in range(fill_bars + 2)]

    holed, holed_stats = normalize_rows(
        [raw_candle(opened, "15m", 100), raw_candle(long_end, "15m", 110)],
        "15m",
        now_ms=now,
    )
    assert holed_stats.missing_candles_filled == 0
    assert holed_stats.unfilled_gap_bars == fill_bars + 1
    assert len(holed) == 2
    assert holed_stats.unfilled_gaps[0]["bars"] == fill_bars + 1
