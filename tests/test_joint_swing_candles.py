import pandas as pd

from ml.joint_swing.candles import filter_recent_candles
from ml.joint_swing.config import BARS_PER_DAY


def test_filter_recent_candles_keeps_tail_window():
    n = 100 * BARS_PER_DAY
    candles = pd.DataFrame({"open_time_ms": [i * 900_000 for i in range(n)]})
    out = filter_recent_candles(candles, 90)
    assert len(out) == 90 * BARS_PER_DAY