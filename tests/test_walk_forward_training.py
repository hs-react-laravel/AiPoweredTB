import numpy as np
import pandas as pd

from ml.swing_classifier.train import WalkForwardSplitBounds, _block_masks, _walk_forward_bar_boundaries


def _candles(n: int, start_ms: int = 1_000_000, step_ms: int = 60_000) -> pd.DataFrame:
    times = start_ms + np.arange(n, dtype=np.int64) * step_ms
    return pd.DataFrame(
        {
            "open_time_ms": times,
            "available_at_ms": times,
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
        }
    )


def test_walk_forward_bar_boundaries_align():
    frame = _candles(100)
    times = frame["open_time_ms"].to_numpy()
    split = WalkForwardSplitBounds(
        train_start_ms=int(times[10]),
        train_end_ms=int(times[50]),
        cal_end_ms=int(times[70]),
        test_start_ms=int(times[70]),
        test_end_ms=int(times[90]),
    )
    train_start, train_end, cal_end, test_end, cap = _walk_forward_bar_boundaries(times, 100, split)
    assert train_start == 10
    assert train_end == 50
    assert cal_end == 70
    assert test_end == 90
    assert cap >= 1


def test_block_masks_clip_test_window():
    bar = np.arange(20, dtype=np.int64)
    label = np.array(["HH"] * 20, dtype=object)
    label_end = bar + 1
    masks = _block_masks(
        bar,
        label,
        label_end,
        train_end=10,
        cal_end=15,
        validation_fraction=0.15,
        train_start=2,
        test_end_bar=18,
    )
    assert masks["test"].sum() == 2
    assert not masks["test"][:15].any()
    assert not masks["test"][18:].any()