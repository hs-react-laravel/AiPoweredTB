"""Rolling z-score.

The window ends on the current bar and needs a full set of finite values.
Population standard deviation (``ddof=0``) is the divisor. A zero-deviation
window is missing rather than infinite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_zscore(values: np.ndarray, window: int) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=np.float64))
    rolled = series.rolling(window, min_periods=window)
    mean = rolled.mean()
    std = rolled.std(ddof=0)
    scaled = (series - mean) / std
    return scaled.where(std > 0).to_numpy(dtype=np.float64)
