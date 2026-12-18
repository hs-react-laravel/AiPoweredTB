"""Synthetic candles used by fixed comparison datasets (1.3.0-A4)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def synthetic_market_candles(spec: dict[str, Any]) -> pd.DataFrame:
    count = int(spec["count"])
    seed = int(spec.get("seed", 0))
    start = int(spec.get("start_open_time_ms", 1_577_750_400_000))
    step = int(spec.get("step_ms", 900_000))
    rng = np.random.default_rng(seed)
    close = np.empty(count)
    price = 30_000.0
    for index in range(count):
        block = (index // 30) % 4
        if block == 3:
            drift, shock = 0.0, 0.0004
        else:
            drift, shock = (0.003, -0.003, 0.0015)[block], 0.0008
        price *= math.exp(drift + float(rng.normal(0.0, shock)))
        close[index] = price
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.002, count))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.002, count))
    opens = start + np.arange(count, dtype=np.int64) * step
    return pd.DataFrame(
        {
            "open_time_ms": opens,
            "available_at_ms": opens + step,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(10.0, 100.0, count),
        }
    )