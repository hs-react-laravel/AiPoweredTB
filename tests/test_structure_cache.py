"""Structure cache fingerprint and round trip."""

import pandas as pd

from structure.structure_cache import cache_path, fingerprint, load, save


def test_structure_cache_round_trip(tmp_path):
    candles = pd.DataFrame(
        {
            "open_time_ms": [1, 2, 3],
            "available_at_ms": [2, 3, 4],
            "open": [1.0, 2.0, 3.0],
            "high": [1.1, 2.1, 3.1],
            "low": [0.9, 1.9, 2.9],
            "close": [1.0, 2.0, 3.0],
            "volume": [1.0, 1.0, 1.0],
        }
    )
    swings = {
        "micro": [{"pivot": 0, "confirm": 1, "price": 1.0, "direction": "up", "relation": "HH"}],
        "intermediate": [],
        "major": [],
    }
    path = cache_path(tmp_path, "binance", "usdm", "BTCUSDT", "15m")
    assert load(path, candles) is None
    save(path, candles, swings)
    assert load(path, candles) == swings
    changed = candles.copy()
    changed.loc[2, "close"] = 3.5
    assert load(path, changed) is None