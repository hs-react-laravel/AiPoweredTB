from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from features.spec import FeatureParams
from ml.swing_classifier.correctness.synthetic import synthetic_market_candles
from ml.swing_classifier.train import SwingParams
from ml.swing_events.dataset_cache import build_fingerprint, load_cached_datasets, save_cached_datasets
from structure.structure_cache import cache_path, load, save


@dataclass
class _ClassifierStub:
    feature_params: FeatureParams
    swing_params: SwingParams
    horizons: dict[str, int]


def run_a3() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def _check(name: str, ok: bool, detail: str = "") -> dict[str, Any]:
        return {"name": name, "passed": bool(ok), "detail": detail}

    candles = synthetic_market_candles({"count": 80, "seed": 11})
    swings = {
        "micro": [{"pivot": 0, "confirm": 1, "price": 1.0, "direction": "up", "relation": "HH"}],
        "intermediate": [],
        "major": [],
    }
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        structure_path = cache_path(Path(tmp), "binance", "usdm", "BTCUSDT", "15m")
        structure_path.parent.mkdir(parents=True, exist_ok=True)
        save(structure_path, candles, swings)
        changed = candles.copy()
        changed.loc[len(changed) - 1, "close"] = float(changed.loc[len(changed) - 1, "close"]) * 1.01
        checks.append(_check("structure cache invalidates on candle change", load(structure_path, changed) is None))

        stub = _ClassifierStub(
            feature_params=FeatureParams(norm_window=20, swing_left=1, swing_right=1),
            swing_params=SwingParams(regime_path=None),
            horizons={"micro": 7, "intermediate": 20, "major": 40},
        )
        datasets = {"micro": pd.DataFrame({"x": [1.0, 2.0]})}
        cache_dir = Path(tmp) / "swing_events"
        save_cached_datasets(datasets, candles, stub, cache_dir=cache_dir, min_completed_legs=5)
        loaded = load_cached_datasets(candles, stub, cache_dir=cache_dir, min_completed_legs=5)
        checks.append(_check("swing-events cache round trip", loaded is not None and "micro" in loaded))

        fp_base = build_fingerprint(candles, stub, min_completed_legs=5)
        fp_changed_spec = build_fingerprint(
            candles,
            _ClassifierStub(
                feature_params=FeatureParams(norm_window=25, swing_left=1, swing_right=1),
                swing_params=stub.swing_params,
                horizons=stub.horizons,
            ),
            min_completed_legs=5,
        )
        checks.append(
            _check(
                "feature spec change changes fingerprint",
                fp_base != fp_changed_spec,
            )
        )
        regime_stub = _ClassifierStub(
            feature_params=stub.feature_params,
            swing_params=SwingParams(regime_path="models/regime_detector"),
            horizons=stub.horizons,
        )
        fp_regime = build_fingerprint(candles, regime_stub, min_completed_legs=5)
        checks.append(
            _check(
                "regime path change changes fingerprint",
                fp_base != fp_regime,
            )
        )

    passed = all(row["passed"] for row in checks)
    return {"experiment_id": "1.3.0-A3", "passed": passed, "checks": checks}