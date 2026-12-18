"""Swing-event dataset cache manifest and invalidation."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from features.spec import FeatureParams
from ml.swing_events.dataset_cache import (
    CACHE_VERSION,
    build_fingerprint,
    build_swing_event_datasets,
    load_cached_datasets,
    load_or_build_datasets,
    save_cached_datasets,
)
from ml.swing_classifier.train import SwingParams


def _market(count: int, seed: int) -> pd.DataFrame:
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
    step = 900_000
    opens = 1_577_750_400_000 + np.arange(count) * step
    return pd.DataFrame(
        {
            "open_time_ms": opens,
            "available_at_ms": opens + step,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(1.0, 4.0, count),
        }
    )


@pytest.fixture
def candles():
    return _market(400, seed=11)


@dataclass
class _ClassifierStub:
    feature_params: FeatureParams
    swing_params: SwingParams
    horizons: dict


@pytest.fixture
def classifier_stub():
    return _ClassifierStub(
        feature_params=FeatureParams(norm_window=20, swing_left=1, swing_right=1),
        swing_params=SwingParams(
            scales=("micro",),
            regime_path=None,
            hierarchical=False,
        ),
        horizons={"micro": 9},
    )


def test_cache_round_trip(tmp_path, candles, classifier_stub):
    built = build_swing_event_datasets(
        candles,
        classifier_stub,
        min_completed_legs=3,
    )
    assert "micro" in built
    assert "predict_bar" in built["micro"].columns
    assert "swing_label" in built["micro"].columns
    assert "duration_features_ready" in built["micro"].columns

    save_cached_datasets(
        built,
        candles,
        classifier_stub,
        cache_dir=tmp_path,
        min_completed_legs=3,
    )

    loaded = load_cached_datasets(
        candles,
        classifier_stub,
        cache_dir=tmp_path,
        min_completed_legs=3,
    )
    assert loaded is not None
    pd.testing.assert_frame_equal(loaded["micro"], built["micro"])

    changed = candles.copy()
    changed.loc[changed.index[-1], "close"] = float(changed["close"].iloc[-1]) * 1.05
    assert load_cached_datasets(changed, classifier_stub, cache_dir=tmp_path, min_completed_legs=3) is None


def test_load_or_build_uses_cache_without_recompute(tmp_path, candles, classifier_stub, monkeypatch):
    calls = {"build": 0}

    def counted_build(*args, **kwargs):
        calls["build"] += 1
        return build_swing_event_datasets(*args, **kwargs)

    monkeypatch.setattr(
        "ml.swing_events.dataset_cache.build_swing_event_datasets",
        counted_build,
    )

    first = load_or_build_datasets(
        candles,
        classifier_stub,
        cache_dir=tmp_path,
        min_completed_legs=3,
    )
    assert calls["build"] == 1
    second = load_or_build_datasets(
        candles,
        classifier_stub,
        cache_dir=tmp_path,
        min_completed_legs=3,
    )
    assert calls["build"] == 1
    assert len(second["micro"]) == len(first["micro"])


def test_fingerprint_tracks_event_config(tmp_path, candles, classifier_stub):
    fp_a = build_fingerprint(candles, classifier_stub, min_completed_legs=3)
    assert fp_a["cache_version"] == CACHE_VERSION
    classifier_stub.swing_params = SwingParams(
        scales=("micro",),
        regime_path=None,
        event_sampling=False,
        hierarchical=False,
    )
    fp_b = build_fingerprint(candles, classifier_stub, min_completed_legs=3)
    assert fp_a != fp_b