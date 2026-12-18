from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from features.spec import FeatureParams
from ml.swing_classifier.correctness.synthetic import synthetic_market_candles
from ml.swing_classifier.train import assign_event_labels, point_in_time


def run_a2() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def _check(name: str, ok: bool, detail: str = "") -> dict[str, Any]:
        return {"name": name, "passed": bool(ok), "detail": detail}

    candles = synthetic_market_candles({"count": 420, "seed": 1})
    params = FeatureParams(norm_window=20, swing_left=1, swing_right=1)
    full = point_in_time(candles, params, "micro")
    prefix = point_in_time(candles.iloc[:300].reset_index(drop=True), params, "micro")
    columns = ["last_direction", "last_relation", "bars_since_swing", "ema_dist_z"]
    try:
        pd.testing.assert_frame_equal(full.loc[:250, columns], prefix.loc[:250, columns])
        checks.append(_check("prefix features stable under future candles", True))
    except AssertionError as exc:
        checks.append(_check("prefix features stable under future candles", False, str(exc)[:200]))

    checks.append(_check("next_type absent from point-in-time frame", "next_type" not in full.columns))

    next_type = np.array(["HH", "HH", "", "", "LL", "LL", "LL", "LL", "LL", "LL"], dtype=object)
    next_confirm = np.array([2, 2, 4, 4, 9, 9, 9, 9, 9, 9], dtype=np.int64)
    label, label_end = assign_event_labels(next_type, next_confirm, horizon=3, count=10)
    checks.append(_check("equal pivot row left unlabeled", label[2] == ""))
    checks.append(_check("horizon quiet becomes no_swing", label[4] == "no_swing" and label_end[4] == 7))

    ok_censored = label[9] == "" or label_end[9] > 9
    checks.append(_check("right-censored or unconfirmed tail unlabeled", ok_censored))

    passed = all(row["passed"] for row in checks)
    return {"experiment_id": "1.3.0-A2", "passed": passed, "checks": checks}