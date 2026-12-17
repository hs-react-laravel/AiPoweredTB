"""Fusion weight optimization on synthetic OOF rows."""

import pandas as pd

from ml.joint_swing.fusion_train import optimize_fusion_weight


def _synthetic_frame() -> pd.DataFrame:
    rows = []
    for realized, clf_event, surv_event, p_high in (
        ("HIGH", 0.9, 0.2, 0.85),
        ("LOW", 0.85, 0.3, 0.15),
        ("NO_EVENT", 0.1, 0.1, 0.2),
    ) * 40:
        p_low = 1.0 - p_high - (1.0 - clf_event)
        p_low = max(0.05, p_low)
        p_no = 1.0 - p_high - p_low
        rows.append(
            {
                "partition": "calibration",
                "realized_family": realized,
                "classifier_event_probability": clf_event,
                "survival_event_probability": surv_event,
                "p_HH": p_high * 0.6,
                "p_LH": p_high * 0.4,
                "p_HL": p_low * 0.5,
                "p_LL": p_low * 0.5,
                "p_no_swing": p_no,
            }
        )
    return pd.DataFrame(rows)


def test_optimize_fusion_weight_prefers_classifier_on_synthetic_data():
    report = optimize_fusion_weight(_synthetic_frame())
    assert report["classifier_weight"] >= 0.7
    assert report["calibration_log_loss"] <= report["survival_only_log_loss"]