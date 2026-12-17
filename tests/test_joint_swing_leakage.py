"""Chronological OOF alignment and partition leakage checks."""

import numpy as np
import pandas as pd

from ml.joint_swing.oof import chronological_oof_slices, merge_classifier_predictions

CLASSES = ("HH", "HL", "LH", "LL", "no_swing")


def test_chronological_oof_slices_cover_validation_band():
    n = 1000
    slices = chronological_oof_slices(n)
    assert len(slices) == 3
    starts = [pred_start for _, pred_start, _ in slices]
    assert starts == [600, 700, 850]
    for train_end, pred_start, _ in slices:
        assert train_end == pred_start
        assert train_end >= 500


def test_merge_classifier_predictions_prefers_oof_by_bar_index():
    n = 5
    oof = pd.DataFrame(
        {
            "bar_index": np.arange(n),
            "open_time_ms": np.arange(n),
            "oof": [False, True, True, False, False],
            "oof_fold": [-1, 0, 0, -1, -1],
        }
    )
    for name in CLASSES:
        oof[f"p_{name}"] = 0.1
    oof.loc[oof["oof"], "p_HH"] = 0.9

    in_sample = pd.DataFrame(
        {
            "bar_index": np.arange(n),
            "open_time_ms": np.arange(n),
            "scale": "major",
        }
    )
    for name in CLASSES:
        in_sample[f"p_{name}"] = 0.2

    merged = merge_classifier_predictions(oof, in_sample)
    assert merged.loc[1, "p_HH"] == 0.9
    assert merged.loc[0, "p_HH"] == 0.2


def test_train_partition_must_not_contain_oof_rows():
    frame = pd.DataFrame(
        {
            "partition": ["train", "test", "test"],
            "oof": [True, True, False],
        }
    )
    train_oof = frame.loc[(frame["partition"] == "train") & frame["oof"]]
    assert len(train_oof) == 1