"""Purging and embargo between chronological partitions.

A label at bar ``t`` with horizon ``h`` uses the close at ``t + h``. That
training row is purged when the label reaches the next partition:

```
t + h >= test_start and t < test_end
```

This is the same boundary the direction, trend, and sequence models already
use. Horizon ``0`` purges a row only when the row itself sits inside the
test interval.

The embargo is a buffer of bars on either side of the test interval.
Training rows inside that buffer whose labels do not already reach the test
are embargoed. Rows after the test interval are the right-hand buffer used
when a training set continues past the test fold. Walk-forward training
ends at the test open, so only the left-hand buffer is occupied there.

Purged and embargoed indices are removed from training. They are not added
to the test. A row is counted once: label overlap is a purge, and the
buffer counts only what the purge left behind.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.errors import ResearchError, require_fraction, require_int
from research.walk_forward import WalkForwardSplit, walk_forward


@dataclass(frozen=True)
class PurgedFold:
    """One walk-forward window after purge and embargo."""

    index: int
    train: np.ndarray
    test: np.ndarray
    purged: np.ndarray
    embargoed: np.ndarray
    train_start: int
    train_end: int
    test_start: int
    test_end: int


@dataclass(frozen=True)
class ChronologicalSplit:
    """Train, validation, and test with the overlap removed at each boundary."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    purged_train: np.ndarray
    purged_validation: np.ndarray
    embargoed_train: np.ndarray
    embargoed_validation: np.ndarray


def purge_and_embargo(
    train_index: np.ndarray,
    test_start: int,
    test_end: int,
    *,
    label_horizon: int,
    embargo: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return kept, purged, and embargoed copies of ``train_index``."""

    train = _index_array(train_index, "train_index")
    start = require_int("test_start", test_start, minimum=0)
    end = require_int("test_end", test_end, minimum=0)
    horizon = require_int("label_horizon", label_horizon, minimum=0)
    buffer = require_int("embargo", embargo, minimum=0)
    if start >= end:
        raise ResearchError("test_end must be greater than test_start")

    overlaps = (train < end) & (train + horizon >= start)
    if buffer > 0:
        band = ((train >= start - buffer) & (train < start)) | ((train >= end) & (train < end + buffer))
    else:
        band = np.zeros(train.shape, dtype=bool)
    embargo_mask = band & ~overlaps
    keep = ~overlaps & ~embargo_mask
    return train[keep].copy(), train[overlaps].copy(), train[embargo_mask].copy()


def purged_walk_forward(
    n_samples: int,
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
    expanding: bool = False,
    label_horizon: int = 0,
    embargo: int = 0,
) -> tuple[PurgedFold, ...]:
    """Walk forward, then drop overlapping labels and the embargo buffer."""

    horizon = require_int("label_horizon", label_horizon, minimum=0)
    buffer = require_int("embargo", embargo, minimum=0)
    windows = walk_forward(
        n_samples,
        train_size=train_size,
        test_size=test_size,
        step=step,
        expanding=expanding,
    )
    folds = tuple(_fold(window, horizon, buffer) for window in windows)
    return folds


def chronological_split(
    n_samples: int,
    *,
    train_fraction: float,
    validation_fraction: float,
    label_horizon: int,
    embargo: int = 0,
) -> ChronologicalSplit:
    """One prefix, one validation block, and a test tail.

    Cuts use the same truncation as the model trainers: ``int(n * fraction)``.
    Training rows are purged and embargoed against the validation block.
    Validation rows are purged and embargoed against the test block.
    """

    count = require_int("n_samples", n_samples, minimum=1)
    train_fraction = require_fraction("train_fraction", train_fraction)
    validation_fraction = require_fraction("validation_fraction", validation_fraction)
    horizon = require_int("label_horizon", label_horizon, minimum=0)
    buffer = require_int("embargo", embargo, minimum=0)
    if train_fraction + validation_fraction >= 1:
        raise ResearchError("train and validation fractions must leave a test block")
    train_end = int(count * train_fraction)
    validation_end = int(count * (train_fraction + validation_fraction))
    if not (0 < train_end < validation_end < count):
        raise ResearchError("the sample is too small for a train, validation, and test split")

    train, purged_train, embargoed_train = purge_and_embargo(
        np.arange(train_end, dtype=np.int64),
        train_end,
        validation_end,
        label_horizon=horizon,
        embargo=buffer,
    )
    validation, purged_validation, embargoed_validation = purge_and_embargo(
        np.arange(train_end, validation_end, dtype=np.int64),
        validation_end,
        count,
        label_horizon=horizon,
        embargo=buffer,
    )
    test = np.arange(validation_end, count, dtype=np.int64)
    if train.size == 0 or validation.size == 0 or test.size == 0:
        raise ResearchError("purging the label overlap removed a split; use a longer series or a shorter horizon")
    return ChronologicalSplit(
        train,
        validation,
        test,
        purged_train,
        purged_validation,
        embargoed_train,
        embargoed_validation,
    )


def _fold(window: WalkForwardSplit, horizon: int, embargo: int) -> PurgedFold:
    kept, purged, embargoed = purge_and_embargo(
        np.arange(window.train_start, window.train_end, dtype=np.int64),
        window.test_start,
        window.test_end,
        label_horizon=horizon,
        embargo=embargo,
    )
    if kept.size == 0:
        raise ResearchError(
            f"fold {window.index} has no training bars after purge and embargo; "
            "use a longer training window or a shorter horizon"
        )
    return PurgedFold(
        index=window.index,
        train=kept,
        test=np.arange(window.test_start, window.test_end, dtype=np.int64),
        purged=purged,
        embargoed=embargoed,
        train_start=window.train_start,
        train_end=window.train_end,
        test_start=window.test_start,
        test_end=window.test_end,
    )


def _index_array(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype == np.bool_:
        raise ResearchError(f"{name} must be one series of bar indices")
    if np.issubdtype(array.dtype, np.floating):
        if array.size and (not np.isfinite(array).all() or np.any(array != np.floor(array))):
            raise ResearchError(f"{name} must be whole bar indices")
    try:
        index = np.array(array, dtype=np.int64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ResearchError(f"{name} must be one series of bar indices") from exc
    if np.any(index < 0):
        raise ResearchError(f"{name} must be non-negative bar indices")
    return index
