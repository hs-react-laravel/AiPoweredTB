"""Chronological training and testing windows.

Each window trains on bars that close before its test block opens. The test
block is the next ``test_size`` bars, and the following window starts
``step`` bars later. ``step`` defaults to ``test_size``, so successive test
blocks abut. A smaller step overlaps the test blocks.

A rolling window keeps ``train_size`` bars. An expanding window keeps the
original train start and lengthens the training block by ``step`` after
each test. ``train_end`` and ``test_end`` are exclusive. The training
indices of a window stop where its test indices start.
"""

from __future__ import annotations

from dataclasses import dataclass

from research.errors import ResearchError, require_int


@dataclass(frozen=True)
class WalkForwardSplit:
    """One chronological train block followed by its test block."""

    index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def walk_forward(
    n_samples: int,
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
    expanding: bool = False,
) -> tuple[WalkForwardSplit, ...]:
    """Return every window that fits inside ``n_samples`` bars."""

    count = require_int("n_samples", n_samples, minimum=1)
    train = require_int("train_size", train_size, minimum=1)
    test = require_int("test_size", test_size, minimum=1)
    stride = test if step is None else require_int("step", step, minimum=1)
    if type(expanding) is not bool:
        raise ResearchError("expanding must be true or false")
    if train + test > count:
        raise ResearchError("the series is shorter than one training window and one test window")

    splits: list[WalkForwardSplit] = []
    if expanding:
        train_end = train
        while train_end + test <= count:
            splits.append(WalkForwardSplit(len(splits), 0, train_end, train_end, train_end + test))
            train_end += stride
    else:
        start = 0
        while start + train + test <= count:
            train_end = start + train
            splits.append(WalkForwardSplit(len(splits), start, train_end, train_end, train_end + test))
            start += stride
    return tuple(splits)
