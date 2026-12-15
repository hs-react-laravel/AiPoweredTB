"""The three future swing types as one path.

Ranks keep their places, so a missing relation stays visible as an empty
segment. The path is complete only when all three swings confirmed and each
one has a same-side predecessor. A shorter path is the observed prefix, and
``sequence_complete`` stays false.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from labels.swing_labels import Prepared, prepare, relation_at
from structure.swing_geometry import Swing

SEQUENCE_COLUMNS = ("swing_sequence", "sequence_complete")


def sequence_label_frame(prepared: Prepared) -> pd.DataFrame:
    """Join the future relations in confirmation order."""

    sequences: list[str] = []
    complete: list[bool] = []
    for window in prepared.windows:
        types = [relation_at(prepared.ordered, index) for index in window.swing_indexes]
        sequences.append("-".join(types))
        complete.append(len(types) == 3 and all(types))
    return pd.DataFrame(
        {
            "swing_sequence": np.array(sequences, dtype=object),
            "sequence_complete": np.array(complete, dtype=bool),
        }
    )


def sequence_labels(candles: pd.DataFrame, swings: tuple[Swing, ...] | list[Swing]) -> pd.DataFrame:
    """Sequence labels for each closed candle."""

    return sequence_label_frame(prepare(candles, swings))
