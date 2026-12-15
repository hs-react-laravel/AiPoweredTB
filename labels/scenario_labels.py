"""Named outcome of the forward swing path.

The reversal phase already reached by swings confirmed at the decision bar
is carried forward. A bullish or bearish reversal that completes inside the
window is that scenario even when the third swing is still missing, because
the reversal itself confirmed. Otherwise a complete window is named from the
structure those swings leave behind, and a short window is ``censored``.
No future confirmation is ``no_swing``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from labels.duration_labels import duration_label_frame
from labels.excursion_labels import excursion_label_frame
from labels.magnitude_labels import magnitude_label_frame
from labels.sequence_labels import sequence_label_frame
from labels.swing_labels import Prepared, prepare, relation_at, swing_label_frame
from structure.classifier import pattern_name, regime, step_reversal
from structure.swing_geometry import Swing

SCENARIOS = (
    "no_swing",
    "censored",
    "bullish_reversal",
    "bearish_reversal",
    "bullish",
    "bearish",
    "unformed",
)
LABEL_COLUMNS = (
    "next_swing_type",
    "next_swing_direction",
    "next_swing_magnitude_atr",
    "next_swing_duration",
    "next_swing_price",
    "second_swing_type",
    "second_swing_magnitude_atr",
    "second_swing_duration",
    "third_swing_type",
    "third_swing_magnitude_atr",
    "third_swing_duration",
    "maximum_favorable_excursion",
    "maximum_adverse_excursion",
    "no_swing",
    "swing_sequence",
    "sequence_complete",
    "scenario",
    "swings_ahead",
    "censored",
    "next_pivot_unconfirmed",
    "label_end",
    "horizon",
)


def scenario_at(prepared: Prepared, window_index: int) -> str:
    """Scenario name for one decision bar."""

    window = prepared.windows[window_index]
    if window.no_swing:
        return "no_swing"
    phase = ""
    first = window.swing_indexes[0]
    for index in range(first):
        phase, _event = step_reversal(phase, relation_at(prepared.ordered, index))
    reversal = ""
    for index in window.swing_indexes:
        phase, event = step_reversal(phase, relation_at(prepared.ordered, index))
        if event and not reversal:
            reversal = event
    if reversal == "bullish":
        return "bullish_reversal"
    if reversal == "bearish":
        return "bearish_reversal"
    if window.censored:
        return "censored"
    high_relation = ""
    low_relation = ""
    last = window.swing_indexes[-1]
    for index in range(last + 1):
        swing = prepared.ordered[index]
        relation = relation_at(prepared.ordered, index)
        if swing.direction == "up" and relation:
            high_relation = relation
        elif swing.direction == "down" and relation:
            low_relation = relation
    return pattern_name(regime(high_relation, low_relation), "")


def scenario_label_frame(prepared: Prepared) -> pd.DataFrame:
    """One scenario name per candle."""

    names = [scenario_at(prepared, window.index) for window in prepared.windows]
    return pd.DataFrame({"scenario": np.array(names, dtype=object)})


def scenario_labels(candles: pd.DataFrame, swings: tuple[Swing, ...] | list[Swing]) -> pd.DataFrame:
    """Scenario labels for each closed candle."""

    return scenario_label_frame(prepare(candles, swings))


def future_structure_labels(
    candles: pd.DataFrame,
    atr: np.ndarray,
    swings: tuple[Swing, ...] | list[Swing],
) -> pd.DataFrame:
    """Historical label frame for future market-structure prediction.

    Row ``i`` is the label of candle ``i``. The columns are training targets.
    They are not prediction-time features: every swing in a row confirms
    after that row.
    """

    prepared = prepare(candles, swings, atr)
    frame = pd.concat(
        [
            swing_label_frame(prepared),
            magnitude_label_frame(prepared),
            duration_label_frame(prepared),
            sequence_label_frame(prepared),
            excursion_label_frame(prepared),
            scenario_label_frame(prepared),
        ],
        axis=1,
    )
    return frame.loc[:, list(LABEL_COLUMNS)].reset_index(drop=True)
