
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.structure_forecast.dataset import QUANTILES

from ml.swing_duration.dataset import (
    event_balanced_weights,
)


BASELINE_VERSION = "1.0.0"

AGE_BOUNDARIES = (
    0.5,
    1.0,
    1.5,
    2.0,
)

DURATION_TARGETS = {
    "pivot": "target_pivot_duration",
    "confirmation": "target_confirm_duration",
}


# =====================================================
# WEIGHTED QUANTILES
# =====================================================

def weighted_quantiles(
    values,
    quantiles=QUANTILES,
    weights=None,
):
    """
    Calculate empirical quantiles.

    When weights are provided, use the inverse
    weighted empirical cumulative distribution.

    Equal event weights prevent frequently
    repeated swings from dominating the baseline.
    """

    values = np.asarray(
        values, dtype=float
    ).reshape(-1)

    quantiles = np.asarray(
        quantiles, dtype=float
    )

    if values.size == 0:
        raise ValueError("Empty duration values")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite duration values")

    if (
        not np.isfinite(quantiles).all()
        or (quantiles < 0).any()
        or (quantiles > 1).any()
    ):
        raise ValueError("Invalid quantiles")

    if weights is None:

        return np.quantile(
            values,
            quantiles,
        )

    weights = np.asarray(
        weights, dtype=float
    ).reshape(-1)

    if len(weights) != len(values):
        raise ValueError("Weight length mismatch")

    if (
        not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Invalid weights")

    order = np.argsort(
        values,
        kind="stable",
    )

    values = values[order]
    weights = weights[order]

    cumulative = np.cumsum(weights)

    cumulative /= cumulative[-1]

    indices = np.searchsorted(
        cumulative,
        quantiles,
        side="left",
    )

    indices = np.clip(
        indices,
        0,
        len(values) - 1,
    )

    return values[indices]


# =====================================================
# AGE GROUPS
# =====================================================

def age_bucket(age_ratio):

    age = float(age_ratio)

    if not np.isfinite(age) or age < 0:
        return -1

    return int(
        np.searchsorted(
            AGE_BOUNDARIES,
            age,
            side="right",
        )
    )


# =====================================================
# DURATION BASELINE
# =====================================================

class DurationBaseline:

    def __init__(
        self,
        target: str,
        min_events: int = 30,
        event_balanced: bool = True,
    ):

        if target not in DURATION_TARGETS:
            raise ValueError("Unknown duration target")

        if min_events < 1:
            raise ValueError("Invalid minimum events")

        self.target = target

        self.target_column = (
            DURATION_TARGETS[target]
        )

        self.min_events = int(min_events)

        self.event_balanced = bool(
            event_balanced
        )

        self.groups = {}


    def _fit_group(self, frame):

        if frame.empty:
            return None

        unique_events = int(
            frame["event_id"].nunique()
        )

        if unique_events < self.min_events:
            return None

        y = frame[
            self.target_column
        ].to_numpy(dtype=float)

        weights = (
            event_balanced_weights(frame)
            if self.event_balanced
            else None
        )

        predictions = weighted_quantiles(
            values=y,
            quantiles=QUANTILES,
            weights=weights,
        )

        return {
            "samples": int(len(frame)),
            "unique_events": unique_events,
            "quantiles": predictions.tolist(),
        }


    def fit(self, frame):
        """
        Fit using training observations only.

        The caller must apply chronological
        training masks before calling fit().
        """

        required = [
            "event",
            "event_id",
            "event_direction",
            "dur_age_ratio",
            self.target_column,
        ]

        missing = [
            name
            for name in required
            if name not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        frame = frame.copy()

        y = frame[self.target_column]

        frame = frame.loc[
            frame["event"].eq(1)
            & frame["event_id"].ge(0)
            & frame["event_direction"].isin([-1, 1])
            & np.isfinite(y)
            & y.gt(0)
        ].copy()

        frame["_age_bucket"] = (
            frame["dur_age_ratio"]
            .map(age_bucket)
        )

        groups = {}

        global_group = self._fit_group(frame)

        if global_group is None:
            raise ValueError(
                "Insufficient unique training events"
            )

        groups["global"] = global_group

        # Direction-conditioned distributions.
        for direction in (-1, 1):

            subset = frame.loc[
                frame["event_direction"].eq(
                    direction
                )
            ]

            group = self._fit_group(subset)

            if group is not None:

                groups[
                    f"direction:{direction}"
                ] = group

        # Age-conditioned distributions.
        for bucket in range(5):

            subset = frame.loc[
                frame["_age_bucket"].eq(bucket)
            ]

            group = self._fit_group(subset)

            if group is not None:

                groups[
                    f"age:{bucket}"
                ] = group

        # Direction + age distributions.
        for direction in (-1, 1):

            for bucket in range(5):

                subset = frame.loc[
                    frame["event_direction"].eq(
                        direction
                    )
                    & frame["_age_bucket"].eq(
                        bucket
                    )
                ]

                group = self._fit_group(subset)

                if group is not None:

                    groups[
                        f"direction_age:"
                        f"{direction}:{bucket}"
                    ] = group

        self.groups = groups

        return self


    def predict(
        self,
        direction=None,
        age_ratio=None,
        mode="combined",
    ):
        """
        Return quantile predictions and
        the selected statistical group.

        Modes:
            global
            direction
            age
            combined

        direction must be available at
        prediction time, not a future label.
        """

        if "global" not in self.groups:
            raise RuntimeError(
                "Baseline has not been fitted"
            )

        if mode not in (
            "global",
            "direction",
            "age",
            "combined",
        ):
            raise ValueError("Unknown baseline mode")

        valid_direction = direction in (-1, 1)

        bucket = (
            age_bucket(age_ratio)
            if age_ratio is not None
            else -1
        )

        candidates = []

        if mode == "combined":

            if valid_direction and bucket >= 0:

                candidates.append(
                    f"direction_age:"
                    f"{int(direction)}:{bucket}"
                )

        if mode in ("direction", "combined"):

            if valid_direction:

                candidates.append(
                    f"direction:{int(direction)}"
                )

        if mode in ("age", "combined"):

            if bucket >= 0:

                candidates.append(
                    f"age:{bucket}"
                )

        candidates.append("global")

        for key in candidates:

            if key in self.groups:

                return (
                    np.asarray(
                        self.groups[key]["quantiles"],
                        dtype=float,
                    ),
                    key,
                )

        raise RuntimeError(
            "No baseline group available"
        )


    def predict_frame(
        self,
        frame,
        mode="global",
        direction_column=None,
    ):
        """
        Generate one quantile prediction per row.

        Direction is supplied explicitly by
        the caller when available.
        """

        predictions = np.empty(
            (len(frame), len(QUANTILES)),
            dtype=float,
        )

        selected_groups = []

        directions = (
            frame[direction_column].to_numpy()
            if direction_column is not None
            else [None] * len(frame)
        )

        ages = (
            frame["dur_age_ratio"].to_numpy()
            if "dur_age_ratio" in frame
            else [None] * len(frame)
        )

        for i, (direction, age) in enumerate(
            zip(directions, ages)
        ):

            prediction, group = self.predict(
                direction=direction,
                age_ratio=age,
                mode=mode,
            )

            predictions[i] = prediction

            selected_groups.append(group)

        return predictions, selected_groups


    def save(self, path):

        if "global" not in self.groups:
            raise RuntimeError("Baseline not fitted")

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = {
            "version": BASELINE_VERSION,
            "target": self.target,
            "min_events": self.min_events,
            "event_balanced": self.event_balanced,
            "quantiles": list(QUANTILES),
            "age_boundaries": list(AGE_BOUNDARIES),
            "groups": self.groups,
        }

        path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

        return path


    @classmethod
    def load(cls, path):

        payload = json.loads(
            Path(path).read_text(
                encoding="utf-8"
            )
        )

        if payload["version"] != BASELINE_VERSION:
            raise ValueError(
                "Incompatible baseline version"
            )

        if payload["quantiles"] != list(QUANTILES):
            raise ValueError(
                "Quantile contract mismatch"
            )

        if payload["age_boundaries"] != list(
            AGE_BOUNDARIES
        ):
            raise ValueError(
                "Age boundary contract mismatch"
            )

        model = cls(
            target=payload["target"],
            min_events=payload["min_events"],
            event_balanced=payload["event_balanced"],
        )

        model.groups = payload["groups"]

        return model


# =====================================================
# KAPLAN-MEIER SURVIVAL BASELINE
# =====================================================

class KaplanMeierBaseline:

    def __init__(self, horizon: int):

        if (
            not isinstance(horizon, (int, np.integer))
            or horizon <= 0
        ):
            raise ValueError("Invalid horizon")

        self.horizon = int(horizon)

        self.survival = None
        self.at_risk = None
        self.events = None
        self.censored = None


    def fit(self, durations, events):

        durations = np.asarray(
            durations,
            dtype=float,
        ).reshape(-1)

        events = np.asarray(
            events,
            dtype=float,
        ).reshape(-1)

        if len(durations) != len(events):
            raise ValueError("Length mismatch")

        if len(durations) == 0:
            raise ValueError("Empty survival data")

        if (
            not np.isfinite(durations).all()
            or (durations < 1).any()
            or (durations > self.horizon).any()
            or (
                durations != np.floor(durations)
            ).any()
        ):
            raise ValueError(
                "Invalid survival durations"
            )

        if not np.isin(events, [0, 1]).all():
            raise ValueError(
                "Invalid survival events"
            )

        durations = durations.astype(np.int64)

        events = events.astype(np.int8)

        size = self.horizon + 1

        event_counts = np.bincount(
            durations[events == 1],
            minlength=size,
        )

        censor_counts = np.bincount(
            durations[events == 0],
            minlength=size,
        )

        total_counts = (
            event_counts + censor_counts
        )

        at_risk = np.cumsum(
            total_counts[::-1]
        )[::-1]

        survival = np.full(
            size,
            np.nan,
            dtype=float,
        )

        survival[0] = 1.0

        for k in range(1, size):

            if at_risk[k] == 0:

                # If survival already reached zero,
                # it remains zero.
                if survival[k - 1] == 0:
                    survival[k] = 0.0

                # Otherwise, the remaining horizon
                # is unsupported by observations.
                continue

            hazard = (
                event_counts[k] / at_risk[k]
            )

            survival[k] = (
                survival[k - 1]
                * (1.0 - hazard)
            )

        self.survival = survival
        self.at_risk = at_risk
        self.events = event_counts
        self.censored = censor_counts

        return self


    def predict_survival(self):

        if self.survival is None:
            raise RuntimeError(
                "Survival baseline not fitted"
            )

        return self.survival.copy()


    def predict_event_probability(self):

        return 1.0 - self.predict_survival()


    def median_duration(self):
        """
        Return the first candle where
        event probability reaches 50%.

        Return None if the median cannot
        be estimated within the horizon.
        """

        survival = self.predict_survival()

        indices = np.flatnonzero(
            np.isfinite(survival)
            & (survival <= 0.5)
        )

        if len(indices) == 0:
            return None

        return int(indices[0])


    def report(self):

        survival = self.predict_survival()

        def serialize(values):

            return [
                float(value)
                if np.isfinite(value)
                else None
                for value in values
            ]

        return {
            "horizon": self.horizon,
            "samples": int(self.at_risk[0]),
            "observed_events": int(
                self.events.sum()
            ),
            "censored_observations": int(
                self.censored.sum()
            ),
            "median_duration": self.median_duration(),
            "survival": serialize(survival),
            "event_probability": serialize(
                1.0 - survival
            ),
            "at_risk": self.at_risk.tolist(),
            "events": self.events.tolist(),
            "censored": self.censored.tolist(),
        }
