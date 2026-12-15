"""Apply a trained swing classifier to closed candles.

Each scale has its own booster. The published probabilities are temperature
scaled and then restricted to the transitions that can follow the last
confirmed swing. Bars whose features are not ready stay missing.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features.spec import FeatureParams, spec_version
from ml.swing_classifier.calibrate import CLASSES, DISPLAY_NAMES, SwingError, apply_temperature, legal_mask
from ml.trend_scanner import PIPELINE_FEATURE_COLUMNS

SWING_VERSION = "1.0.0"
SWING_NAME = "SmartBS Swing Classifier"

SCALE_COLUMNS = (
    "structure_side",
    "structure_persistence",
    "structure_strength",
    "structure_bos",
    "structure_choch",
    "structure_retracement",
    "has_swing",
    "last_direction",
    "bars_since_swing",
    "leg_atr",
    "support_dist",
    "resistance_dist",
    "last_hh",
    "last_hl",
    "last_lh",
    "last_ll",
    "last_eh",
    "last_el",
)
FEATURE_COLUMNS = PIPELINE_FEATURE_COLUMNS + SCALE_COLUMNS
PROBABILITY_COLUMNS = tuple(f"p_{name}" for name in CLASSES)


class SwingClassifier:
    """One calibrated LightGBM classifier for each trained structure scale."""

    version = SWING_VERSION

    def __init__(
        self,
        feature_params: FeatureParams,
        swing_params,
        boosters: dict[str, lgb.Booster],
        *,
        temperatures: dict[str, float],
        iterations: dict[str, int],
        horizons: dict[str, int],
    ) -> None:
        self.feature_params = feature_params
        self.swing_params = swing_params
        self.boosters = boosters
        self.temperatures = {name: float(value) for name, value in temperatures.items()}
        self.iterations = {name: int(value) for name, value in iterations.items()}
        self.horizons = {name: int(value) for name, value in horizons.items()}
        self.report: dict | None = None

    def predict(self, candles: pd.DataFrame) -> pd.DataFrame:
        """One row per candle and trained scale, in time order.

        ``swing`` is the event with the highest probability. The probability
        columns sum to 1 on rows the model can score. A class that cannot
        follow the last confirmed swing is zero.
        """

        from ml.swing_classifier.train import point_in_time_all

        frames = []
        prepared = point_in_time_all(candles, self.feature_params, tuple(self.boosters))
        for name in self.boosters:
            frame = prepared[name]
            matrix = frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
            ready = np.isfinite(matrix).all(axis=1)
            probabilities = np.full((len(frame), len(CLASSES)), np.nan)
            if ready.any():
                raw = np.asarray(
                    self.boosters[name].predict(matrix[ready], num_iteration=self.iterations[name]),
                    dtype=np.float64,
                )
                scaled = apply_temperature(raw, self.temperatures[name])
                probabilities[ready] = legal_mask(scaled, frame.loc[ready, "last_direction"].to_numpy(dtype=np.float64))
            chosen = np.array([""] * len(frame), dtype=object)
            if ready.any():
                chosen[ready] = np.asarray(CLASSES, dtype=object)[np.argmax(probabilities[ready], axis=1)]
            payload = {
                "open_time_ms": frame["open_time_ms"].to_numpy(dtype=np.int64),
                "available_at_ms": frame["available_at_ms"].to_numpy(dtype=np.int64),
                "scale": name,
                "horizon": np.full(len(frame), self.horizons[name], dtype=np.int64),
                "last_relation": frame["last_relation"].to_numpy(dtype=object),
                "last_direction": frame["last_direction"].to_numpy(dtype=np.float64),
                "swing": chosen,
            }
            for index, column in enumerate(PROBABILITY_COLUMNS):
                payload[column] = probabilities[:, index]
            frames.append(pd.DataFrame(payload))
        if not frames:
            raise SwingError("the classifier has no trained scale")
        return pd.concat(frames, ignore_index=True)

    def save(self, directory: str | Path) -> Path:
        """Write one booster per scale, the contract, and the report when one is attached."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        for name, booster in self.boosters.items():
            booster.save_model(str(path / f"{name}.txt"), num_iteration=self.iterations[name])
        from dataclasses import asdict

        payload = {
            "swing_version": SWING_VERSION,
            "swing_name": SWING_NAME,
            "feature_spec_version": spec_version(self.feature_params),
            "feature_params": asdict(self.feature_params),
            "swing_params": self.swing_params.to_dict(),
            "feature_columns": list(FEATURE_COLUMNS),
            "class_order": list(CLASSES),
            "scales": list(self.boosters),
            "temperatures": self.temperatures,
            "iterations": self.iterations,
            "horizons": self.horizons,
            "probability": "temperature-scaled class probability after the legal transition mask",
        }
        (path / "swing.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if self.report is not None:
            from ml.swing_classifier.evaluate import render_report

            (path / "swing_report.json").write_text(json.dumps(self.report, indent=2) + "\n", encoding="utf-8")
            (path / "swing_report.md").write_text(render_report(self.report), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> SwingClassifier:
        from ml.swing_classifier.train import SwingParams

        path = Path(directory)
        payload = json.loads((path / "swing.json").read_text(encoding="utf-8"))
        if payload.get("swing_version") != SWING_VERSION:
            raise SwingError(f"swing classifier version {payload.get('swing_version')} is not {SWING_VERSION}")
        if list(payload.get("feature_columns", [])) != list(FEATURE_COLUMNS):
            raise SwingError("saved feature columns do not match this classifier")
        if list(payload.get("class_order", [])) != list(CLASSES):
            raise SwingError("saved class order does not match this classifier")
        feature_params = FeatureParams(**payload["feature_params"])
        feature_params.validate()
        if spec_version(feature_params) != payload["feature_spec_version"]:
            raise SwingError("saved feature spec does not match these parameters")
        params = SwingParams.from_dict(payload["swing_params"])
        scales = [str(name) for name in payload["scales"]]
        boosters = {name: lgb.Booster(model_file=str(path / f"{name}.txt")) for name in scales}
        classifier = cls(
            feature_params,
            params,
            boosters,
            temperatures={name: float(payload["temperatures"][name]) for name in scales},
            iterations={name: int(payload["iterations"][name]) for name in scales},
            horizons={name: int(payload["horizons"][name]) for name in scales},
        )
        report_path = path / "swing_report.json"
        if report_path.is_file():
            classifier.report = json.loads(report_path.read_text(encoding="utf-8"))
        return classifier


def probability_frame(prediction: pd.DataFrame) -> pd.DataFrame:
    """Class probabilities with the display names used in the example chart."""

    renamed = {f"p_{name}": DISPLAY_NAMES[name] for name in CLASSES}
    columns = ["open_time_ms", "available_at_ms", "scale", "swing", *renamed]
    return prediction.loc[:, [column for column in columns if column in prediction.columns]].rename(columns=renamed)
