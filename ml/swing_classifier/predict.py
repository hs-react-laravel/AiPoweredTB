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
from ml.swing_classifier.features import add_maturity_features, regime_matrix
from ml.swing_classifier.features_contract import (
    BASE_SCALE_COLUMNS,
    DEFAULT_FEATURE_COLUMNS,
    classifier_feature_columns,
)
from ml.swing_classifier.hierarchical import (
    binary_two_column,
    blend_probabilities,
    combine_hierarchical,
    hierarchical_probabilities_staged,
    hierarchical_probabilities_v2,
)
from ml.swing_events import attach_prediction_sampling, event_config_from_swing_params
from structure.active_development import ACTIVE_DEVELOPMENT_COLUMNS

SWING_VERSION = "1.2.0"
SWING_NAME = "SmartBS Swing Classifier"

SCALE_COLUMNS = BASE_SCALE_COLUMNS + ACTIVE_DEVELOPMENT_COLUMNS
FEATURE_COLUMNS = DEFAULT_FEATURE_COLUMNS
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
        event_boosters: dict[str, lgb.Booster] | None = None,
        shape_boosters: dict[str, lgb.Booster] | None = None,
        event_iterations: dict[str, int] | None = None,
        shape_iterations: dict[str, int] | None = None,
        hierarchical_temperatures: dict[str, float] | None = None,
        hierarchical_blend: dict[str, float] | None = None,
        relation_high_boosters: dict[str, lgb.Booster] | None = None,
        relation_low_boosters: dict[str, lgb.Booster] | None = None,
        relation_high_iterations: dict[str, int] | None = None,
        relation_low_iterations: dict[str, int] | None = None,
        event_thresholds: dict[str, float] | None = None,
        staged_head_calibrators: dict[str, dict] | None = None,
        feature_columns: tuple[str, ...] | None = None,
        multi_horizon_artifacts: dict[str, dict] | None = None,
    ) -> None:
        self.feature_params = feature_params
        self.swing_params = swing_params
        self.feature_columns = tuple(feature_columns or classifier_feature_columns(swing_params))
        self.boosters = boosters
        self.temperatures = {name: float(value) for name, value in temperatures.items()}
        self.iterations = {name: int(value) for name, value in iterations.items()}
        self.horizons = {name: int(value) for name, value in horizons.items()}
        self.event_boosters = dict(event_boosters or {})
        self.shape_boosters = dict(shape_boosters or {})
        self.event_iterations = {name: int(value) for name, value in (event_iterations or {}).items()}
        self.shape_iterations = {name: int(value) for name, value in (shape_iterations or {}).items()}
        self.hierarchical_temperatures = {
            name: float(value) for name, value in (hierarchical_temperatures or {}).items()
        }
        self.hierarchical_blend = {name: float(value) for name, value in (hierarchical_blend or {}).items()}
        self.relation_high_boosters = dict(relation_high_boosters or {})
        self.relation_low_boosters = dict(relation_low_boosters or {})
        self.relation_high_iterations = {
            name: int(value) for name, value in (relation_high_iterations or {}).items()
        }
        self.relation_low_iterations = {name: int(value) for name, value in (relation_low_iterations or {}).items()}
        self.event_thresholds = {name: float(value) for name, value in (event_thresholds or {}).items()}
        self.staged_head_calibrators = dict(staged_head_calibrators or {})
        self.multi_horizon_artifacts = dict(multi_horizon_artifacts or {})
        self.report: dict | None = None

    def predict(self, candles: pd.DataFrame) -> pd.DataFrame:
        """One row per candle and trained scale, in time order.

        ``swing`` is the event with the highest probability. The probability
        columns sum to 1 on rows the model can score. A class that cannot
        follow the last confirmed swing is zero.
        """

        from ml.swing_classifier.train import point_in_time_all

        frames = []
        regime = regime_matrix(candles, getattr(self.swing_params, "regime_path", None))
        prepared = point_in_time_all(
            candles,
            self.feature_params,
            tuple(self.boosters),
            regime_probs=regime,
            swing_params=self.swing_params,
        )
        for name in self.boosters:
            frame = prepared[name]
            if getattr(self.swing_params, "maturity_features", True):
                frame = add_maturity_features(frame, self.horizons[name])
            matrix = frame.loc[:, list(self.feature_columns)].to_numpy(dtype=np.float64)
            ready = np.isfinite(matrix).all(axis=1)
            frame = frame.copy()
            frame["ready"] = ready & (frame["has_swing"].to_numpy(dtype=np.float64) >= 0.5)
            frame = attach_prediction_sampling(
                frame,
                event_config_from_swing_params(self.swing_params, self.horizons[name]),
            )
            score = ready & frame["predict_bar"].to_numpy(dtype=bool)
            probabilities = np.full((len(frame), len(CLASSES)), np.nan)
            if score.any():
                direction = frame.loc[score, "last_direction"].to_numpy(dtype=np.float64)
                raw = np.asarray(
                    self.boosters[name].predict(matrix[score], num_iteration=self.iterations[name]),
                    dtype=np.float64,
                )
                scaled = apply_temperature(raw, self.temperatures[name])
                flat = legal_mask(scaled, direction)
                blend_weight = float(self.hierarchical_blend.get(name, 0.0))
                event_model = self.event_boosters.get(name)
                shape_model = self.shape_boosters.get(name)
                variant = getattr(self.swing_params, "hierarchical_variant", "legacy")
                hierarchical_matrix = None
                if event_model is not None and variant == "D" and blend_weight > 0:
                    direction_model = self.shape_boosters.get(name)
                    if direction_model is not None:
                        from ml.swing_classifier.binary_calibration import calibrator_from_dict

                        cal = self.staged_head_calibrators.get(name) or {}
                        raw_hier, _, _ = hierarchical_probabilities_staged(
                            event_model,
                            self.event_iterations[name],
                            direction_model,
                            self.shape_iterations.get(name) or 1,
                            matrix[score],
                            direction,
                            event_calibrator=calibrator_from_dict(cal.get("event")),
                            direction_calibrator=calibrator_from_dict(cal.get("direction")),
                        )
                        temperature = float(self.hierarchical_temperatures.get(name, 1.0))
                        hierarchical_matrix = apply_temperature(raw_hier, temperature)
                elif event_model is not None and variant in ("B", "C") and blend_weight > 0:
                    split_relations = variant == "C"
                    raw_hier, _, _ = hierarchical_probabilities_v2(
                        event_model,
                        self.event_iterations[name],
                        shape_model,
                        self.shape_iterations.get(name),
                        self.relation_high_boosters.get(name),
                        self.relation_high_iterations.get(name),
                        self.relation_low_boosters.get(name),
                        self.relation_low_iterations.get(name),
                        matrix[score],
                        direction,
                        split_relations=split_relations,
                    )
                    temperature = float(self.hierarchical_temperatures.get(name, 1.0))
                    hierarchical_matrix = apply_temperature(raw_hier, temperature)
                elif event_model is not None and shape_model is not None and blend_weight > 0:
                    event_raw = binary_two_column(
                        event_model.predict(matrix[score], num_iteration=self.event_iterations[name])
                    )
                    shape_raw = binary_two_column(
                        shape_model.predict(matrix[score], num_iteration=self.shape_iterations[name])
                    )
                    temperature = float(self.hierarchical_temperatures.get(name, 1.0))
                    hierarchical_matrix = combine_hierarchical(
                        apply_temperature(event_raw, temperature),
                        apply_temperature(shape_raw, temperature),
                        direction,
                    )
                    hierarchical_matrix = legal_mask(hierarchical_matrix, direction)
                if hierarchical_matrix is not None:
                    probabilities[score] = blend_probabilities(flat, hierarchical_matrix, blend_weight)
                else:
                    probabilities[score] = flat
            chosen = np.array([""] * len(frame), dtype=object)
            if score.any():
                chosen[score] = np.asarray(CLASSES, dtype=object)[np.argmax(probabilities[score], axis=1)]
            payload = {
                "open_time_ms": frame["open_time_ms"].to_numpy(dtype=np.int64),
                "available_at_ms": frame["available_at_ms"].to_numpy(dtype=np.int64),
                "bar_index": frame["bar_index"].to_numpy(dtype=np.int64),
                "scale": name,
                "horizon": np.full(len(frame), self.horizons[name], dtype=np.int64),
                "last_relation": frame["last_relation"].to_numpy(dtype=object),
                "last_direction": frame["last_direction"].to_numpy(dtype=np.float64),
                "predict_bar": frame["predict_bar"].to_numpy(dtype=bool),
                "prediction_event": frame["prediction_event"].to_numpy(dtype=object),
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
        for name, booster in self.event_boosters.items():
            booster.save_model(str(path / f"{name}_event.txt"), num_iteration=self.event_iterations[name])
        variant = getattr(self.swing_params, "hierarchical_variant", "legacy")
        for name, booster in self.shape_boosters.items():
            iteration = self.shape_iterations[name]
            if variant == "D":
                booster.save_model(str(path / f"{name}_direction.txt"), num_iteration=iteration)
            else:
                booster.save_model(str(path / f"{name}_shape.txt"), num_iteration=iteration)
                booster.save_model(str(path / f"{name}_relation.txt"), num_iteration=iteration)
        for name, booster in self.relation_high_boosters.items():
            booster.save_model(
                str(path / f"{name}_relation_high.txt"),
                num_iteration=self.relation_high_iterations.get(name, 1),
            )
        for name, booster in self.relation_low_boosters.items():
            booster.save_model(
                str(path / f"{name}_relation_low.txt"),
                num_iteration=self.relation_low_iterations.get(name, 1),
            )
        from dataclasses import asdict

        payload = {
            "swing_version": SWING_VERSION,
            "swing_name": SWING_NAME,
            "feature_spec_version": spec_version(self.feature_params),
            "feature_params": asdict(self.feature_params),
            "swing_params": self.swing_params.to_dict(),
            "feature_columns": list(self.feature_columns),
            "class_order": list(CLASSES),
            "scales": list(self.boosters),
            "temperatures": self.temperatures,
            "iterations": self.iterations,
            "horizons": self.horizons,
            "event_iterations": self.event_iterations,
            "shape_iterations": self.shape_iterations,
            "hierarchical_temperatures": self.hierarchical_temperatures,
            "hierarchical_blend": self.hierarchical_blend,
            "relation_high_iterations": self.relation_high_iterations,
            "relation_low_iterations": self.relation_low_iterations,
            "event_thresholds": self.event_thresholds,
            "staged_head_calibrators": self.staged_head_calibrators,
            "probability": "temperature-scaled class probability after the legal transition mask",
        }
        (path / "swing.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if self.multi_horizon_artifacts:
            from ml.swing_classifier.multi_horizon.persist import save_scale_artifacts, write_manifest

            manifest = {
                scale: save_scale_artifacts(path, scale, artifacts)
                for scale, artifacts in self.multi_horizon_artifacts.items()
            }
            write_manifest(path, manifest)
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
        saved_columns = tuple(payload.get("feature_columns") or FEATURE_COLUMNS)
        if list(payload.get("class_order", [])) != list(CLASSES):
            raise SwingError("saved class order does not match this classifier")
        feature_params = FeatureParams(**payload["feature_params"])
        feature_params.validate()
        if spec_version(feature_params) != payload["feature_spec_version"]:
            raise SwingError("saved feature spec does not match these parameters")
        params = SwingParams.from_dict(payload["swing_params"])
        loaded_columns = classifier_feature_columns(params)
        if list(saved_columns) != list(loaded_columns):
            raise SwingError("saved feature columns do not match swing_params feature flags")
        scales = [str(name) for name in payload["scales"]]
        boosters = {name: lgb.Booster(model_file=str(path / f"{name}.txt")) for name in scales}
        event_boosters = {}
        shape_boosters = {}
        relation_high_boosters = {}
        relation_low_boosters = {}
        event_iterations = {}
        shape_iterations = {}
        relation_high_iterations = {
            name: int(value) for name, value in payload.get("relation_high_iterations", {}).items()
        }
        relation_low_iterations = {
            name: int(value) for name, value in payload.get("relation_low_iterations", {}).items()
        }
        for name in scales:
            event_path = path / f"{name}_event.txt"
            direction_path = path / f"{name}_direction.txt"
            shape_path = path / f"{name}_shape.txt"
            relation_path = path / f"{name}_relation.txt"
            if direction_path.is_file():
                relation_model_path = direction_path
            else:
                relation_model_path = shape_path if shape_path.is_file() else relation_path
            if event_path.is_file():
                event_boosters[name] = lgb.Booster(model_file=str(event_path))
                event_iterations[name] = int(payload.get("event_iterations", {}).get(name, 0)) or 1
            if event_path.is_file() and relation_model_path.is_file():
                shape_boosters[name] = lgb.Booster(model_file=str(relation_model_path))
                shape_iterations[name] = int(payload.get("shape_iterations", {}).get(name, 0)) or 1
            rel_high_path = path / f"{name}_relation_high.txt"
            rel_low_path = path / f"{name}_relation_low.txt"
            if rel_high_path.is_file():
                relation_high_boosters[name] = lgb.Booster(model_file=str(rel_high_path))
            if rel_low_path.is_file():
                relation_low_boosters[name] = lgb.Booster(model_file=str(rel_low_path))
        classifier = cls(
            feature_params,
            params,
            boosters,
            temperatures={name: float(payload["temperatures"][name]) for name in scales},
            iterations={name: int(payload["iterations"][name]) for name in scales},
            horizons={name: int(payload["horizons"][name]) for name in scales},
            event_boosters=event_boosters,
            shape_boosters=shape_boosters,
            event_iterations=event_iterations,
            shape_iterations=shape_iterations,
            hierarchical_temperatures={
                name: float(value) for name, value in payload.get("hierarchical_temperatures", {}).items()
            },
            hierarchical_blend={name: float(value) for name, value in payload.get("hierarchical_blend", {}).items()},
            relation_high_boosters=relation_high_boosters,
            relation_low_boosters=relation_low_boosters,
            relation_high_iterations=relation_high_iterations,
            relation_low_iterations=relation_low_iterations,
            event_thresholds={name: float(value) for name, value in payload.get("event_thresholds", {}).items()},
            staged_head_calibrators=dict(payload.get("staged_head_calibrators") or {}),
            feature_columns=saved_columns,
            multi_horizon_artifacts=_load_multi_horizon(path),
        )
        report_path = path / "swing_report.json"
        if report_path.is_file():
            classifier.report = json.loads(report_path.read_text(encoding="utf-8"))
        return classifier


def _load_multi_horizon(path: Path) -> dict[str, dict]:
    from ml.swing_classifier.multi_horizon.persist import load_scale_artifacts, read_manifest

    manifest = read_manifest(path)
    if not manifest:
        return {}
    return {scale: load_scale_artifacts(path, scale, spec) for scale, spec in manifest.items()}


def probability_frame(prediction: pd.DataFrame) -> pd.DataFrame:
    """Class probabilities with the display names used in the example chart."""

    renamed = {f"p_{name}": DISPLAY_NAMES[name] for name in CLASSES}
    columns = ["open_time_ms", "available_at_ms", "scale", "swing", *renamed]
    return prediction.loc[:, [column for column in columns if column in prediction.columns]].rename(columns=renamed)
