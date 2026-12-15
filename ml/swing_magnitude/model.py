
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ml.structure_forecast.dataset import (
    QUANTILES,
    chronological_masks,
    feature_matrix,
)


class QuantileModel:
    def __init__(self):
        self.models = {}
        self.correction = 0.0

    def fit(self, x_train, y_train, x_val, y_val):
        if len(y_train) < 100 or len(y_val) < 30:
            raise ValueError("Insufficient training samples")

        for q in QUANTILES:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=500,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=80,
                reg_lambda=2.0,
                random_state=7,
                verbosity=-1,
                n_jobs=-1,
            )

            model.fit(
                x_train,
                y_train,
                eval_set=[(x_val, y_val)],
                callbacks=[
                    lgb.early_stopping(40, verbose=False)
                ],
            )

            self.models[q] = model.booster_

        return self

    def predict(self, x, calibrated=True):
        values = np.column_stack([
            self.models[q].predict(x)
            for q in QUANTILES
        ])

        # Prevent crossing quantiles.
        values = np.sort(values, axis=1)

        if calibrated:
            values[:, 0] -= self.correction
            values[:, -1] += self.correction

        return values

    def calibrate(self, x, y, coverage=0.80):
        if len(y) < 30:
            raise ValueError("Insufficient calibration samples")

        pred = self.predict(x, calibrated=False)

        scores = np.maximum(
            pred[:, 0] - y,
            y - pred[:, -1],
        )

        level = min(
            1.0,
            np.ceil((len(y) + 1) * coverage) / len(y),
        )

        self.correction = max(
            0.0,
            float(np.quantile(
                scores, level, method="higher"
            )),
        )

    def evaluate(self, x, y, baseline):
        pred = self.predict(x)
        raw = self.predict(x, calibrated=False)

        losses = {}
        baseline_losses = {}

        for j, q in enumerate(QUANTILES):
            error = y - raw[:, j]
            base_error = y - baseline[j]

            losses[str(q)] = float(np.mean(
                np.maximum(q * error, (q - 1) * error)
            ))

            baseline_losses[str(q)] = float(np.mean(
                np.maximum(
                    q * base_error,
                    (q - 1) * base_error,
                )
            ))

        model_loss = np.mean(list(losses.values()))
        base_loss = np.mean(list(baseline_losses.values()))

        return {
            "samples": int(len(y)),
            "median_mae": float(
                np.mean(np.abs(y - pred[:, 2]))
            ),
            "coverage_80": float(np.mean(
                (y >= pred[:, 0])
                & (y <= pred[:, -1])
            )),
            "mean_interval_width": float(np.mean(
                pred[:, -1] - pred[:, 0]
            )),
            "pinball_loss": losses,
            "baseline_pinball_loss": baseline_losses,
            "pinball_skill": float(
                1 - model_loss / max(base_loss, 1e-12)
            ),
        }

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        for q, model in self.models.items():
            model.save_model(str(path / f"q{int(q*100)}.txt"))

        (path / "metadata.json").write_text(
            json.dumps({
                "quantiles": list(QUANTILES),
                "correction": self.correction,
            }, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory):
        path = Path(directory)
        obj = cls()

        metadata = json.loads(
            (path / "metadata.json").read_text(
                encoding="utf-8"
            )
        )

        obj.correction = metadata["correction"]

        for q in QUANTILES:
            obj.models[q] = lgb.Booster(
                model_file=str(path / f"q{int(q*100)}.txt")
            )

        return obj


def train_quantile_target(frame, target, direction):
    masks = chronological_masks(frame)

    eligible = (
        (frame["event"] == 1)
        & (frame["event_direction"] == direction)
        & np.isfinite(frame[target])
    ).to_numpy()

    blocks = {
        name: frame.loc[mask & eligible]
        for name, mask in masks.items()
    }

    x = {
        name: feature_matrix(block)
        for name, block in blocks.items()
    }

    y = {
        name: block[target].to_numpy(dtype=float)
        for name, block in blocks.items()
    }

    if len(y["test"]) < 30:
        raise ValueError("Insufficient test samples")

    model = QuantileModel().fit(
        x["train"],
        y["train"],
        x["validation"],
        y["validation"],
    )

    model.calibrate(
        x["calibration"],
        y["calibration"],
    )

    baseline = np.quantile(y["train"], QUANTILES)

    report = model.evaluate(
        x["test"],
        y["test"],
        baseline,
    )

    return model, report


def train_magnitude_models(datasets, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {}

    for scale, frame in datasets.items():
        report[scale] = {}

        for direction, side in ((1, "high"), (-1, "low")):
            report[scale][side] = {}

            for target in (
                "price_delta_atr",
                "leg_magnitude_atr",
            ):
                model, metrics = train_quantile_target(
                    frame, target, direction
                )

                model.save(
                    output / scale / side / target
                )

                report[scale][side][target] = metrics

    (output / "magnitude_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report
