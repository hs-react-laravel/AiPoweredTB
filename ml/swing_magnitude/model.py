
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

from ml.swing_magnitude.evaluate import (
    evaluate_pivot_groups,
    print_pivot_group_report,
)
from ml.swing_events import prediction_sample_mask

class QuantileModel:
    def __init__(self):
        self.models = {}
        self.correction = 0.0


    def fit(
        self,
        x_train,
        y_train,
        x_val,
        y_val,
        *,
        progress=None,
        context=None,
        log_every=50,
    ):
        if len(y_train) < 100 or len(y_val) < 30:
            raise ValueError("Insufficient training samples")

        context = context or {}

        for q in QUANTILES:

            if progress is not None:
                progress.start(
                    scale=context.get("scale", "unknown"),
                    side=context.get("side", "unknown"),
                    target=context.get("target", "unknown"),
                    quantile=q,
                )

                print(
                    f"Training samples   : {len(y_train):,}",
                    flush=True,
                )

                print(
                    f"Validation samples : {len(y_val):,}",
                    flush=True,
                )

                print(
                    f"Features           : {x_train.shape[1]}",
                    flush=True,
                )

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

            callbacks = [
                lgb.early_stopping(
                    stopping_rounds=40,
                    verbose=progress is not None,
                )
            ]

            if progress is not None:
                callbacks.append(
                    lgb.log_evaluation(period=log_every)
                )

            model.fit(
                x_train,
                y_train,
                eval_X=x_val,
                eval_y=y_val,
                eval_metric="quantile",
                callbacks=callbacks,
            )

            self.models[q] = model.booster_

            if progress is not None:
                progress.finish(
                    best_iteration=model.best_iteration_
                )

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



def train_quantile_target(
    frame,
    target,
    direction,
    *,
    scale="unknown",
    progress=None,
    log_every=50,
):
    masks = chronological_masks(frame)

    side = "high" if direction == 1 else "low"

    eligible = (
        (frame["event"] == 1)
        & (frame["event_direction"] == direction)
        & np.isfinite(frame[target])
        & prediction_sample_mask(frame)
    )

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

    if progress is not None:
        print("\n" + "=" * 70)
        print(f" TARGET: {scale} / {side} / {target}")
        print("=" * 70)

        for name, block in blocks.items():
            print(
                f" {name.capitalize():<15}: {len(block):,}"
            )

        print("=" * 70, flush=True)

    if len(y["test"]) < 30:
        raise ValueError("Insufficient test samples")

    model = QuantileModel().fit(
        x["train"],
        y["train"],
        x["validation"],
        y["validation"],
        progress=progress,
        context={
            "scale": scale,
            "side": side,
            "target": target,
        },
        log_every=log_every,
    )

    if progress is not None:
        print(
            "\n[CALIBRATION] Calibrating prediction intervals...",
            flush=True,
        )

    model.calibrate(
        x["calibration"],
        y["calibration"],
    )

    baseline = np.quantile(
        y["train"],
        QUANTILES,
    )

    if progress is not None:
        print(
            "[EVALUATION] Evaluating held-out test data...",
            flush=True,
        )

    report = model.evaluate(
        x["test"],
        y["test"],
        baseline,
    )

    # Evaluate future and existing pivots separately.
    report["pivot_groups"] = evaluate_pivot_groups(
        model=model,
        frame=blocks["test"],
        target=target,
        baseline=baseline,
    )

    if progress is not None:
        print_pivot_group_report(
            report["pivot_groups"]
        )
        
        print("\n TARGET EVALUATION")
        print("-" * 50)

        print(
            f" Test samples    : "
            f"{report['samples']:,}"
        )

        print(
            f" Median MAE      : "
            f"{report['median_mae']:.4f} ATR"
        )

        print(
            f" Pinball skill   : "
            f"{report['pinball_skill']:.2%}"
        )

        print(
            f" Coverage (80%)  : "
            f"{report['coverage_80']:.2%}"
        )

        print(
            f" Interval width  : "
            f"{report['mean_interval_width']:.4f} ATR"
        )

        print("-" * 50, flush=True)

    return model, report



def train_magnitude_models(
    datasets,
    output,
    *,
    progress=None,
    log_every=50,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    report = {}

    total_scales = len(datasets)

    for scale_index, (scale, frame) in enumerate(
        datasets.items(),
        start=1,
    ):
        report[scale] = {}

        if progress is not None:
            print("\n" + "#" * 70)

            print(
                f" SCALE {scale_index}/{total_scales}: "
                f"{scale.upper()}"
            )

            print("#" * 70, flush=True)

        for direction, side in ((1, "high"), (-1, "low")):

            report[scale][side] = {}

            for target in (
                "price_delta_atr",
                "leg_magnitude_atr",
            ):
                model, metrics = train_quantile_target(
                    frame,
                    target,
                    direction,
                    scale=scale,
                    progress=progress,
                    log_every=log_every,
                )

                model_path = (
                    output / scale / side / target
                )

                model.save(model_path)

                report[scale][side][target] = metrics

                if progress is not None:
                    print(
                        f"[SAVED] {model_path}",
                        flush=True,
                    )

    report_path = output / "magnitude_report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    if progress is not None:
        print(
            f"\n[SAVED] Evaluation report: {report_path}",
            flush=True,
        )

    return report

