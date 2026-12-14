"""Train and compare the temporal CNN against the Gaussian direction model.

The search changes one of sequence length, receptive field, dropout, or
learning rate at a time. Each candidate is fit on a strided chronological
subset and ranked by validation cross-entropy. The winner is then fit on
every purged training window, once as a direction classifier and once as a
Gaussian model of the ATR-scaled return.

Temperature for the classifier, and a variance multiplier for the return
head, are fit on the validation block only. The test block is scored once.
Regime rows use the filtered regime at the decision bar. Return baselines
use the training mean, or the last completed return of the same horizon,
which is known once that earlier label has resolved.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data.availability import format_utc
from features.spec import FeatureParams, spec_version
from ml.gaussian_direction import (
    CLASS_LABELS,
    GaussianDirection,
    direction_metrics,
    expected_calibration_error,
    fit_temperature,
)
from ml.tcn_dataset import (
    DirectionSeries,
    TCNError,
    encode_labels,
    fit_scale,
    gather_windows,
    prepare_direction_series,
    sequence_ends,
    split_ends,
)
from ml.temporal_cnn import (
    TCNConfig,
    TCNModel,
    ReturnModel,
    _probabilities_from_gaussian,
    render_report,
    train_return_cnn,
    train_temporal_cnn,
)

COVERAGE_Z = {0.5: 0.67448975, 0.8: 1.28155156554}
COMPARISON_NAME = "comparison_report"


def default_grid(base: TCNConfig) -> list[tuple[str, TCNConfig]]:
    """One change from ``base`` for each tuned knob.

    Sequence length and dilation are changed together when a shorter stack
    would otherwise leave the decision step on zero padding.
    """

    def variant(name: str, **changes: object) -> tuple[str, TCNConfig]:
        return name, TCNConfig.from_dict({**base.to_dict(), **changes})

    return [
        variant("baseline"),
        variant("short_field", sequence_length=32, dilations=(1, 2, 4)),
        variant("long_window", sequence_length=96),
        variant("wide_field", sequence_length=128, dilations=(1, 2, 4, 8, 16)),
        variant("no_dropout", dropout=0.0),
        variant("dropout_0.3", dropout=0.3),
        variant("lr_3e-4", learning_rate=3e-4),
        variant("lr_3e-3", learning_rate=3e-3),
    ]


def choose_candidate(rows: list[dict]) -> dict:
    """Lowest validation loss. An earlier row wins a tie."""

    if not rows:
        raise TCNError("the search produced no candidates")
    return min(rows, key=lambda row: (float(row["best_validation_loss"]), int(row["order"])))


def run_comparison(
    candles: pd.DataFrame,
    config: TCNConfig | None = None,
    feature_params: FeatureParams | None = None,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    search_epochs: int = 2,
    search_stride: int = 8,
    candidates: list[tuple[str, TCNConfig]] | None = None,
    classification: TCNModel | None = None,
    gaussian: GaussianDirection | None = None,
    gaussian_proba: dict[int, np.ndarray] | None = None,
    regime_names: np.ndarray | None = None,
    min_regime_rows: int = 20,
) -> tuple[dict, TCNModel, ReturnModel]:
    """Search, fit both heads, and score the untouched test tail.

    A loaded classifier is kept when its architecture, seed, and series
    match the selected candidate, so the search does not repeat a finished
    training run.
    """

    config = config or TCNConfig.from_json()
    feature_params = feature_params or FeatureParams()
    config.validate()
    feature_params.validate()
    if isinstance(search_epochs, bool) or not isinstance(search_epochs, int) or search_epochs < 1:
        raise TCNError("search epochs must be a positive integer")
    if isinstance(search_stride, bool) or not isinstance(search_stride, int) or search_stride < 1:
        raise TCNError("search stride must be a positive integer")
    series = prepare_direction_series(candles, feature_params, config.horizons, config.band)
    if gaussian is not None and gaussian_proba is None:
        gaussian_proba = align_gaussian(gaussian, candles, series.open_time_ms)
    if regime_names is not None:
        regime_names = np.asarray(regime_names)
        if regime_names.shape != (series.features.shape[0],):
            raise TCNError("regime names must have one entry per prepared bar")
    grid = default_grid(config) if candidates is None else list(candidates)
    if not grid:
        raise TCNError("the search needs at least one candidate")
    search = []
    for order, (name, candidate) in enumerate(grid):
        if tuple(candidate.horizons) != tuple(config.horizons) or candidate.band != config.band:
            raise TCNError("every candidate must keep the base horizons and band")
        print(
            f"search {order + 1}/{len(grid)} {name} "
            f"seq {candidate.sequence_length} field {candidate.kernel_size}/{','.join(map(str, candidate.dilations))} "
            f"drop {candidate.dropout:g} lr {candidate.learning_rate:g}",
            flush=True,
        )
        probed = train_temporal_cnn(
            config=candidate,
            feature_params=feature_params,
            symbol=symbol,
            timeframe=timeframe,
            series=series,
            train_stride=search_stride,
            max_epochs=search_epochs,
            score_test=False,
        )
        search.append(
            {
                "order": order,
                "name": name,
                "sequence_length": candidate.sequence_length,
                "kernel_size": candidate.kernel_size,
                "dilations": list(candidate.dilations),
                "dropout": candidate.dropout,
                "learning_rate": candidate.learning_rate,
                "receptive_field": probed.network.receptive_field(),
                "best_epoch": probed.best_epoch,
                "best_validation_loss": probed.best_validation_loss,
                "train_rows": probed.report["splits"]["train"]["rows"],
                "validation_rows": probed.report["splits"]["validation"]["rows"],
                "selected": False,
            }
        )
    winner = choose_candidate(search)
    search[int(winner["order"])]["selected"] = True
    deployed = TCNConfig.from_dict(
        {
            **config.to_dict(),
            "sequence_length": winner["sequence_length"],
            "kernel_size": winner["kernel_size"],
            "dilations": winner["dilations"],
            "dropout": winner["dropout"],
            "learning_rate": winner["learning_rate"],
        }
    )
    if _reusable(classification, deployed, series, symbol):
        classifier = classification
        reused = True
        print("classification checkpoint matches the selected candidate", flush=True)
    else:
        reused = False
        print("training the selected classifier on every window", flush=True)
        classifier = train_temporal_cnn(
            config=deployed,
            feature_params=feature_params,
            symbol=symbol,
            timeframe=timeframe,
            series=series,
        )
    print("training the return head on every window", flush=True)
    regression = train_return_cnn(
        config=deployed,
        feature_params=feature_params,
        series=series,
    )
    report = _score(
        series,
        classifier,
        regression,
        search,
        winner,
        reused,
        search_epochs,
        search_stride,
        gaussian_proba,
        regime_names,
        min_regime_rows,
        symbol=symbol,
        timeframe=timeframe,
    )
    return report, classifier, regression


def align_gaussian(
    gaussian: GaussianDirection,
    candles: pd.DataFrame,
    open_time_ms: np.ndarray,
) -> dict[int, np.ndarray]:
    """Calibrated Gaussian probabilities in the prepared series order."""

    frame = gaussian.predict(candles)
    return _align_frame(
        frame,
        open_time_ms,
        {
            horizon: ["p_down_{0}".format(horizon), "p_sideways_{0}".format(horizon), "p_up_{0}".format(horizon)]
            for horizon in gaussian.direction_params.horizons
        },
    )


def align_regimes(regime_frame: pd.DataFrame, open_time_ms: np.ndarray) -> np.ndarray:
    """Filtered regime name for each prepared bar. A missing bar is blank."""

    times = regime_frame["open_time_ms"].to_numpy(dtype=np.int64)
    names = regime_frame["regime"].to_numpy(dtype=object)
    lookup = {int(stamp): names[index] for index, stamp in enumerate(times)}
    return np.array([lookup.get(int(stamp), "") for stamp in open_time_ms], dtype=object)


def save_comparison(
    directory: str | Path,
    report: dict,
    classifier: TCNModel,
    regression: ReturnModel,
) -> Path:
    """Write both networks and the comparison report."""

    path = Path(directory)
    classifier.save(path)
    regression.save(path)
    (path / f"{COMPARISON_NAME}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (path / f"{COMPARISON_NAME}.md").write_text(render_comparison(report), encoding="utf-8")
    if classifier.report is not None:
        (path / "tcn_report.json").write_text(
            json.dumps(classifier.report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (path / "tcn_report.md").write_text(render_report(classifier.report), encoding="utf-8")
    return path


def render_comparison(report: dict) -> str:
    """Markdown comparison of the two heads, the Gaussian model, and the return baselines."""

    series = report["series"]
    selected = report["selected"]
    protocol = report["search_protocol"]
    lines = [
        "# Temporal CNN comparison",
        "",
        f"Network {report['tcn_version']} on feature spec {report['feature_spec_version']}.",
        "",
        "## Protocol",
        "",
        (
            f"{series['rows']} bars"
            + (f" of {series['symbol']} {series['timeframe']}" if series["symbol"] else "")
            + f", from {series['first_open_time_utc']} to {series['last_open_time_utc']}."
        ),
        (
            "Training, validation, and test are chronological. "
            f"The purge drops {report['splits']['purged_train']} training windows and "
            f"{report['splits']['purged_validation']} validation windows whose forward labels reach the next block."
        ),
        (
            f"The search trains each candidate for at most {protocol['epochs']} epoch"
            f"{'s' if protocol['epochs'] != 1 else ''} on every {protocol['stride']} purged window"
            f"{'' if protocol['stride'] == 1 else 's'}. "
            "The lowest validation loss is trained on every window as a classifier and as a return model. "
            + (
                "The classifier loaded from the existing checkpoint."
                if report["reused_classifier"]
                else "The classifier was trained again on the full training windows."
            )
        ),
        "",
        "## Search",
        "",
        "| candidate | sequence | receptive field | dropout | learning rate | validation loss | selected |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["search"]:
        lines.append(
            f"| {row['name']} | {row['sequence_length']} | {row['receptive_field']} | {row['dropout']:g} | "
            f"{row['learning_rate']:g} | {row['best_validation_loss']:.4f} | "
            f"{'yes' if row['selected'] else ''} |"
        )
    lines.extend(
        [
            "",
            (
                f"Selected `{selected['name']}`: sequence {selected['sequence_length']}, "
                f"dilations {', '.join(str(item) for item in selected['dilations'])}, "
                f"receptive field {selected['receptive_field']}, dropout {selected['dropout']:g}, "
                f"learning rate {selected['learning_rate']:g}. "
                f"Full-sample validation loss is {report['deployed']['classification_validation_loss']:.4f} "
                f"for the classifier at epoch {report['deployed']['classification_epoch']} and "
                f"{report['deployed']['return_validation_loss']:.4f} for the return head at epoch "
                f"{report['deployed']['return_epoch']}."
            ),
            "",
            "## Direction",
            "",
            (
                "Classification probabilities are temperature-scaled on the validation block. "
                "The return head is a Gaussian over the ATR-scaled forward return; its class probabilities "
                "integrate that Gaussian across the sideways band after the validation variance scale is applied. "
                "`class_frequency` repeats the training class shares. `train_mean` is a constant Gaussian at the "
                "training mean and standard deviation. `completed_return` predicts the last resolved return of "
                "the same horizon, with the training residual standard deviation."
            ),
            "",
        ]
    )
    for block in report["horizons"]:
        lines.extend(_horizon_lines(block))
    if report["regimes"]:
        lines.extend(
            [
                "## Regime",
                "",
                (
                    "The regime is the filtered state at the decision bar. "
                    f"A regime needs at least {report['min_regime_rows']} test windows to be listed."
                ),
                "",
                "| horizon | regime | rows | classification log loss | regression MAE | gaussian log loss |",
                "| ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in report["regimes"]:
            lines.append(
                f"| {row['horizon']} | {row['regime']} | {row['rows']} | "
                f"{_fmt(row['classification_log_loss'])} | {_fmt(row['regression_mae'])} | "
                f"{_fmt(row['gaussian_log_loss'])} |"
            )
        lines.append("")
    lines.append("")
    return "\n".join(lines)


def return_error(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """MAE, RMSE, and correlation of an ATR-scaled return forecast."""

    observed = np.asarray(actual, dtype=np.float64)
    forecast = np.asarray(predicted, dtype=np.float64)
    if observed.shape != forecast.shape or observed.ndim != 1 or observed.size == 0:
        raise TCNError("return scores need one forecast per label")
    if not np.isfinite(observed).all() or not np.isfinite(forecast).all():
        raise TCNError("return scores must be finite")
    error = forecast - observed
    correlation = None
    if float(np.std(observed)) > 1e-12 and float(np.std(forecast)) > 1e-12:
        correlation = float(np.corrcoef(observed, forecast)[0, 1])
    return {
        "rows": int(observed.size),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "correlation": correlation,
    }


def interval_coverage(actual: np.ndarray, mean: np.ndarray, std: np.ndarray, level: float) -> float:
    """Share of outcomes inside the central predictive interval."""

    if level not in COVERAGE_Z:
        raise TCNError("coverage levels are 0.5 and 0.8")
    observed = np.asarray(actual, dtype=np.float64)
    center = np.asarray(mean, dtype=np.float64)
    width = np.asarray(std, dtype=np.float64)
    if observed.shape != center.shape or center.shape != width.shape or observed.size == 0:
        raise TCNError("coverage needs one mean and one std per outcome")
    half = COVERAGE_Z[level] * width
    return float(np.mean(np.abs(observed - center) <= half))


def fit_std_scale(actual: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Multiply predictive std so the validation residuals have unit variance."""

    observed = np.asarray(actual, dtype=np.float64)
    center = np.asarray(mean, dtype=np.float64)
    width = np.maximum(np.asarray(std, dtype=np.float64), 1e-8)
    scale = float(np.sqrt(np.mean(np.square((observed - center) / width))))
    if not np.isfinite(scale) or scale <= 0:
        return 1.0
    return scale


def normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Entropy divided by log of the class count, so 1 is a uniform forecast."""

    values = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    entropy = -(values * np.log(values)).sum(axis=1)
    return entropy / np.log(values.shape[1])


def train_mean_forecast(train_returns: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Constant Gaussian at the training mean and standard deviation."""

    values = np.asarray(train_returns, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise TCNError("the training mean needs at least two finite returns")
    center = float(values.mean())
    width = float(values.std(ddof=1))
    width = width if width > 1e-3 else 1e-3
    return np.full(count, center), np.full(count, width)


def completed_return_forecast(
    returns: np.ndarray,
    train_ends: np.ndarray,
    test_ends: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Last resolved return of this horizon, with the training residual width.

    The return that ended at ``t - horizon`` uses closes through ``t`` and is
    known when the decision at ``t`` is made. The test return at ``t`` is not.
    """

    values = np.asarray(returns, dtype=np.float64)
    train = np.asarray(train_ends, dtype=np.int64)
    test = np.asarray(test_ends, dtype=np.int64)
    if np.any(train < horizon) or np.any(test < horizon):
        raise TCNError("a completed return needs a bar at least one horizon earlier")
    forecast = values[test - horizon]
    residual = values[train] - values[train - horizon]
    if not np.isfinite(forecast).all() or not np.isfinite(residual).all() or residual.size < 2:
        raise TCNError("completed-return baseline needs finite resolved returns")
    width = float(residual.std(ddof=1))
    width = width if width > 1e-3 else 1e-3
    return forecast, np.full(forecast.shape, width)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tune and compare the temporal CNN.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default="models/temporal_cnn")
    parser.add_argument("--gaussian", default="models/gaussian_direction")
    parser.add_argument("--regime", default="models/regime_detector")
    parser.add_argument("--search-epochs", type=int, default=2)
    parser.add_argument("--search-stride", type=int, default=8)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args(argv)
    from feature_store import FeatureStore
    from ml.regime_detector import RegimeDetector

    print("loading candles and reference models", flush=True)
    candles = FeatureStore(args.root).read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise TCNError(f"no candles stored for {args.symbol} {args.timeframe}")
    config = TCNConfig.from_json(args.config) if args.config else TCNConfig.from_json()
    output = Path(args.output)
    classifier = None
    feature_params = None
    if not args.retrain and (output / "checkpoint.pt").is_file():
        classifier = TCNModel.load(output)
        feature_params = classifier.feature_params
    gaussian = GaussianDirection.load(args.gaussian) if Path(args.gaussian).is_dir() else None
    regime_names = None
    regime_dir = Path(args.regime)
    if regime_dir.is_dir():
        regime_names = align_regimes(RegimeDetector.load(regime_dir).predict(candles), _sorted_opens(candles))
    report, classifier, regression = run_comparison(
        candles,
        config,
        feature_params,
        symbol=args.symbol,
        timeframe=args.timeframe,
        search_epochs=args.search_epochs,
        search_stride=args.search_stride,
        classification=classifier,
        gaussian=gaussian,
        regime_names=regime_names,
    )
    path = save_comparison(output, report, classifier, regression)
    chosen = report["selected"]["name"]
    print(f"saved {path} | selected {chosen}", flush=True)


def _score(
    series: DirectionSeries,
    classifier: TCNModel,
    regression: ReturnModel,
    search: list[dict],
    winner: dict,
    reused: bool,
    search_epochs: int,
    search_stride: int,
    gaussian_proba: dict[int, np.ndarray] | None,
    regime_names: np.ndarray | None,
    min_regime_rows: int,
    *,
    symbol: str | None,
    timeframe: str | None,
) -> dict:
    config = classifier.config
    ends = sequence_ends(series.features, series.labels, config.sequence_length)
    train_ends, validation_ends, test_ends, purged_train, purged_validation = split_ends(
        ends,
        max(config.horizons),
        config.train_fraction,
        config.validation_fraction,
    )
    class_windows = {
        "validation": _windows(classifier.scale, series.features, validation_ends, config.sequence_length),
        "test": _windows(classifier.scale, series.features, test_ends, config.sequence_length),
    }
    return_windows = {
        "validation": _windows(regression.scale, series.features, validation_ends, config.sequence_length),
        "test": _windows(regression.scale, series.features, test_ends, config.sequence_length),
    }
    class_logits = {
        name: classifier.logits(windows) for name, windows in class_windows.items()
    }
    return_moments = {name: regression.moments(windows) for name, windows in return_windows.items()}
    calibration = []
    horizon_blocks = []
    regime_rows = []
    temperatures = {}
    scales = {}
    for index, horizon in enumerate(config.horizons):
        labels = {
            "validation": series.labels[validation_ends, index],
            "test": series.labels[test_ends, index],
        }
        returns = {
            "validation": series.returns[validation_ends, index],
            "test": series.returns[test_ends, index],
        }
        y_valid = encode_labels(labels["validation"].reshape(-1, 1))[:, 0]
        temperature = fit_temperature(class_logits["validation"][:, index], y_valid)
        temperatures[int(horizon)] = temperature
        raw_test = _softmax(class_logits["test"][:, index])
        scaled_test = _softmax(class_logits["test"][:, index] / temperature)
        raw_metrics = _direction_block(labels["test"], raw_test)
        scaled_metrics = _direction_block(labels["test"], scaled_test)
        calibration.append(
            {
                "horizon": horizon,
                "temperature": temperature,
                "log_loss_before": raw_metrics["log_loss"],
                "log_loss": scaled_metrics["log_loss"],
                "ece_before": raw_metrics["ece"],
                "ece": scaled_metrics["ece"],
            }
        )
        valid_mean, valid_std = return_moments["validation"]
        test_mean, test_std = return_moments["test"]
        std_scale = fit_std_scale(returns["validation"], valid_mean[:, index], valid_std[:, index])
        scales[int(horizon)] = std_scale
        raw_std = test_std[:, index]
        cal_std = raw_std * std_scale
        forecast = test_mean[:, index]
        regression_direction = _direction_block(
            labels["test"],
            _probabilities_from_gaussian(forecast, cal_std, config.band),
        )
        regression_returns = return_error(returns["test"], forecast)
        coverage_before = {
            str(level): interval_coverage(returns["test"], forecast, raw_std, level) for level in COVERAGE_Z
        }
        coverage_after = {
            str(level): interval_coverage(returns["test"], forecast, cal_std, level) for level in COVERAGE_Z
        }
        models = [
            _named("tcn_classification", scaled_metrics, None),
            _named(
                "tcn_regression",
                regression_direction,
                {
                    **regression_returns,
                    "coverage_50": coverage_after["0.5"],
                    "coverage_80": coverage_after["0.8"],
                    "coverage_50_before": coverage_before["0.5"],
                    "coverage_80_before": coverage_before["0.8"],
                    "std_scale": std_scale,
                    "mean_std": float(np.mean(cal_std)),
                },
            ),
        ]
        if gaussian_proba is not None and horizon in gaussian_proba:
            gaussian_rows = gaussian_proba[horizon][test_ends]
            known = np.isfinite(gaussian_rows).all(axis=1)
            if int(known.sum()) == 0:
                raise TCNError(f"gaussian probabilities are missing on the horizon {horizon} test windows")
            models.append(
                _named("gaussian", _direction_block(labels["test"][known], gaussian_rows[known]), None)
            )
        models.extend(
            _baselines(series, train_ends, test_ends, index, horizon, labels["test"], returns["test"], config.band)
        )
        horizon_blocks.append(
            {
                "horizon": horizon,
                "rows": int(test_ends.size),
                "temperature": temperature,
                "std_scale": std_scale,
                "uncertainty": {
                    "mean_entropy": scaled_metrics["mean_entropy"],
                    "mean_confidence": scaled_metrics["mean_confidence"],
                    "mean_predictive_std": float(np.mean(cal_std)),
                },
                "models": models,
            }
        )
        if regime_names is not None:
            regime_rows.extend(
                _regime_rows(
                    regime_names[test_ends],
                    horizon,
                    labels["test"],
                    scaled_test,
                    returns["test"],
                    forecast,
                    gaussian_proba[horizon][test_ends] if gaussian_proba is not None and horizon in gaussian_proba else None,
                    min_regime_rows,
                )
            )
    classifier.temperature = temperatures
    regression.std_scale = scales
    if classifier.report is not None:
        classifier.report["calibration"] = calibration
        by_horizon = {row["horizon"]: row for row in calibration}
        for block in classifier.report["test"]:
            row = by_horizon.get(block["horizon"])
            if row is None:
                continue
            matched = next(item for item in horizon_blocks if item["horizon"] == block["horizon"])
            classified = next(item for item in matched["models"] if item["name"] == "tcn_classification")
            block["metrics"] = classified["direction"]
            block["temperature"] = row["temperature"]
    opens = series.open_time_ms
    return {
        "tcn_version": classifier.version,
        "feature_spec_version": spec_version(classifier.feature_params),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "series": {
            "symbol": symbol,
            "timeframe": timeframe,
            "rows": int(series.features.shape[0]),
            "first_open_time_utc": format_utc(int(opens[0])),
            "last_open_time_utc": format_utc(int(opens[-1])),
        },
        "splits": {
            "purged_train": purged_train,
            "purged_validation": purged_validation,
            "train_rows": int(train_ends.size),
            "validation_rows": int(validation_ends.size),
            "test_rows": int(test_ends.size),
        },
        "search_protocol": {"epochs": search_epochs, "stride": search_stride},
        "search": search,
        "selected": winner,
        "reused_classifier": reused,
        "deployed": {
            "classification_epoch": classifier.best_epoch,
            "classification_validation_loss": classifier.best_validation_loss,
            "return_epoch": regression.best_epoch,
            "return_validation_loss": regression.best_validation_loss,
        },
        "min_regime_rows": min_regime_rows,
        "horizons": horizon_blocks,
        "regimes": regime_rows,
        "calibration": calibration,
    }


def _baselines(
    series: DirectionSeries,
    train_ends: np.ndarray,
    test_ends: np.ndarray,
    index: int,
    horizon: int,
    test_labels: np.ndarray,
    test_returns: np.ndarray,
    band: float,
) -> list[dict]:
    train_labels = series.labels[train_ends, index]
    shares = np.array([(train_labels == label).mean() for label in CLASS_LABELS], dtype=np.float64)
    if float(shares.sum()) <= 0 or not np.isfinite(shares).all():
        raise TCNError("training class shares must be finite")
    shares = shares / shares.sum()
    frequency = np.repeat(shares.reshape(1, 3), test_ends.size, axis=0)
    mean, std = train_mean_forecast(series.returns[train_ends, index], test_ends.size)
    completed, completed_std = completed_return_forecast(series.returns[:, index], train_ends, test_ends, horizon)
    return [
        _named("class_frequency", _direction_block(test_labels, frequency), None),
        _named(
            "train_mean",
            _direction_block(test_labels, _probabilities_from_gaussian(mean, std, band)),
            return_error(test_returns, mean),
        ),
        _named(
            "completed_return",
            _direction_block(test_labels, _probabilities_from_gaussian(completed, completed_std, band)),
            return_error(test_returns, completed),
        ),
    ]


def _regime_rows(
    names: np.ndarray,
    horizon: int,
    labels: np.ndarray,
    probabilities: np.ndarray,
    actual: np.ndarray,
    forecast: np.ndarray,
    gaussian_rows: np.ndarray | None,
    minimum: int,
) -> list[dict]:
    rows = []
    for regime in sorted({str(name) for name in names if str(name)}):
        mask = names == regime
        count = int(mask.sum())
        if count < minimum:
            continue
        classified = _direction_block(labels[mask], probabilities[mask])
        gaussian_loss = None
        if gaussian_rows is not None:
            known = mask & np.isfinite(gaussian_rows).all(axis=1)
            if int(known.sum()) >= minimum:
                gaussian_loss = _direction_block(labels[known], gaussian_rows[known])["log_loss"]
        rows.append(
            {
                "horizon": horizon,
                "regime": regime,
                "rows": count,
                "classification_log_loss": classified["log_loss"],
                "regression_mae": return_error(actual[mask], forecast[mask])["mae"],
                "gaussian_log_loss": gaussian_loss,
            }
        )
    return rows


def _direction_block(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predicted = np.asarray(CLASS_LABELS, dtype=np.int64)[np.argmax(probabilities, axis=1)]
    metrics = direction_metrics(labels, predicted, probabilities)
    y_index = encode_labels(np.asarray(labels, dtype=np.float64).reshape(-1, 1))[:, 0]
    ece, reliability = expected_calibration_error(probabilities, y_index)
    confidence = probabilities.max(axis=1)
    metrics["ece"] = ece
    metrics["reliability"] = reliability
    metrics["mean_entropy"] = float(np.mean(normalized_entropy(probabilities)))
    metrics["mean_confidence"] = float(np.mean(confidence))
    return metrics


def _named(name: str, direction: dict, returns: dict | None) -> dict:
    return {"name": name, "direction": direction, "returns": returns}


def _windows(scale, features: np.ndarray, ends: np.ndarray, length: int) -> np.ndarray:
    return gather_windows(scale.apply(features), ends, length)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.sum(weights, axis=-1, keepdims=True)


def _align_frame(frame: pd.DataFrame, open_time_ms: np.ndarray, columns: dict[int, list[str]]) -> dict[int, np.ndarray]:
    times = frame["open_time_ms"].to_numpy(dtype=np.int64)
    lookup = {int(stamp): index for index, stamp in enumerate(times)}
    try:
        order = np.array([lookup[int(stamp)] for stamp in open_time_ms], dtype=np.int64)
    except KeyError as exc:
        raise TCNError("a prepared bar is missing from the gaussian forecast") from exc
    aligned = {}
    for horizon, names in columns.items():
        aligned[horizon] = frame.loc[:, names].to_numpy(dtype=np.float64)[order]
    return aligned


def _reusable(model: TCNModel | None, config: TCNConfig, series: DirectionSeries, symbol: str | None) -> bool:
    if model is None or model.best_validation_loss is None:
        return False
    current = model.config
    fields = ("sequence_length", "channels", "kernel_size", "dilations", "dropout", "learning_rate", "seed")
    if any(getattr(current, field) != getattr(config, field) for field in fields):
        return False
    if tuple(current.horizons) != tuple(config.horizons) or current.band != config.band:
        return False
    report = model.report or {}
    recorded = report.get("series") or {}
    if recorded.get("rows") not in (None, int(series.features.shape[0])):
        return False
    if symbol is not None and recorded.get("symbol") not in (None, symbol):
        return False
    fitted = fit_scale(series.features, _training_last_row(series, config))
    if not np.allclose(fitted.center, model.scale.center) or not np.allclose(fitted.scale, model.scale.scale):
        return False
    return True


def _training_last_row(series: DirectionSeries, config: TCNConfig) -> int:
    ends = sequence_ends(series.features, series.labels, config.sequence_length)
    train_ends, _validation, _test, _purged_train, _purged_validation = split_ends(
        ends,
        max(config.horizons),
        config.train_fraction,
        config.validation_fraction,
    )
    return int(train_ends.max())


def _sorted_opens(candles: pd.DataFrame) -> np.ndarray:
    frame = candles.sort_values(["open_time_ms", "available_at_ms"], kind="mergesort")
    return frame["open_time_ms"].to_numpy(dtype=np.int64)


def _horizon_lines(block: dict) -> list[str]:
    lines = [
        f"### Horizon {block['horizon']}",
        "",
        (
            f"Temperature {block['temperature']:.4f}. "
            f"Return variance scale {block['std_scale']:.4f}. "
            f"Mean normalized entropy {block['uncertainty']['mean_entropy']:.4f}. "
            f"Mean confidence {block['uncertainty']['mean_confidence']:.4f}. "
            f"Mean predictive standard deviation {block['uncertainty']['mean_predictive_std']:.4f}."
        ),
        "",
        "| model | rows | log loss | brier | balanced accuracy | ECE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in block["models"]:
        direction = model["direction"]
        lines.append(
            f"| {model['name']} | {direction['rows']} | {direction['log_loss']:.4f} | {direction['brier']:.4f} | "
            f"{_fmt(direction['balanced_accuracy'])} | {direction['ece']:.4f} |"
        )
    lines.extend(
        [
            "",
            "| model | MAE | RMSE | correlation | 80% coverage |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for model in block["models"]:
        returns = model["returns"]
        if not returns:
            continue
        coverage = returns.get("coverage_80")
        lines.append(
            f"| {model['name']} | {returns['mae']:.4f} | {returns['rmse']:.4f} | "
            f"{_fmt(returns['correlation'])} | {_fmt(coverage)} |"
        )
    classified = next(model for model in block["models"] if model["name"] == "tcn_classification")
    lines.extend(["", "Reliability of the calibrated classifier confidence:", ""])
    lines.extend(
        [
            "| confidence bin | rows | accuracy | mean confidence |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in classified["direction"]["reliability"]:
        lines.append(
            f"| {row['bin_low']:.1f}–{row['bin_high']:.1f} | {row['rows']} | "
            f"{_fmt(row['accuracy'])} | {_fmt(row['confidence'])} |"
        )
    lines.append("")
    return lines


def _fmt(value: object) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


if __name__ == "__main__":
    main()
