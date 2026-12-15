"""Gaussian HMM regimes and a supervised comparison on the same bars.

Each observation is known when the bar closes. The log return is the close-to-close
change. Realized volatility is the trailing sample standard deviation from the feature
pipeline. Trend strength is the trailing volatility-scaled log return

```
s_h(t) = log(close[t] / close[t - h]) / (realized_vol[t] * sqrt(h))
```

which uses the same scaling as the trend scanner and looks backward, so it is not the
forward label. Volume behavior is the log of the trailing volume ratio.

A full-covariance Gaussian HMM is fit for three states and for four states on the
training prefix only. The four-state model is named bull trending, bear trending,
low-volatility range, and high-volatility range from the training means. State
probabilities are the filtered distribution, P(state at t | observations through t).
A forward-backward smooth is not used, because it would read bars after t.
The fitted transition matrix supplies persistence and the expected duration of each
state. Durations stay geometric. A hidden semi-Markov model is the later experiment
for an explicit duration distribution, and it is not fit here.

A gradient-boosted classifier predicts a rule regime defined from training quantiles of
trend strength and realized volatility. The test block compares that classifier with
each HMM. The same block asks whether the filtered state probabilities improve a
forecast of the next confirmed swing's direction. The model with the lower training
BIC is the one ``predict`` returns.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from data.availability import format_utc
from data.errors import DataError
from feature_store import FeatureStore
from features.errors import FeatureError
from features.indicators import atr as wilder_atr
from features.pipeline import FeaturePipeline
from features.spec import FeatureParams, spec_version
from labels.swing_labels import swing_labels
from structure.multi_scale import ATR_LENGTH, detect_scales

REGIME_VERSION = "1.0.0"
OBSERVATION_COLUMNS = ("log_return", "realized_vol", "trend_strength", "volume_behavior")
RULE_NAMES = ("downtrend", "range", "uptrend", "volatile")
CHART_REGIMES = (
    "bull_trending",
    "bear_trending",
    "low_volatility_range",
    "high_volatility_range",
)

OBSERVATION_FORMULAS = {
    "log_return": "log(close[t] / close[t-1])",
    "realized_vol": "sample std (ddof=1) of log close-to-close returns over vol_window bars",
    "trend_strength": (
        "log(close[t] / close[t-h]) / (realized_vol[t] * sqrt(h)); "
        "h is trend_horizon and the window ends at t"
    ),
    "volume_behavior": "log(volume / SMA(volume, volume_window))",
}


class RegimeError(DataError):
    """Regime observations or the HMM cannot be built."""


@dataclass(frozen=True)
class RegimeParams:
    """HMM sizes, the chronological split, and the supervised tree."""

    trend_horizon: int = 16
    states: tuple[int, ...] = (3, 4)
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    trend_quantile: float = 1.0 / 3.0
    vol_quantile: float = 0.80
    n_restarts: int = 3
    n_iter: int = 40
    tolerance: float = 1e-2
    min_covar: float = 1e-3
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 80
    early_stopping_rounds: int = 30
    seed: int = 7

    def validate(self) -> None:
        if isinstance(self.trend_horizon, bool) or not isinstance(self.trend_horizon, int) or self.trend_horizon < 1:
            raise RegimeError("trend_horizon must be a positive integer number of bars")
        if not self.states:
            raise RegimeError("states must include at least one HMM size")
        cleaned = []
        for size in self.states:
            if isinstance(size, bool) or not isinstance(size, int) or size < 2:
                raise RegimeError("each HMM size must be an integer of at least 2")
            cleaned.append(size)
        if len(set(cleaned)) != len(cleaned):
            raise RegimeError("HMM sizes must be unique")
        if not np.isfinite(self.train_fraction) or not 0.5 <= self.train_fraction < 1:
            raise RegimeError("train_fraction must be from 0.5 up to but not including 1")
        if not np.isfinite(self.validation_fraction) or not 0 < self.validation_fraction < 0.5:
            raise RegimeError("validation_fraction must be between 0 and 0.5")
        for name, value in (("trend_quantile", self.trend_quantile), ("vol_quantile", self.vol_quantile)):
            if not np.isfinite(value) or not 0 < value < 1:
                raise RegimeError(f"{name} must be strictly between 0 and 1")
        if self.trend_quantile >= 0.5:
            raise RegimeError("trend_quantile must be below 0.5 so the tails do not overlap")
        integers = {
            "n_restarts": self.n_restarts,
            "n_iter": self.n_iter,
            "n_estimators": self.n_estimators,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "early_stopping_rounds": self.early_stopping_rounds,
            "seed": self.seed,
        }
        for name, value in integers.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise RegimeError(f"{name} must be a positive integer")
        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise RegimeError("tolerance must be a positive finite number")
        if not np.isfinite(self.min_covar) or self.min_covar <= 0:
            raise RegimeError("min_covar must be a positive finite variance floor")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise RegimeError("learning_rate must be positive")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["states"] = list(self.states)
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> RegimeParams:
        data = dict(payload)
        data["states"] = tuple(int(size) for size in data["states"])
        params = cls(**data)
        params.validate()
        return params


@dataclass(frozen=True)
class FittedHMM:
    """One Gaussian HMM, stored as the arrays the filter needs."""

    states: int
    means: np.ndarray
    covars: np.ndarray
    transmat: np.ndarray
    startprob: np.ndarray
    log_likelihood: float
    bic: float
    converged: bool
    names: tuple[str, ...]

    def state_index(self, name: str) -> tuple[int, ...]:
        return tuple(index for index, label in enumerate(self.names) if label == name)


class RegimeDetector:
    """Fitted HMMs, the selected state filter, and the supervised comparison."""

    version = REGIME_VERSION

    def __init__(
        self,
        feature_params: FeatureParams,
        regime_params: RegimeParams,
        *,
        center: np.ndarray,
        scale: np.ndarray,
        trend_low: float,
        trend_high: float,
        vol_cut: float,
        models: tuple[FittedHMM, ...],
        selected_states: int,
        classifier: lgb.Booster,
        classifier_iteration: int,
        class_names: tuple[str, ...],
    ) -> None:
        self.feature_params = feature_params
        self.regime_params = regime_params
        self.center = np.asarray(center, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.trend_low = float(trend_low)
        self.trend_high = float(trend_high)
        self.vol_cut = float(vol_cut)
        self.models = models
        self.selected_states = int(selected_states)
        self.classifier = classifier
        self.classifier_iteration = int(classifier_iteration)
        self.class_names = class_names
        self.report: dict | None = None

    def selected_model(self) -> FittedHMM:
        for model in self.models:
            if model.states == self.selected_states:
                return model
        raise RegimeError(f"no fitted HMM has {self.selected_states} states")

    def predict(self, candles: pd.DataFrame) -> pd.DataFrame:
        """One row per candle. Unready bars stay missing.

        ``p_state_*`` is the filtered probability of each latent state.
        ``p_<regime>`` sums the latent states that share that training-data name.
        """

        frame = build_observations(candles, self.feature_params, self.regime_params)
        return probability_frame(
            frame,
            self.center,
            self.scale,
            self.selected_model(),
            split=_split_labels(frame, self.regime_params.train_fraction),
        )

    def save(self, directory: str | Path) -> Path:
        """Write the HMMs, the classifier, and the diagnostics report."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "regime_version": REGIME_VERSION,
            "feature_spec_version": spec_version(self.feature_params),
            "feature_params": asdict(self.feature_params),
            "regime_params": self.regime_params.to_dict(),
            "observation_columns": list(OBSERVATION_COLUMNS),
            "observation_formulas": OBSERVATION_FORMULAS,
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "trend_low": self.trend_low,
            "trend_high": self.trend_high,
            "vol_cut": self.vol_cut,
            "selected_states": self.selected_states,
            "class_names": list(self.class_names),
            "classifier_best_iteration": self.classifier_iteration,
            "models": [
                {
                    "states": model.states,
                    "names": list(model.names),
                    "log_likelihood": model.log_likelihood,
                    "bic": model.bic,
                    "converged": model.converged,
                }
                for model in self.models
            ],
        }
        (path / "regime.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        arrays = {}
        for model in self.models:
            prefix = f"k{model.states}"
            arrays[f"{prefix}_means"] = model.means
            arrays[f"{prefix}_covars"] = model.covars
            arrays[f"{prefix}_transmat"] = model.transmat
            arrays[f"{prefix}_startprob"] = model.startprob
        np.savez(path / "hmm.npz", **arrays)
        self.classifier.save_model(str(path / "classifier.txt"), num_iteration=self.classifier_iteration)
        if self.report is not None:
            (path / "regime_report.json").write_text(json.dumps(self.report, indent=2) + "\n", encoding="utf-8")
            (path / "regime_report.md").write_text(render_report(self.report), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> RegimeDetector:
        path = Path(directory)
        payload = json.loads((path / "regime.json").read_text(encoding="utf-8"))
        if payload.get("regime_version") != REGIME_VERSION:
            raise RegimeError(f"regime version {payload.get('regime_version')} is not {REGIME_VERSION}")
        feature_params = FeatureParams(**payload["feature_params"])
        feature_params.validate()
        if spec_version(feature_params) != payload["feature_spec_version"]:
            raise RegimeError("saved feature spec does not match these parameters")
        regime_params = RegimeParams.from_dict(payload["regime_params"])
        archive = np.load(path / "hmm.npz")
        models = []
        for item in payload["models"]:
            prefix = f"k{int(item['states'])}"
            models.append(
                FittedHMM(
                    states=int(item["states"]),
                    means=np.asarray(archive[f"{prefix}_means"], dtype=np.float64),
                    covars=np.asarray(archive[f"{prefix}_covars"], dtype=np.float64),
                    transmat=np.asarray(archive[f"{prefix}_transmat"], dtype=np.float64),
                    startprob=np.asarray(archive[f"{prefix}_startprob"], dtype=np.float64),
                    log_likelihood=float(item["log_likelihood"]),
                    bic=float(item["bic"]),
                    converged=bool(item["converged"]),
                    names=tuple(item["names"]),
                )
            )
        detector = cls(
            feature_params,
            regime_params,
            center=np.asarray(payload["center"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            trend_low=float(payload["trend_low"]),
            trend_high=float(payload["trend_high"]),
            vol_cut=float(payload["vol_cut"]),
            models=tuple(models),
            selected_states=int(payload["selected_states"]),
            classifier=lgb.Booster(model_file=str(path / "classifier.txt")),
            classifier_iteration=int(payload["classifier_best_iteration"]),
            class_names=tuple(payload["class_names"]),
        )
        report_path = path / "regime_report.json"
        if report_path.is_file():
            detector.report = json.loads(report_path.read_text(encoding="utf-8"))
        return detector


def build_observations(
    candles: pd.DataFrame,
    feature_params: FeatureParams | None = None,
    regime_params: RegimeParams | None = None,
) -> pd.DataFrame:
    """Point-in-time regime observations, one row per candle, with NaN until each window is full."""

    feature_params = feature_params or FeatureParams()
    regime_params = regime_params or RegimeParams()
    feature_params.validate()
    regime_params.validate()
    ordered = _ordered_candles(candles)
    try:
        features = FeaturePipeline(feature_params).generate(ordered)
    except FeatureError as exc:
        raise RegimeError(str(exc)) from exc
    close = ordered["close"].to_numpy(dtype=np.float64)
    realized = features["realized_vol"].to_numpy(dtype=np.float64)
    volume_ratio = features["volume_ratio"].to_numpy(dtype=np.float64)
    log_return = np.full(close.shape, np.nan)
    positive = (close > 0) & np.isfinite(close)
    previous = np.zeros(close.shape, dtype=bool)
    previous[1:] = positive[1:] & positive[:-1]
    log_return[previous] = np.log(close[previous] / close[np.flatnonzero(previous) - 1])
    horizon = regime_params.trend_horizon
    trend = np.full(close.shape, np.nan)
    if close.size > horizon:
        start = positive[horizon:] & positive[:-horizon]
        backward = np.full(close.size - horizon, np.nan)
        backward[start] = np.log(close[horizon:][start] / close[:-horizon][start])
        scale = realized[horizon:] * np.sqrt(horizon)
        known = np.isfinite(backward) & np.isfinite(scale) & (scale > 0)
        trend[horizon:][known] = backward[known] / scale[known]
    volume = np.full(close.shape, np.nan)
    usable = np.isfinite(volume_ratio) & (volume_ratio > 0)
    volume[usable] = np.log(volume_ratio[usable])
    return pd.DataFrame(
        {
            "open_time_ms": features["open_time_ms"].to_numpy(dtype=np.int64),
            "log_return": log_return,
            "realized_vol": realized,
            "trend_strength": trend,
            "volume_behavior": volume,
        }
    )


def rule_labels(
    trend_strength: np.ndarray,
    realized_vol: np.ndarray,
    *,
    trend_low: float,
    trend_high: float,
    vol_cut: float,
) -> np.ndarray:
    """Downtrend, uptrend, volatile range, or range. Thresholds are supplied by the caller."""

    trend = np.asarray(trend_strength, dtype=np.float64)
    vol = np.asarray(realized_vol, dtype=np.float64)
    labels = np.array(["range"] * trend.size, dtype=object)
    known = np.isfinite(trend) & np.isfinite(vol)
    labels[~known] = ""
    labels[known & (trend <= trend_low)] = "downtrend"
    labels[known & (trend >= trend_high)] = "uptrend"
    labels[known & (trend > trend_low) & (trend < trend_high) & (vol >= vol_cut)] = "volatile"
    return labels


def parameter_count(states: int, features: int) -> int:
    """Free parameters of a full-covariance Gaussian HMM."""

    covariance = states * features * (features + 1) // 2
    return (states - 1) + states * (states - 1) + states * features + covariance


def filtered_probabilities(
    observations: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    transmat: np.ndarray,
    startprob: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Filtered state probabilities and the sequence log likelihood.

    Row ``t`` depends only on observations ``0..t``.
    """

    log_emit = _log_gaussian(observations, means, covars)
    log_alpha = np.empty_like(log_emit)
    log_alpha[0] = np.log(np.clip(startprob, 1e-16, 1.0)) + log_emit[0]
    log_transition = np.log(np.clip(transmat, 1e-16, 1.0))
    for time in range(1, log_emit.shape[0]):
        log_alpha[time] = log_emit[time] + _logsumexp(log_alpha[time - 1][:, None] + log_transition, axis=0)
    log_likelihood = float(_logsumexp(log_alpha[-1], axis=0))
    log_norm = _logsumexp(log_alpha, axis=1)
    probabilities = np.exp(log_alpha - log_norm[:, None])
    return probabilities, log_likelihood


def transition_diagnostics(states: np.ndarray, transmat: np.ndarray) -> dict:
    """Model persistence plus the empirical transition rate of a decoded path."""

    matrix = np.asarray(transmat, dtype=np.float64)
    persistence = np.clip(np.diag(matrix), 0.0, 1.0)
    leaving = 1.0 - persistence
    duration = np.divide(1.0, leaving, out=np.full(persistence.shape, np.inf), where=leaving > 1e-12)
    empirical = _empirical_transition(states, matrix.shape[0])
    empirical_persistence = np.diag(empirical)
    return {
        "transition": matrix,
        "persistence": persistence,
        "expected_duration_bars": duration,
        "empirical_transition": empirical,
        "empirical_mean_duration_bars": _mean_run_length(states, matrix.shape[0]),
        "empirical_persistence": empirical_persistence,
        "stationary": _stationary(matrix),
    }


def fit_regimes(
    observations: pd.DataFrame,
    regime_params: RegimeParams | None = None,
    feature_params: FeatureParams | None = None,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> RegimeDetector:
    """Fit both HMMs and the supervised classifier. The test block is scored once."""

    regime_params = regime_params or RegimeParams()
    feature_params = feature_params or FeatureParams()
    feature_params.validate()
    regime_params.validate()
    frame = _require_observations(observations)
    ready = np.isfinite(frame.loc[:, list(OBSERVATION_COLUMNS)].to_numpy(dtype=np.float64)).all(axis=1)
    usable = frame.loc[ready].reset_index(drop=True)
    if usable.shape[0] < max(regime_params.states) * 40:
        raise RegimeError("not enough complete observations to fit the regime models")
    split_at = int(usable.shape[0] * regime_params.train_fraction)
    if split_at < max(regime_params.states) * 30 or split_at >= usable.shape[0]:
        raise RegimeError("the training prefix does not leave a test block")
    train = usable.iloc[:split_at]
    test = usable.iloc[split_at:]
    raw_train = train.loc[:, list(OBSERVATION_COLUMNS)].to_numpy(dtype=np.float64)
    raw_test = test.loc[:, list(OBSERVATION_COLUMNS)].to_numpy(dtype=np.float64)
    center = raw_train.mean(axis=0)
    scale = raw_train.std(axis=0, ddof=0)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise RegimeError("an observation column has no training variation")
    x_train = (raw_train - center) / scale
    x_test = (raw_test - center) / scale
    trend_low = float(np.quantile(raw_train[:, 2], regime_params.trend_quantile))
    trend_high = float(np.quantile(raw_train[:, 2], 1.0 - regime_params.trend_quantile))
    vol_cut = float(np.quantile(raw_train[:, 1], regime_params.vol_quantile))
    train_rules = rule_labels(
        raw_train[:, 2], raw_train[:, 1], trend_low=trend_low, trend_high=trend_high, vol_cut=vol_cut
    )
    test_rules = rule_labels(
        raw_test[:, 2], raw_test[:, 1], trend_low=trend_low, trend_high=trend_high, vol_cut=vol_cut
    )
    present = [name for name in RULE_NAMES if np.any(train_rules == name)]
    if len(present) < 2:
        raise RegimeError("the training rule produced fewer than two regimes")
    classifier, iteration, class_names = _fit_classifier(x_train, train_rules, present, regime_params)
    test_predicted = _predict_classes(classifier, x_test, class_names, iteration)
    models = []
    reports = []
    for size in regime_params.states:
        fitted, detail = _fit_one_hmm(
            x_train,
            raw_train,
            train_rules,
            x_test,
            test_rules,
            test_predicted,
            size,
            regime_params,
            class_names,
        )
        models.append(fitted)
        reports.append(detail)
    selected = min(models, key=lambda model: (model.bic, model.states))
    detector = RegimeDetector(
        feature_params,
        regime_params,
        center=center,
        scale=scale,
        trend_low=trend_low,
        trend_high=trend_high,
        vol_cut=vol_cut,
        models=tuple(models),
        selected_states=selected.states,
        classifier=classifier,
        classifier_iteration=iteration,
        class_names=class_names,
    )
    detector.report = _build_report(
        detector,
        usable,
        split_at,
        train_rules,
        test_rules,
        test_predicted,
        reports,
        symbol=symbol,
        timeframe=timeframe,
    )
    return detector


def train_regime_detector(
    candles: pd.DataFrame,
    feature_params: FeatureParams | None = None,
    regime_params: RegimeParams | None = None,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> RegimeDetector:
    """Build observations from candles, fit the regime models, and score the next swing."""

    feature_params = feature_params or FeatureParams()
    regime_params = regime_params or RegimeParams()
    ordered = _ordered_candles(candles)
    observations = build_observations(ordered, feature_params, regime_params)
    detector = fit_regimes(
        observations,
        regime_params,
        feature_params,
        symbol=symbol,
        timeframe=timeframe,
    )
    if detector.report is not None:
        detector.report["inference"] = "filtered"
        detector.report["later_experiment"] = {
            "name": "hidden_semi_markov",
            "status": "later",
            "note": (
                "The Gaussian HMM duration is geometric. A hidden semi-Markov model "
                "with an explicit duration distribution is the later experiment and is not fit here."
            ),
        }
        detector.report["swing_prediction"] = _swing_study(detector, ordered, observations)
    return detector


def evaluate_swing_lift(
    features: np.ndarray,
    regime_probabilities: np.ndarray,
    direction: np.ndarray,
    horizon: np.ndarray,
    test_start: int,
    params: RegimeParams | None = None,
) -> dict:
    """Compare next-swing direction forecasts with and without filtered regime probabilities.

    A training row is kept only when its swing label ends before ``test_start``.
    The regime columns are filtered probabilities, already conditioned only on
    observations through that bar.
    """

    params = params or RegimeParams()
    params.validate()
    features = np.asarray(features, dtype=np.float64)
    probabilities = np.asarray(regime_probabilities, dtype=np.float64)
    labels = np.asarray(direction, dtype=object)
    distances = np.asarray(horizon, dtype=np.float64)
    count = features.shape[0]
    if probabilities.shape[0] != count or labels.shape[0] != count or distances.shape[0] != count:
        raise RegimeError("swing rows must match the feature rows")
    if probabilities.ndim != 2 or features.ndim != 2:
        raise RegimeError("swing features and regime probabilities must be two-dimensional")
    start = int(test_start)
    if start < 0 or start > count:
        raise RegimeError("test_start must land inside the swing rows")
    known = np.isin(labels, ("up", "down"))
    known &= np.isfinite(features).all(axis=1) & np.isfinite(probabilities).all(axis=1)
    reaches_test = ~np.isfinite(distances) | (np.arange(count) + np.nan_to_num(distances, nan=0.0) >= start)
    train = known & (np.arange(count) < start) & ~reaches_test
    purged = known & (np.arange(count) < start) & reaches_test
    test = known & (np.arange(count) >= start)
    outcome = {
        "target": "next_swing_direction",
        "train_rows": int(train.sum()),
        "purged_rows": int(purged.sum()),
        "test_rows": int(test.sum()),
        "baseline_logloss": None,
        "regime_logloss": None,
        "baseline_accuracy": None,
        "regime_accuracy": None,
        "improves": False,
    }
    y_train = (labels[train] == "up").astype(np.int64)
    y_test = (labels[test] == "up").astype(np.int64)
    if y_train.size < params.min_child_samples * 2 or len(set(y_train.tolist())) < 2 or y_test.size == 0:
        outcome["reason"] = "the purged training prefix or the test block does not support a direction comparison"
        return outcome
    if len(set(y_test.tolist())) < 1:
        outcome["reason"] = "the test block has no swing direction"
        return outcome
    try:
        baseline = _binary_probability(features[train], y_train, features[test], params)
        enriched = np.column_stack([features, probabilities])
        with_regime = _binary_probability(enriched[train], y_train, enriched[test], params)
    except (RegimeError, ValueError, lgb.LightGBMError) as exc:
        outcome["reason"] = str(exc)
        return outcome
    outcome["baseline_logloss"] = _binary_logloss(y_test, baseline)
    outcome["regime_logloss"] = _binary_logloss(y_test, with_regime)
    outcome["baseline_accuracy"] = float(np.mean((baseline >= 0.5) == y_test))
    outcome["regime_accuracy"] = float(np.mean((with_regime >= 0.5) == y_test))
    outcome["improves"] = outcome["regime_logloss"] < outcome["baseline_logloss"]
    return outcome


def _swing_study(detector: RegimeDetector, candles: pd.DataFrame, observations: pd.DataFrame) -> dict:
    """Score the next intermediate swing with and without the selected filter."""

    high = candles["high"].to_numpy(dtype=np.float64)
    low = candles["low"].to_numpy(dtype=np.float64)
    close = candles["close"].to_numpy(dtype=np.float64)
    ranges = wilder_atr(high, low, close, ATR_LENGTH)
    swings = next(scale for scale in detect_scales(candles, ranges) if scale.name == "intermediate").swings
    labels = swing_labels(candles, swings)
    scored = probability_frame(observations, detector.center, detector.scale, detector.selected_model())
    if len(scored) != len(labels) or not np.array_equal(
        scored["open_time_ms"].to_numpy(dtype=np.int64),
        candles["open_time_ms"].to_numpy(dtype=np.int64),
    ):
        raise RegimeError("swing labels and regime rows must stay aligned with the candles")
    split = _split_labels(observations, detector.regime_params.train_fraction)
    test_rows = np.flatnonzero(split == "test")
    if test_rows.size == 0:
        return {
            "target": "next_swing_direction",
            "scale": "intermediate",
            "improves": False,
            "reason": "the sample has no test block",
        }
    probability_columns = [f"p_state_{index}" for index in range(detector.selected_states)]
    study = evaluate_swing_lift(
        scored.loc[:, list(OBSERVATION_COLUMNS)].to_numpy(dtype=np.float64),
        scored.loc[:, probability_columns].to_numpy(dtype=np.float64),
        labels["next_swing_direction"].to_numpy(dtype=object),
        labels["horizon"].to_numpy(dtype=np.float64),
        int(test_rows[0]),
        detector.regime_params,
    )
    study["scale"] = "intermediate"
    study["states"] = detector.selected_states
    return study


def _binary_probability(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    params: RegimeParams,
) -> np.ndarray:
    split_at = int(train_labels.size * (1.0 - params.validation_fraction))
    if split_at < params.min_child_samples or split_at >= train_labels.size:
        split_at = train_labels.size
    fit_labels = train_labels[:split_at]
    if len(set(fit_labels.tolist())) < 2:
        raise RegimeError("the swing model fit block has fewer than two directions")
    train = lgb.Dataset(train_features[:split_at], label=fit_labels, free_raw_data=False)
    valid_sets = [train]
    valid_names = ["train"]
    callbacks = [lgb.log_evaluation(period=0)]
    if split_at < train_labels.size and len(set(train_labels[split_at:].tolist())) >= 1:
        valid = lgb.Dataset(train_features[split_at:], label=train_labels[split_at:], reference=train, free_raw_data=False)
        valid_sets.append(valid)
        valid_names.append("validation")
        callbacks.insert(0, lgb.early_stopping(params.early_stopping_rounds, verbose=False))
    booster = lgb.train(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": params.learning_rate,
            "num_leaves": params.num_leaves,
            "min_child_samples": params.min_child_samples,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "seed": params.seed,
            "verbosity": -1,
            "force_col_wise": True,
            "num_threads": 0,
        },
        train,
        num_boost_round=params.n_estimators,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )
    iteration = int(booster.best_iteration or 0) or params.n_estimators
    return np.asarray(booster.predict(test_features, num_iteration=iteration), dtype=np.float64)


def _binary_logloss(labels: np.ndarray, probabilities: np.ndarray) -> float:
    clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped)))


def _naming_paragraph(model: dict) -> str:
    names = set(model["names"])
    if names >= set(CHART_REGIMES):
        return (
            "Four states are named from the training means. The strongest positive trend is bull trending "
            "and the strongest negative trend is bear trending. Of the other two, the lower realized "
            "volatility is the low-volatility range and the higher one is the high-volatility range. "
            "The majority rule is the bar-by-bar label that occurs most often inside the state. "
            "Means are those training rows."
        )
    return (
        "Regime names come from the training means: the highest-volatility state is selloff or rally "
        "according to the sign of its mean return, the lowest-volatility state is quiet, and the "
        "remaining states are ordered by trend strength. The majority rule is the bar-by-bar label "
        "that occurs most often inside the state. Means are those training rows."
    )


def _swing_section(study: dict) -> list[str]:
    lines = [
        "## Swing forecast",
        "",
        (
            "The target is the direction of the next confirmed intermediate swing. "
            "Training rows whose label window reaches the test block are purged. "
            "The regime model adds the filtered state probabilities to the same observations. "
            "Neither model sees a smoothed probability."
        ),
        "",
    ]
    if study.get("reason"):
        lines.extend([study["reason"], ""])
        return lines
    lines.extend(
        [
            (
                f"Purged training rows: {study['purged_rows']}. "
                f"Kept training rows: {study['train_rows']}. Test rows: {study['test_rows']}."
            ),
            "",
            "| model | log loss | accuracy |",
            "| --- | ---: | ---: |",
            f"| observations | {study['baseline_logloss']:.4f} | {study['baseline_accuracy']:.3f} |",
            f"| observations plus filtered regime | {study['regime_logloss']:.4f} | {study['regime_accuracy']:.3f} |",
            "",
            (
                "The filtered regime probabilities lower the test log loss."
                if study["improves"]
                else "The filtered regime probabilities do not lower the test log loss."
            ),
            "",
        ]
    )
    return lines


def render_report(report: dict) -> str:
    """Markdown regime diagnostics."""

    series = report["series"]
    lines = [
        "# Market regime detection",
        "",
        f"Regime detector {report['regime_version']} on feature spec {report['feature_spec_version']}.",
        "",
        "## Observations",
        "",
        "Every column is known at the bar close. Trend strength looks backward.",
        "",
    ]
    for name in OBSERVATION_COLUMNS:
        lines.append(f"- `{name}`: {report['observations'][name]}")
    lines.extend(
        [
            "",
            "## Sample",
            "",
            (
                f"{series['ready_rows']} complete bars"
                + (f" of {series['symbol']} {series['timeframe']}" if series["symbol"] else "")
                + f", from {series['first_open_time_utc']} to {series['last_open_time_utc']}."
            ),
            (
                f"The training prefix is {series['train_rows']} bars through {series['train_last_open_time_utc']}. "
                f"The test block is {series['test_rows']} bars from {series['test_first_open_time_utc']}."
            ),
            (
                "The supervised rule labels the lower and upper training quantiles of trend strength as "
                f"downtrend and uptrend (quantile {report['rule']['trend_quantile']:g}). "
                f"A middle bar whose realized volatility is at or above the training "
                f"{report['rule']['vol_quantile']:g} quantile is volatile. The rest are range."
            ),
            "",
            "## Models",
            "",
            "BIC uses the training-sequence log likelihood. The lower BIC is the selected filter.",
            "",
            "| states | log likelihood | parameters | BIC | converged | test agreement vs classifier | test agreement vs rule |",
            "| ---: | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
    )
    for model in report["models"]:
        lines.append(
            f"| {model['states']} | {model['log_likelihood']:.1f} | {model['parameters']} | {model['bic']:.1f} | "
            f"{'yes' if model['converged'] else 'no'} | {model['comparison']['agreement_vs_classifier']:.3f} | "
            f"{model['comparison']['agreement_vs_rule']:.3f} |"
        )
    lines.extend(
        [
            "",
            (
                f"Selected model: {report['selected_states']} states. "
                f"The supervised classifier's test accuracy against the rule is "
                f"{report['classifier']['test_accuracy']:.3f}."
            ),
            "",
        ]
    )
    for model in report["models"]:
        lines.extend(_model_section(model))
    lines.extend(
        [
            "## Holdout",
            "",
            (
                "State probabilities on a bar are the forward filter: observations through that close. "
                "A forward-backward smooth would use later bars and is not used. "
                "The transition matrix is the one fit on the training prefix. "
                "The test agreement numbers above are computed once, after the models were fit."
            ),
            "",
        ]
    )
    later = report.get("later_experiment")
    if later:
        lines.extend(["## Later experiment", "", later["note"], ""])
    swing = report.get("swing_prediction")
    if swing:
        lines.extend(_swing_section(swing))
    return "\n".join(lines)


def probability_frame(
    observations: pd.DataFrame,
    center: np.ndarray,
    scale: np.ndarray,
    model: FittedHMM,
    *,
    split: np.ndarray | None = None,
) -> pd.DataFrame:
    """Attach filtered probabilities to an observation frame."""

    frame = _require_observations(observations)
    raw = frame.loc[:, list(OBSERVATION_COLUMNS)].to_numpy(dtype=np.float64)
    ready = np.isfinite(raw).all(axis=1)
    probabilities = np.full((len(frame), model.states), np.nan)
    log_likelihood = np.nan
    if ready.any():
        standardized = (raw[ready] - center) / scale
        filtered, log_likelihood = filtered_probabilities(
            standardized, model.means, model.covars, model.transmat, model.startprob
        )
        probabilities[ready] = filtered
    chosen = np.full(len(frame), -1, dtype=np.int64)
    names = np.array([""] * len(frame), dtype=object)
    if ready.any():
        picked = np.argmax(probabilities[ready], axis=1)
        chosen[ready] = picked
        names[ready] = np.asarray(model.names, dtype=object)[picked]
    data = {
        "open_time_ms": frame["open_time_ms"].to_numpy(dtype=np.int64),
        "log_return": raw[:, 0],
        "realized_vol": raw[:, 1],
        "trend_strength": raw[:, 2],
        "volume_behavior": raw[:, 3],
        "state": chosen.astype(np.float64),
        "regime": names,
    }
    data["state"][~ready] = np.nan
    for index in range(model.states):
        data[f"p_state_{index}"] = probabilities[:, index]
    for name in dict.fromkeys(model.names):
        columns = [probabilities[:, index] for index in model.state_index(name)]
        stacked = np.vstack(columns) if columns else np.full((1, len(frame)), np.nan)
        data[f"p_{name}"] = stacked.sum(axis=0)
    if split is not None:
        data["split"] = split
    result = pd.DataFrame(data)
    result.attrs["log_likelihood"] = log_likelihood
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit market-regime HMMs on stored candles.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default="models/regime_detector")
    args = parser.parse_args(argv)
    candles = FeatureStore(args.root).read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise RegimeError(f"no candles stored for {args.symbol} {args.timeframe}")
    detector = train_regime_detector(candles, symbol=args.symbol, timeframe=args.timeframe)
    path = detector.save(args.output)
    selected = detector.selected_model()
    comparison = next(item for item in detector.report["models"] if item["states"] == selected.states)
    print(
        f"saved {path} | selected {selected.states} states | BIC {selected.bic:.1f} | "
        f"test agreement {comparison['comparison']['agreement_vs_classifier']:.3f}"
    )


def _ordered_candles(candles: pd.DataFrame) -> pd.DataFrame:
    required = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in candles.columns]
    if missing:
        raise RegimeError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(required)].copy()
    return frame.sort_values(["open_time_ms", "available_at_ms"], kind="mergesort").reset_index(drop=True)


def _require_observations(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [name for name in ("open_time_ms", *OBSERVATION_COLUMNS) if name not in frame.columns]
    if missing:
        raise RegimeError(f"observations are missing {', '.join(missing)}")
    ordered = frame.sort_values("open_time_ms", kind="mergesort").reset_index(drop=True)
    if ordered["open_time_ms"].duplicated().any():
        raise RegimeError("observation open times must be unique")
    return ordered


def _split_labels(frame: pd.DataFrame, train_fraction: float) -> np.ndarray:
    raw = frame.loc[:, list(OBSERVATION_COLUMNS)].to_numpy(dtype=np.float64)
    ready = np.flatnonzero(np.isfinite(raw).all(axis=1))
    labels = np.array(["unready"] * len(frame), dtype=object)
    if ready.size == 0:
        return labels
    split_at = int(ready.size * train_fraction)
    labels[ready[:split_at]] = "train"
    labels[ready[split_at:]] = "test"
    return labels


def _fit_one_hmm(
    x_train: np.ndarray,
    raw_train: np.ndarray,
    train_rules: np.ndarray,
    x_test: np.ndarray,
    test_rules: np.ndarray,
    test_predicted: np.ndarray,
    states: int,
    params: RegimeParams,
    class_names: tuple[str, ...],
) -> tuple[FittedHMM, dict]:
    best_score = -np.inf
    best_model: GaussianHMM | None = None
    for restart in range(params.n_restarts):
        model = GaussianHMM(
            n_components=states,
            covariance_type="full",
            min_covar=params.min_covar,
            n_iter=params.n_iter,
            tol=params.tolerance,
            random_state=params.seed + restart,
        )
        try:
            model.fit(x_train)
            score = float(model.score(x_train))
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_model = model
    if best_model is None:
        raise RegimeError(f"the {states}-state HMM did not fit")
    probabilities, forward_loglik = filtered_probabilities(
        x_train,
        best_model.means_,
        best_model.covars_,
        best_model.transmat_,
        best_model.startprob_,
    )
    if not np.isfinite(forward_loglik) or abs(forward_loglik - best_score) > 1e-3 * max(1.0, abs(best_score)):
        raise RegimeError(f"the {states}-state filter does not match the fitted likelihood")
    decoded = np.argmax(probabilities, axis=1)
    profiles = _profiles(raw_train, decoded, states)
    names = tuple(_interpret_names(profiles))
    majority = tuple(_majority_name(decoded, train_rules, state) for state in range(states))
    diagnostics = transition_diagnostics(decoded, best_model.transmat_)
    test_probabilities, _ = filtered_probabilities(
        x_test,
        best_model.means_,
        best_model.covars_,
        best_model.transmat_,
        best_model.startprob_,
    )
    test_decoded = np.argmax(test_probabilities, axis=1)
    test_names = np.asarray(majority, dtype=object)[test_decoded]
    test_diagnostics = transition_diagnostics(test_decoded, best_model.transmat_)
    parameters = parameter_count(states, x_train.shape[1])
    bic = -2.0 * best_score + parameters * np.log(x_train.shape[0])
    fitted = FittedHMM(
        states=states,
        means=np.asarray(best_model.means_, dtype=np.float64),
        covars=np.asarray(best_model.covars_, dtype=np.float64),
        transmat=np.asarray(best_model.transmat_, dtype=np.float64),
        startprob=np.asarray(best_model.startprob_, dtype=np.float64),
        log_likelihood=best_score,
        bic=float(bic),
        converged=bool(best_model.monitor_.converged),
        names=names,
    )
    detail = {
        "states": states,
        "log_likelihood": best_score,
        "forward_log_likelihood": forward_loglik,
        "parameters": parameters,
        "bic": float(bic),
        "converged": fitted.converged,
        "names": list(names),
        "majority_rule": list(majority),
        "profiles": profiles,
        "train_path": _json_diagnostics(diagnostics),
        "test_path": _json_diagnostics(test_diagnostics),
        "comparison": _comparison(test_names, test_predicted, test_rules, class_names, majority),
    }
    return fitted, detail


def _interpret_names(profiles: list[dict]) -> list[str]:
    """Unique regime names from training means of return and realized volatility.

    Four states take the chart names: the strongest positive trend is bull
    trending, the strongest negative trend is bear trending, and the other
    two are the low-volatility and high-volatility ranges.
    """

    if len(profiles) == 4:
        return _chart_regime_names(profiles)
    returns = np.array([_or_nan(profile["log_return"]) for profile in profiles], dtype=np.float64)
    vols = np.array([_or_nan(profile["realized_vol"]) for profile in profiles], dtype=np.float64)
    trends = np.array([_or_nan(profile["trend_strength"]) for profile in profiles], dtype=np.float64)
    names = [""] * len(profiles)
    used: set[str] = set()

    def take(state: int, label: str) -> None:
        candidate = label
        suffix = 2
        while candidate in used:
            candidate = f"{label}_{suffix}"
            suffix += 1
        names[state] = candidate
        used.add(candidate)

    stress = int(np.nanargmax(vols))
    if returns[stress] < 0:
        take(stress, "selloff")
    elif returns[stress] > 0:
        take(stress, "rally")
    else:
        take(stress, "volatile")
    quiet = int(np.nanargmin(vols))
    if quiet != stress:
        take(quiet, "quiet")
    remaining = [state for state, name in enumerate(names) if not name]
    remaining.sort(key=lambda state: trends[state])
    if len(remaining) == 1:
        take(remaining[0], "uptrend" if trends[remaining[0]] >= 0 else "downtrend")
    elif len(remaining) >= 2:
        take(remaining[0], "downtrend" if trends[remaining[0]] < 0 else "drift")
        take(remaining[-1], "uptrend" if trends[remaining[-1]] > 0 else "fade")
        for state in remaining[1:-1]:
            take(state, "range")
    return names


def _chart_regime_names(profiles: list[dict]) -> list[str]:
    trends = np.array([_or_nan(profile["trend_strength"]) for profile in profiles], dtype=np.float64)
    vols = np.array([_or_nan(profile["realized_vol"]) for profile in profiles], dtype=np.float64)
    names = [""] * len(profiles)
    bull = int(np.nanargmax(trends))
    bear = int(np.nanargmin(trends))
    if bull == bear:
        order = list(range(len(profiles)))
        return [CHART_REGIMES[index] for index in order]
    names[bull] = "bull_trending"
    names[bear] = "bear_trending"
    remaining = [state for state, name in enumerate(names) if not name]
    remaining.sort(key=lambda state: (vols[state], state))
    names[remaining[0]] = "low_volatility_range"
    names[remaining[1]] = "high_volatility_range"
    return names


def _majority_name(states: np.ndarray, rules: np.ndarray, state: int) -> str:
    mask = states == state
    if not mask.any():
        return "unseen"
    values, counts = np.unique(rules[mask], return_counts=True)
    order = np.lexsort((values.astype(str), -counts))
    return str(values[order[0]])


def _profiles(raw: np.ndarray, states: np.ndarray, size: int) -> list[dict]:
    rows = []
    for state in range(size):
        mask = states == state
        means = raw[mask].mean(axis=0) if mask.any() else np.full(raw.shape[1], np.nan)
        rows.append(
            {
                "state": state,
                "rows": int(mask.sum()),
                "log_return": _finite(means[0]),
                "realized_vol": _finite(means[1]),
                "trend_strength": _finite(means[2]),
                "volume_behavior": _finite(means[3]),
            }
        )
    return rows


def _fit_classifier(
    x_train: np.ndarray,
    train_rules: np.ndarray,
    class_names: list[str],
    params: RegimeParams,
) -> tuple[lgb.Booster, int, tuple[str, ...]]:
    names = tuple(class_names)
    index = {name: position for position, name in enumerate(names)}
    y = np.array([index[name] for name in train_rules], dtype=np.int64)
    split_at = int(y.size * (1.0 - params.validation_fraction))
    if split_at < params.min_child_samples or split_at >= y.size:
        raise RegimeError("the supervised classifier has no validation tail")
    y_fit = y[:split_at]
    y_valid = y[split_at:]
    if len(set(y_fit.tolist())) < 2:
        raise RegimeError("the supervised fit block has fewer than two regimes")
    counts = np.bincount(y_fit, minlength=len(names)).astype(np.float64)
    present = counts > 0
    per_class = np.zeros(len(names), dtype=np.float64)
    per_class[present] = counts[present].sum() / (float(present.sum()) * counts[present])
    weights = per_class[y_fit]
    train = lgb.Dataset(
        x_train[:split_at],
        label=y_fit,
        weight=weights,
        feature_name=list(OBSERVATION_COLUMNS),
        free_raw_data=False,
    )
    valid = lgb.Dataset(
        x_train[split_at:],
        label=y_valid,
        reference=train,
        feature_name=list(OBSERVATION_COLUMNS),
        free_raw_data=False,
    )
    booster = lgb.train(
        {
            "objective": "multiclass",
            "num_class": len(names),
            "metric": "multi_logloss",
            "learning_rate": params.learning_rate,
            "num_leaves": params.num_leaves,
            "min_child_samples": params.min_child_samples,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "seed": params.seed,
            "verbosity": -1,
            "force_col_wise": True,
            "num_threads": 0,
        },
        train,
        num_boost_round=params.n_estimators,
        valid_sets=[valid],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(params.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    iteration = int(booster.best_iteration or 0)
    if iteration < 1:
        iteration = params.n_estimators
    return booster, iteration, names


def _predict_classes(
    classifier: lgb.Booster,
    features: np.ndarray,
    class_names: tuple[str, ...],
    iteration: int,
) -> np.ndarray:
    probabilities = np.asarray(classifier.predict(features, num_iteration=iteration), dtype=np.float64)
    return np.asarray(class_names, dtype=object)[np.argmax(probabilities, axis=1)]


def _comparison(
    hmm_names: np.ndarray,
    classifier_names: np.ndarray,
    rule_names: np.ndarray,
    class_names: tuple[str, ...],
    state_names: tuple[str, ...],
) -> dict:
    labels = list(dict.fromkeys([*class_names, *state_names]))
    return {
        "agreement_vs_classifier": float(np.mean(hmm_names == classifier_names)),
        "agreement_vs_rule": float(np.mean(hmm_names == rule_names)),
        "classifier_vs_rule": float(np.mean(classifier_names == rule_names)),
        "labels": labels,
        "confusion_vs_classifier": _confusion(hmm_names, classifier_names, labels).tolist(),
    }


def _confusion(actual: np.ndarray, predicted: np.ndarray, labels: list[str]) -> np.ndarray:
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    index = {label: position for position, label in enumerate(labels)}
    for row, column in zip(actual, predicted):
        matrix[index[str(row)], index[str(column)]] += 1
    return matrix


def _build_report(
    detector: RegimeDetector,
    usable: pd.DataFrame,
    split_at: int,
    train_rules: np.ndarray,
    test_rules: np.ndarray,
    test_predicted: np.ndarray,
    models: list[dict],
    *,
    symbol: str | None,
    timeframe: str | None,
) -> dict:
    train = usable.iloc[:split_at]
    test = usable.iloc[split_at:]
    return {
        "regime_version": REGIME_VERSION,
        "feature_spec_version": spec_version(detector.feature_params),
        "observations": OBSERVATION_FORMULAS,
        "series": {
            "symbol": symbol,
            "timeframe": timeframe,
            "ready_rows": int(len(usable)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "first_open_time_utc": format_utc(int(usable["open_time_ms"].iloc[0])),
            "last_open_time_utc": format_utc(int(usable["open_time_ms"].iloc[-1])),
            "train_last_open_time_utc": format_utc(int(train["open_time_ms"].iloc[-1])),
            "test_first_open_time_utc": format_utc(int(test["open_time_ms"].iloc[0])),
        },
        "rule": {
            "trend_quantile": detector.regime_params.trend_quantile,
            "vol_quantile": detector.regime_params.vol_quantile,
            "trend_low": detector.trend_low,
            "trend_high": detector.trend_high,
            "vol_cut": detector.vol_cut,
            "train_share": _share(train_rules),
            "test_share": _share(test_rules),
        },
        "classifier": {
            "class_names": list(detector.class_names),
            "test_accuracy": float(np.mean(test_predicted == test_rules)),
            "best_iteration": detector.classifier_iteration,
        },
        "selected_states": detector.selected_states,
        "models": models,
    }


def _model_section(model: dict) -> list[str]:
    lines = [
        f"## {model['states']}-state HMM",
        "",
        _naming_paragraph(model),
        "",
        "| state | regime | majority rule | rows | mean log return | mean realized vol | mean trend strength | mean log volume ratio | persistence | expected bars |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for profile, name, majority, persistence, duration in zip(
        model["profiles"],
        model["names"],
        model["majority_rule"],
        model["train_path"]["persistence"],
        model["train_path"]["expected_duration_bars"],
    ):
        lines.append(
            f"| {profile['state']} | {name} | {majority} | {profile['rows']} | {_fmt(profile['log_return'])} | "
            f"{_fmt(profile['realized_vol'])} | {_fmt(profile['trend_strength'])} | "
            f"{_fmt(profile['volume_behavior'])} | {persistence:.3f} | {_fmt(duration)} |"
        )
    lines.extend(["", "Training transition matrix. Rows are the current state and columns are the next state.", ""])
    lines.extend(_matrix_table(model["names"], model["train_path"]["transition"]))
    lines.extend(
        [
            "",
            "Mean run length of the filtered path, in bars:",
            "",
            "| state | regime | train | test | stationary |",
            "| ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for index, name in enumerate(model["names"]):
        lines.append(
            f"| {index} | {name} | {_fmt(model['train_path']['empirical_mean_duration_bars'][index])} | "
            f"{_fmt(model['test_path']['empirical_mean_duration_bars'][index])} | "
            f"{model['train_path']['stationary'][index]:.3f} |"
        )
    lines.extend(
        [
            "",
            "Test confusion, rows are the HMM state's majority rule and columns are the supervised prediction.",
            "",
        ]
    )
    lines.extend(_matrix_table(model["comparison"]["labels"], model["comparison"]["confusion_vs_classifier"]))
    lines.append("")
    return lines


def _matrix_table(headers: list[str], rows: list[list[float]]) -> list[str]:
    head = "| | " + " | ".join(str(header) for header in headers) + " |"
    rule = "| --- | " + " | ".join("---:" for _ in headers) + " |"
    body = []
    for header, row in zip(headers, rows):
        cells = " | ".join(_fmt(value) if isinstance(value, float) else str(value) for value in row)
        body.append(f"| {header} | {cells} |")
    return [head, rule, *body]


def _json_diagnostics(diagnostics: dict) -> dict:
    return {
        "transition": np.asarray(diagnostics["transition"], dtype=np.float64).tolist(),
        "persistence": np.asarray(diagnostics["persistence"], dtype=np.float64).tolist(),
        "expected_duration_bars": [_finite(value) for value in diagnostics["expected_duration_bars"]],
        "empirical_transition": np.asarray(diagnostics["empirical_transition"], dtype=np.float64).tolist(),
        "empirical_mean_duration_bars": [_finite(value) for value in diagnostics["empirical_mean_duration_bars"]],
        "empirical_persistence": np.asarray(diagnostics["empirical_persistence"], dtype=np.float64).tolist(),
        "stationary": np.asarray(diagnostics["stationary"], dtype=np.float64).tolist(),
    }


def _empirical_transition(states: np.ndarray, size: int) -> np.ndarray:
    counts = np.zeros((size, size), dtype=np.float64)
    if states.size < 2:
        return counts
    for origin, destination in zip(states[:-1], states[1:]):
        counts[int(origin), int(destination)] += 1.0
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)


def _mean_run_length(states: np.ndarray, size: int) -> np.ndarray:
    lengths = [[] for _ in range(size)]
    if states.size == 0:
        return np.full(size, np.nan)
    start = 0
    sequence = np.asarray(states, dtype=np.int64)
    for index in range(1, sequence.size + 1):
        if index == sequence.size or sequence[index] != sequence[start]:
            lengths[int(sequence[start])].append(index - start)
            start = index
    means = np.full(size, np.nan)
    for state, runs in enumerate(lengths):
        if runs:
            means[state] = float(np.mean(runs))
    return means


def _stationary(transmat: np.ndarray) -> np.ndarray:
    matrix = np.asarray(transmat, dtype=np.float64)
    vector = np.full(matrix.shape[0], 1.0 / matrix.shape[0])
    for _ in range(10000):
        updated = vector @ matrix
        updated = np.clip(updated, 0.0, None)
        total = float(updated.sum())
        if total <= 0:
            return np.full(matrix.shape[0], 1.0 / matrix.shape[0])
        updated /= total
        if np.allclose(updated, vector, rtol=0.0, atol=1e-14):
            return updated
        vector = updated
    return vector


def _or_nan(value: object) -> float:
    if value is None:
        return np.nan
    number = float(value)  # type: ignore[arg-type]
    if not np.isfinite(number):
        return np.nan
    return number


def _log_gaussian(observations: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
    samples, width = observations.shape
    states = means.shape[0]
    log_probability = np.empty((samples, states), dtype=np.float64)
    for state in range(states):
        covariance = 0.5 * (covars[state] + covars[state].T)
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0:
            covariance = covariance + np.eye(width) * 1e-6
            sign, logdet = np.linalg.slogdet(covariance)
        precision = np.linalg.inv(covariance)
        diff = observations - means[state]
        quadratic = np.einsum("ti,ij,tj->t", diff, precision, diff)
        log_probability[:, state] = -0.5 * (width * np.log(2.0 * np.pi) + logdet + quadratic)
    return log_probability


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    peak = np.max(values, axis=axis, keepdims=True)
    total = np.sum(np.exp(values - peak), axis=axis, keepdims=True)
    return np.squeeze(peak + np.log(total), axis=axis)


def _share(labels: np.ndarray) -> dict[str, float]:
    counts = {name: int(np.sum(labels == name)) for name in RULE_NAMES}
    total = sum(counts.values()) or 1
    return {name: count / total for name, count in counts.items()}


def _finite(value: float) -> float | None:
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def _fmt(value: object) -> str:
    if value is None:
        return ""
    number = float(value)  # type: ignore[arg-type]
    if not np.isfinite(number):
        return ""
    if abs(number) >= 100 or (number != 0 and abs(number) < 1e-3):
        return f"{number:.4g}"
    return f"{number:.4f}"


if __name__ == "__main__":
    main()
