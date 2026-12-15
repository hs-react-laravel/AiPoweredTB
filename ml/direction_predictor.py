"""Fixed-horizon direction and return forecasts.

The label at bar ``t`` is the forward close change measured in ATR:

```
r_h(t) = (close[t + h] - close[t]) / ATR[t]
```

``ATR[t]`` is the Wilder ATR known when the bar closes. The forward close
is the only future input, and it is a label, not a feature. Horizons are
4, 8, 16, 32, and 64 candles. A bar is up when ``r_h`` is at least ``band``,
down when it is at most ``-band``, and sideways inside that band.

The traded forecast is a ridge on point-in-time features and the filtered
regime probabilities. Those probabilities are the current market condition.
The ridge penalty is the one with the lowest MAE on the validation block.
A constant training mean is eligible for the same comparison. The temporal
CNN is scored on the horizons it already has and does not enter the
regression or the position.

The cost hurdle is precommitted at one round trip. It is not chosen by
scanning validation profit. The validation book is deployed only when it
has the minimum trade count and either the mean net per trade exceeds one
round trip or a fixed block-bootstrap lower bound is positive. Otherwise
the position stays flat. Transaction costs use the backtester schedule.
The test block is scored once.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.costs import CostModel
from data.availability import format_utc
from data.errors import DataError
from features.indicators import atr as wilder_atr
from features.pipeline import FeaturePipeline
from features.spec import FeatureParams, spec_version
from ml.gaussian_direction import (
    FEATURE_COLUMNS,
    LABEL_FORMULA,
    direction_labels,
    direction_metrics,
)
from research.purged_split import chronological_split

PREDICTOR_VERSION = "1.0.0"
PREDICTOR_NAME = "SmartBS Direction Predictor"
HORIZONS = (4, 8, 16, 32, 64)
QUANTILES = (0.10, 0.50, 0.90)
PENALTIES = (0.1, 1.0, 10.0, 100.0)
HURDLE = 1.0
MIN_TRADES = 30
PROBABILITY_SCALES = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
VOL_FLOOR = 1e-3
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_BLOCK = 10
BOOTSTRAP_QUANTILE = 0.05
BOOTSTRAP_SEED = 0
KNOTS = 101
FORECAST_COLUMNS = (
    "open_time_ms",
    "available_at_ms",
    "horizon",
    "regime",
    "expected_return",
    "volatility",
    "q10",
    "q50",
    "q90",
    "p_down",
    "p_sideways",
    "p_up",
    "position",
    "predictor_version",
)


class PredictorError(DataError):
    """The direction predictor cannot be fit or applied."""


@dataclass(frozen=True)
class PredictorParams:
    """Horizons, the MAE penalty grid, and the single precommitted cost hurdle."""

    horizons: tuple[int, ...] = HORIZONS
    quantiles: tuple[float, ...] = QUANTILES
    band: float = 0.5
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    penalties: tuple[float, ...] = PENALTIES
    hurdle: float = HURDLE
    min_trades: int = MIN_TRADES
    probability_scales: tuple[float, ...] = PROBABILITY_SCALES
    vol_floor: float = VOL_FLOOR

    def validate(self) -> None:
        _require_horizons(self.horizons)
        if len(self.quantiles) != 3 or tuple(self.quantiles) != tuple(sorted(self.quantiles)):
            raise PredictorError("quantiles must be three increasing probabilities")
        if any(not np.isfinite(value) or not 0 < value < 1 for value in self.quantiles):
            raise PredictorError("each quantile must be strictly between 0 and 1")
        if not np.isfinite(self.band) or self.band <= 0:
            raise PredictorError("band must be a positive finite ATR multiple")
        fractions = (self.train_fraction, self.validation_fraction)
        if any(not np.isfinite(value) or value <= 0 for value in fractions):
            raise PredictorError("train and validation fractions must be positive")
        if self.train_fraction + self.validation_fraction >= 1:
            raise PredictorError("train and validation fractions must leave a test block")
        if not self.penalties or any(not np.isfinite(value) or value <= 0 for value in self.penalties):
            raise PredictorError("ridge penalties must be positive")
        if not np.isfinite(self.hurdle) or self.hurdle < 0:
            raise PredictorError("the cost hurdle must be zero or positive")
        if isinstance(self.min_trades, bool) or not isinstance(self.min_trades, int) or self.min_trades < 1:
            raise PredictorError("the validation book needs a positive minimum trade count")
        if not self.probability_scales or any(
            not np.isfinite(value) or value <= 0 for value in self.probability_scales
        ):
            raise PredictorError("probability scales must be positive")
        if not np.isfinite(self.vol_floor) or self.vol_floor <= 0:
            raise PredictorError("vol_floor must be a positive finite width")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["horizons"] = list(self.horizons)
        payload["quantiles"] = list(self.quantiles)
        payload["penalties"] = list(self.penalties)
        payload["probability_scales"] = list(self.probability_scales)
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> PredictorParams:
        data = dict(payload)
        data["horizons"] = tuple(int(value) for value in data["horizons"])
        data["quantiles"] = tuple(float(value) for value in data["quantiles"])
        data["penalties"] = tuple(float(value) for value in data["penalties"])
        data["probability_scales"] = tuple(float(value) for value in data["probability_scales"])
        params = cls(**data)
        params.validate()
        return params


@dataclass
class LinearSpec:
    """Constant, ridge, or a volatility forecast scaled from a shorter horizon."""

    kind: str
    penalty: float | None
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    reference_horizon: int | None = None

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "penalty": self.penalty,
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "reference_horizon": self.reference_horizon,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> LinearSpec:
        reference = payload.get("reference_horizon")
        spec = cls(
            kind=str(payload["kind"]),
            penalty=None if payload.get("penalty") is None else float(payload["penalty"]),
            center=np.asarray(payload["center"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            coefficients=np.asarray(payload["coefficients"], dtype=np.float64),
            reference_horizon=None if reference is None else int(reference),
        )
        _check_linear(spec)
        return spec


@dataclass
class HorizonFit:
    """Location, volatility, residual shape, and the deployed hurdle for one horizon."""

    horizon: int
    location: LinearSpec
    volatility: LinearSpec
    residual_quantiles: np.ndarray
    residual_knots: np.ndarray
    knot_probs: np.ndarray
    probability_scale: float
    hurdle: float

    def to_dict(self) -> dict:
        return {
            "horizon": self.horizon,
            "location": self.location.to_dict(),
            "volatility": self.volatility.to_dict(),
            "residual_quantiles": self.residual_quantiles.tolist(),
            "residual_knots": self.residual_knots.tolist(),
            "knot_probs": self.knot_probs.tolist(),
            "probability_scale": self.probability_scale,
            "hurdle": None if math.isinf(self.hurdle) else self.hurdle,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> HorizonFit:
        hurdle = payload["hurdle"]
        fit = cls(
            horizon=int(payload["horizon"]),
            location=LinearSpec.from_dict(payload["location"]),
            volatility=LinearSpec.from_dict(payload["volatility"]),
            residual_quantiles=np.asarray(payload["residual_quantiles"], dtype=np.float64),
            residual_knots=np.asarray(payload["residual_knots"], dtype=np.float64),
            knot_probs=np.asarray(payload["knot_probs"], dtype=np.float64),
            probability_scale=float(payload["probability_scale"]),
            hurdle=math.inf if hurdle is None else float(hurdle),
        )
        if fit.residual_quantiles.shape != (3,):
            raise PredictorError("each horizon stores Q10, Q50, and Q90 of the training residual")
        if fit.residual_knots.ndim != 1 or fit.residual_knots.size < 2:
            raise PredictorError("the residual knots must be an increasing grid")
        if fit.knot_probs.shape != fit.residual_knots.shape:
            raise PredictorError("each residual knot needs a probability")
        if not np.isfinite(fit.probability_scale) or fit.probability_scale <= 0:
            raise PredictorError("probability scale must be positive")
        return fit


class DirectionPredictor:
    """Regime-conditioned forward-return distribution and its cost-gated position."""

    version = PREDICTOR_VERSION
    name = PREDICTOR_NAME

    def __init__(
        self,
        feature_params: FeatureParams,
        params: PredictorParams,
        costs: CostModel,
        feature_names: tuple[str, ...],
        condition_names: tuple[str, ...],
        models: dict[int, HorizonFit],
        *,
        regime_path: str | None = None,
        tcn_path: str | None = None,
    ) -> None:
        self.feature_params = feature_params
        self.params = params
        self.costs = costs
        self.feature_names = feature_names
        self.condition_names = condition_names
        self.models = models
        self.regime_path = regime_path
        self.tcn_path = tcn_path
        self.report: dict | None = None

    def predict(
        self,
        candles: pd.DataFrame,
        regime_frame: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """One row per candle and horizon.

        ``expected_return`` is the ATR-scaled ridge forecast. ``volatility``
        is the width of the residual distribution after the validation
        probability scale. ``q10``, ``q50``, and ``q90`` are that
        location-scale distribution. Direction probabilities read the same
        distribution across the sideways band. ``regime`` is the filtered
        market condition. ``position`` follows the conventional forecast
        when it clears the precommitted hurdle.
        """

        if regime_frame is None and self.condition_names:
            if not self.regime_path:
                raise PredictorError("predict needs the filtered regime frame")
            from ml.regime_detector import RegimeDetector

            regime_frame = RegimeDetector.load(self.regime_path).predict(candles)
        frame = build_study_frame(
            candles,
            self.feature_params,
            self.params.horizons,
            self.params.band,
            regime_frame=regime_frame,
            with_labels=False,
        )
        return forecast_frame(frame, self)

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "predictor_version": PREDICTOR_VERSION,
            "predictor_name": PREDICTOR_NAME,
            "feature_spec_version": spec_version(self.feature_params),
            "feature_params": asdict(self.feature_params),
            "feature_names": list(self.feature_names),
            "condition_names": list(self.condition_names),
            "label_formula": LABEL_FORMULA,
            "regime_path": self.regime_path,
            "tcn_path": self.tcn_path,
            "params": self.params.to_dict(),
            "costs": _cost_payload(self.costs),
            "models": {str(horizon): model.to_dict() for horizon, model in self.models.items()},
        }
        (path / "predictor.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if self.report is not None:
            (path / "direction_report.json").write_text(
                json.dumps(self.report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            (path / "direction_report.md").write_text(render_report(self.report), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> DirectionPredictor:
        path = Path(directory)
        payload = json.loads((path / "predictor.json").read_text(encoding="utf-8"))
        if payload.get("predictor_version") != PREDICTOR_VERSION:
            raise PredictorError("predictor checkpoint does not match this model")
        feature_params = FeatureParams(**payload["feature_params"])
        feature_params.validate()
        if spec_version(feature_params) != payload["feature_spec_version"]:
            raise PredictorError("saved feature spec does not match these parameters")
        params = PredictorParams.from_dict(payload["params"])
        models = {int(horizon): HorizonFit.from_dict(model) for horizon, model in payload["models"].items()}
        if set(models) != set(params.horizons):
            raise PredictorError("the checkpoint is missing a horizon")
        predictor = cls(
            feature_params,
            params,
            CostModel(**payload["costs"]),
            tuple(payload["feature_names"]),
            tuple(payload["condition_names"]),
            models,
            regime_path=payload.get("regime_path"),
            tcn_path=payload.get("tcn_path"),
        )
        report_path = path / "direction_report.json"
        if report_path.is_file():
            predictor.report = json.loads(report_path.read_text(encoding="utf-8"))
        return predictor


def fit_direction_predictor(
    candles: pd.DataFrame,
    *,
    regime_frame: pd.DataFrame | None = None,
    supporting: dict[int, np.ndarray] | None = None,
    feature_params: FeatureParams | None = None,
    params: PredictorParams | None = None,
    costs: CostModel | None = None,
    symbol: str = "",
    timeframe: str = "",
    regime_path: str | None = None,
    tcn_path: str | None = None,
) -> DirectionPredictor:
    """Fit the conventional forecasts and score the supporting TCN beside them."""

    feature_params = feature_params or FeatureParams()
    params = params or PredictorParams()
    costs = costs or CostModel()
    feature_params.validate()
    params.validate()
    costs.validate()
    frame = build_study_frame(
        candles,
        feature_params,
        params.horizons,
        params.band,
        regime_frame=regime_frame,
        with_labels=True,
    )
    conditions = condition_columns(frame)
    kept = kept_conditions(conditions)
    supporting_aligned = _align_supporting(frame, supporting)
    predictor = fit_from_frame(
        frame,
        FEATURE_COLUMNS,
        params,
        costs,
        feature_params=feature_params,
        condition_columns=kept,
        supporting=supporting_aligned,
        symbol=symbol,
        timeframe=timeframe,
        regime_path=regime_path,
        tcn_path=tcn_path,
        reference_condition=None if len(conditions) <= 1 else conditions[-1],
    )
    return predictor


def fit_from_frame(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    params: PredictorParams,
    costs: CostModel,
    *,
    feature_params: FeatureParams | None = None,
    condition_columns: tuple[str, ...] = (),
    supporting: dict[int, np.ndarray] | None = None,
    symbol: str = "",
    timeframe: str = "",
    regime_path: str | None = None,
    tcn_path: str | None = None,
    reference_condition: str | None = None,
) -> DirectionPredictor:
    """Fit on a frame that already carries labels, features, and prices."""

    params.validate()
    costs.validate()
    feature_params = feature_params or FeatureParams()
    feature_params.validate()
    names = _design_names(feature_columns, condition_columns)
    matrix = _design_matrix(frame, names)
    prepared = _price_frame(frame)
    models: dict[int, HorizonFit] = {}
    blocks = []
    anchor_raw: np.ndarray | None = None
    anchor_horizon: int | None = None
    for horizon in params.horizons:
        target = _target(prepared, horizon)
        fit, block, raw = _fit_horizon(
            prepared,
            matrix,
            names,
            target,
            horizon,
            params,
            costs,
            anchor_raw=anchor_raw,
            anchor_horizon=anchor_horizon,
            supporting=None if supporting is None else supporting.get(horizon),
        )
        models[horizon] = fit
        blocks.append(block)
        if anchor_raw is None:
            anchor_raw = raw
            anchor_horizon = horizon
    predictor = DirectionPredictor(
        feature_params,
        params,
        costs,
        names,
        condition_columns,
        models,
        regime_path=regime_path,
        tcn_path=tcn_path,
    )
    predictor.report = _report(
        prepared,
        params,
        costs,
        blocks,
        feature_params=feature_params,
        condition_names=condition_columns,
        symbol=symbol,
        timeframe=timeframe,
        reference_condition=reference_condition,
        regime_path=regime_path,
        tcn_path=tcn_path,
    )
    return predictor


def build_study_frame(
    candles: pd.DataFrame,
    feature_params: FeatureParams,
    horizons: tuple[int, ...],
    band: float,
    *,
    regime_frame: pd.DataFrame | None = None,
    with_labels: bool = True,
) -> pd.DataFrame:
    """Point-in-time features, optional regime probabilities, and forward labels."""

    feature_params.validate()
    _require_horizons(horizons)
    if not np.isfinite(band) or band <= 0:
        raise PredictorError("band must be a positive finite ATR multiple")
    ordered = _ordered_candles(candles)
    features = FeaturePipeline(feature_params).generate(ordered)
    if len(features) != len(ordered):
        raise PredictorError("feature rows do not match the candle rows")
    close = ordered["close"].to_numpy(dtype=np.float64)
    scale = wilder_atr(
        ordered["high"].to_numpy(dtype=np.float64),
        ordered["low"].to_numpy(dtype=np.float64),
        close,
        feature_params.atr_length,
    )
    frame = features.copy()
    frame["open_time_ms"] = ordered["open_time_ms"].to_numpy(dtype=np.int64)
    frame["available_at_ms"] = ordered["available_at_ms"].to_numpy(dtype=np.int64)
    frame["close"] = close
    frame["atr"] = scale
    frame["regime"] = ""
    if regime_frame is not None:
        _attach_regime(frame, regime_frame)
    if with_labels:
        labels = direction_labels(close, scale, horizons, band)
        for column in labels.columns:
            frame[column] = labels[column].to_numpy(dtype=np.float64)
    return frame


def forecast_frame(frame: pd.DataFrame, predictor: DirectionPredictor) -> pd.DataFrame:
    """Long forecast. A later row does not change an earlier row's output."""

    matrix = _design_matrix(frame, predictor.feature_names)
    close = frame["close"].to_numpy(dtype=np.float64)
    atr = frame["atr"].to_numpy(dtype=np.float64)
    cost_atr = _cost_atr(close, atr, predictor.costs)
    regime = frame["regime"].astype(str).to_numpy() if "regime" in frame.columns else np.full(len(frame), "")
    anchor_raw = None
    anchor_horizon = None
    rows = []
    for horizon, model in predictor.models.items():
        if model.volatility.kind == "scaled" and model.volatility.reference_horizon != anchor_horizon:
            raise PredictorError("scaled volatility must use the shortest horizon already forecast")
        mean = apply_linear(model.location, matrix)
        raw = raw_volatility(model.volatility, matrix, horizon, anchor_raw, predictor.params.vol_floor)
        if anchor_raw is None:
            anchor_raw = raw
            anchor_horizon = int(horizon)
        width = raw * float(model.probability_scale)
        quantile_rows = location_scale_quantiles(mean, width, model.residual_quantiles)
        probabilities = class_probabilities(
            mean,
            width,
            predictor.params.band,
            model.residual_knots,
            model.knot_probs,
        )
        position = gated_position(mean, cost_atr, model.hurdle)
        block = pd.DataFrame(
            {
                "open_time_ms": frame["open_time_ms"].to_numpy(dtype=np.int64),
                "available_at_ms": frame["available_at_ms"].to_numpy(dtype=np.int64),
                "horizon": np.full(len(frame), int(horizon), dtype=np.int64),
                "regime": regime,
                "expected_return": mean,
                "volatility": width,
                "q10": quantile_rows[:, 0],
                "q50": quantile_rows[:, 1],
                "q90": quantile_rows[:, 2],
                "p_down": probabilities[:, 0],
                "p_sideways": probabilities[:, 1],
                "p_up": probabilities[:, 2],
                "position": position,
                "predictor_version": PREDICTOR_VERSION,
            }
        )
        rows.append(block)
    forecast = pd.concat(rows, ignore_index=True)
    return forecast.loc[:, list(FORECAST_COLUMNS)]


def apply_linear(spec: LinearSpec, matrix: np.ndarray) -> np.ndarray:
    """Intercept plus standardized coefficients. Incomplete rows stay missing."""

    if spec.kind == "scaled":
        raise PredictorError("a scaled volatility forecast needs the shorter horizon")
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != spec.center.shape[0]:
        raise PredictorError("the design matrix does not match this forecast")
    output = np.full(values.shape[0], np.nan)
    ready = np.isfinite(values).all(axis=1)
    if not ready.any():
        return output
    width = np.where(spec.scale > 0, spec.scale, 1.0)
    standardized = (values[ready] - spec.center) / width
    output[ready] = spec.coefficients[0] + standardized @ spec.coefficients[1:]
    return output


def raw_volatility(
    spec: LinearSpec,
    matrix: np.ndarray,
    horizon: int,
    anchor_vol: np.ndarray | None,
    floor: float,
) -> np.ndarray:
    """Positive volatility before the probability scale is applied."""

    if spec.kind == "scaled":
        if anchor_vol is None or spec.reference_horizon is None:
            raise PredictorError("scaled volatility needs the shortest horizon")
        if int(spec.reference_horizon) <= 0 or int(horizon) < int(spec.reference_horizon):
            raise PredictorError("scaled volatility must look at a shorter horizon")
        scaled = np.asarray(anchor_vol, dtype=np.float64) * math.sqrt(int(horizon) / int(spec.reference_horizon))
        return np.maximum(scaled, floor)
    return np.maximum(apply_linear(spec, matrix), floor)


def location_scale_quantiles(mean: np.ndarray, width: np.ndarray, residual_quantiles: np.ndarray) -> np.ndarray:
    """Q10, Q50, and Q90 of a location-scale residual. Missing rows stay missing."""

    center = np.asarray(mean, dtype=np.float64)
    scale = np.asarray(width, dtype=np.float64)
    quantiles = np.asarray(residual_quantiles, dtype=np.float64)
    output = np.full((center.shape[0], 3), np.nan)
    known = np.isfinite(center) & np.isfinite(scale) & (scale > 0)
    if not known.any():
        return output
    output[known] = center[known, None] + scale[known, None] * quantiles
    return output


def class_probabilities(
    mean: np.ndarray,
    width: np.ndarray,
    band: float,
    knots: np.ndarray,
    knot_probs: np.ndarray,
) -> np.ndarray:
    """Direction probabilities from the empirical residual distribution."""

    center = np.asarray(mean, dtype=np.float64)
    scale = np.asarray(width, dtype=np.float64)
    probabilities = np.full((center.shape[0], 3), np.nan)
    known = np.isfinite(center) & np.isfinite(scale) & (scale > 0)
    if not known.any():
        return probabilities
    z_down = (-band - center[known]) / scale[known]
    z_up = (band - center[known]) / scale[known]
    p_down = _empirical_cdf(knots, knot_probs, z_down)
    p_below_up = _empirical_cdf(knots, knot_probs, z_up)
    p_up = 1.0 - p_below_up
    p_side = p_below_up - p_down
    stacked = np.column_stack((p_down, p_side, p_up))
    stacked = np.clip(stacked, 1e-6, None)
    stacked /= stacked.sum(axis=1, keepdims=True)
    probabilities[known] = stacked
    return probabilities


def fit_ridge(matrix: np.ndarray, target: np.ndarray, penalty: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intercept plus coefficients on standardized columns. The intercept is not penalized."""

    values = np.asarray(matrix, dtype=np.float64)
    observed = np.asarray(target, dtype=np.float64)
    if values.ndim != 2 or observed.shape != (values.shape[0],) or values.shape[0] < values.shape[1] + 2:
        raise PredictorError("ridge needs more rows than features")
    if not np.isfinite(values).all() or not np.isfinite(observed).all():
        raise PredictorError("ridge inputs must be finite")
    if not np.isfinite(penalty) or penalty <= 0:
        raise PredictorError("ridge penalty must be positive")
    center = values.mean(axis=0)
    scale = values.std(axis=0, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    standardized = (values - center) / scale
    design = np.column_stack([np.ones(len(standardized)), standardized])
    gram = design.T @ design
    shrink = np.eye(gram.shape[0]) * (penalty * len(standardized))
    shrink[0, 0] = 0.0
    coefficients = np.linalg.solve(gram + shrink, design.T @ observed)
    return coefficients, center, scale


def select_location(
    matrix: np.ndarray,
    target: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
    penalties: tuple[float, ...],
    *,
    anchor_vol: np.ndarray | None = None,
    horizon: int | None = None,
    anchor_horizon: int | None = None,
    vol_floor: float = VOL_FLOOR,
    target_name: str = "return",
) -> tuple[LinearSpec, list[dict]]:
    """Pick the candidate with the lowest validation MAE.

    The constant mean and each ridge are fit on the training rows only.
    A scaled volatility candidate, when supplied, compares
    ``anchor_vol * sqrt(horizon / anchor_horizon)`` on the validation rows.
    Ties prefer the constant, then the scaled forecast, then the heavier penalty.
    """

    if train.size == 0 or validation.size == 0:
        raise PredictorError("MAE selection needs a training block and a validation block")
    observed = np.asarray(target, dtype=np.float64)
    if not np.isfinite(observed[train]).all() or not np.isfinite(observed[validation]).all():
        raise PredictorError("MAE selection needs finite training and validation targets")
    rows: list[tuple[float, tuple, LinearSpec, dict]] = []
    mean = float(observed[train].mean())
    constant = _constant_spec(matrix.shape[1], mean)
    rows.append(
        (
            _mae(observed[validation], np.full(validation.size, mean)),
            (0, 0.0),
            constant,
            {"kind": "constant", "penalty": None, "validation_mae": None, "target": target_name},
        )
    )
    for penalty in penalties:
        coefficients, center, scale = fit_ridge(matrix[train], observed[train], float(penalty))
        spec = LinearSpec("ridge", float(penalty), center, scale, coefficients)
        held_out = apply_linear(spec, matrix[validation])
        rows.append(
            (
                _mae(observed[validation], held_out),
                (2, -float(penalty)),
                spec,
                {"kind": "ridge", "penalty": float(penalty), "validation_mae": None, "target": target_name},
            )
        )
    if anchor_vol is not None and horizon is not None and anchor_horizon is not None:
        scaled = np.asarray(anchor_vol, dtype=np.float64)[validation] * math.sqrt(int(horizon) / int(anchor_horizon))
        scaled = np.maximum(scaled, vol_floor)
        if np.isfinite(scaled).all():
            spec = LinearSpec(
                "scaled",
                None,
                np.zeros(0),
                np.zeros(0),
                np.zeros(0),
                reference_horizon=int(anchor_horizon),
            )
            rows.append(
                (
                    _mae(observed[validation], scaled),
                    (1, 0.0),
                    spec,
                    {
                        "kind": "scaled",
                        "penalty": None,
                        "reference_horizon": int(anchor_horizon),
                        "validation_mae": None,
                        "target": target_name,
                    },
                )
            )
    best_mae, best_rank, best_spec, _best_row = min(rows, key=lambda item: (item[0], item[1]))
    published = []
    for mae, _rank, _spec, row in rows:
        row["validation_mae"] = mae
        published.append(row)
    if not np.isfinite(best_mae):
        raise PredictorError("validation MAE was not finite")
    del best_rank
    return best_spec, published


def round_trip_fraction(costs: CostModel) -> float:
    """Fraction of notional paid to enter and leave. Funding is separate."""

    costs.validate()
    return (costs.spread_bps + 2.0 * costs.slippage_bps + 2.0 * costs.commission_bps) / 10_000.0


def gated_position(expected: np.ndarray, cost_atr: np.ndarray, hurdle: float) -> np.ndarray:
    """Sign of the forecast when it clears ``hurdle`` times the ATR cost. Otherwise flat."""

    forecast = np.asarray(expected, dtype=np.float64)
    cost = np.asarray(cost_atr, dtype=np.float64)
    position = np.full(forecast.shape, np.nan)
    known = np.isfinite(forecast) & np.isfinite(cost) & (cost >= 0)
    if not known.any():
        return position
    chosen = np.zeros(int(known.sum()), dtype=np.float64)
    if np.isfinite(hurdle):
        clear = np.abs(forecast[known]) > hurdle * cost[known]
        chosen[clear] = np.sign(forecast[known][clear])
    position[known] = chosen
    return position


def nonoverlapping(indices: np.ndarray, horizon: int) -> np.ndarray:
    """Decision bars at least ``horizon`` bars apart, in time order."""

    chosen = []
    next_bar = -1
    for index in np.asarray(indices, dtype=np.int64):
        if int(index) >= next_bar:
            chosen.append(int(index))
            next_bar = int(index) + int(horizon)
    return np.asarray(chosen, dtype=np.int64)


def score_book(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    expected: np.ndarray,
    horizon: int,
    hurdle: float,
    costs: CostModel,
) -> dict:
    """Net simple return of one precommitted hurdle. Flat decisions count as zero."""

    net, gross, traded = _position_paths(frame, decisions, horizon, costs, expected=expected, hurdle=hurdle)
    return _policy_summary(net, gross, traded)


def validation_book(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    expected: np.ndarray,
    horizon: int,
    hurdle: float,
    costs: CostModel,
    min_trades: int,
) -> dict:
    """Trade count, mean net per trade, and the fixed block-bootstrap lower bound."""

    net, _gross, traded = _position_paths(frame, decisions, horizon, costs, expected=expected, hurdle=hurdle)
    trade_nets = net[traded]
    count = int(trade_nets.size)
    net_per_trade = None if count == 0 else float(trade_nets.mean())
    lower = None if count < 2 else _block_bootstrap_lower(trade_nets)
    clears_cost = count >= min_trades and net_per_trade is not None and net_per_trade > round_trip_fraction(costs)
    clears_bootstrap = count >= min_trades and lower is not None and lower > 0.0
    return {
        "trades": count,
        "net_per_trade": net_per_trade,
        "bootstrap_lower": lower,
        "net_sum": float(net.sum()) if net.size else 0.0,
        "deployed": bool(clears_cost or clears_bootstrap),
    }


def condition_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    """Filtered regime probabilities, in a stable order. State-level columns stay out."""

    names = [
        column
        for column in frame.columns
        if column.startswith("p_") and not column.startswith("p_state_")
    ]
    return tuple(sorted(names))


def kept_conditions(columns: tuple[str, ...]) -> tuple[str, ...]:
    """Drop the last condition so the probabilities and the intercept are not a simplex."""

    ordered = tuple(sorted(columns))
    if len(ordered) <= 1:
        return ordered
    return ordered[:-1]


def render_report(report: dict) -> str:
    """Markdown summary of the MAE selection, the precommitted hurdle, and the test scores."""

    series = report["series"]
    protocol = report["protocol"]
    lines = [
        f"# {PREDICTOR_NAME}",
        "",
        f"Predictor {report['predictor_version']} on feature spec {report['feature_spec_version']}.",
        "",
        "## Protocol",
        "",
        (
            f"{series['rows']} bars"
            + (f" of {series['symbol']} {series['timeframe']}" if series.get("symbol") else "")
            + f", from {series['first_open_time_utc']} to {series['last_open_time_utc']}."
        ),
        (
            "The forecast is the ATR-scaled forward close at "
            + ", ".join(str(horizon) for horizon in report["horizons"])
            + " candles. Direction probabilities, the return, quantiles Q10 Q50 Q90, "
            "and the volatility forecast are one location-scale distribution per horizon. "
            "Filtered regime probabilities are the current market condition. "
            + _condition_sentence(report)
        ),
        (
            "Each ridge penalty and the training-mean baseline are fit on the purged training block. "
            "The retained forecast is the lowest validation MAE. "
            "A tie keeps the constant, then the shorter-horizon volatility scale, then the heavier penalty. "
            "The temporal CNN is scored on the same validation rows and is left out of that choice, "
            "the ridge, and the position."
        ),
        (
            f"Round-trip execution cost is {report['costs']['round_trip'] * 10_000:.2f} bps "
            f"before funding (spread {report['costs']['spread_bps']:g}, "
            f"commission {report['costs']['commission_bps']:g} each side, "
            f"slippage {report['costs']['slippage_bps']:g} each side). "
            f"The cost multiple is precommitted at {protocol['hurdle']:g}. "
            f"Hurdles evaluated: {', '.join(f'{value:g}' for value in protocol['hurdles_evaluated'])}. "
            f"The validation book is deployed when it has at least {protocol['min_trades']} trades and "
            "either the mean net per trade exceeds one round trip or the block-bootstrap lower bound "
            "is positive. Otherwise the position is flat. Entries are non-overlapping. "
            "The test block is scored once."
        ),
        "",
        "## Deployment",
        "",
        (
            f"Horizons deployed: {', '.join(str(horizon) for horizon in report['deployment']['horizons']) or 'none'}. "
            f"Test net sum of the deployed books is {report['deployment']['test_net_sum']:.6f}. "
            "Scoring every horizon once at the precommitted multiple, including books the validation gate withheld, "
            f"sums to {report['deployment']['precommitted_net_sum']:.6f}."
        ),
        "",
    ]
    for block in report["horizons_report"]:
        lines.extend(_horizon_lines(block))
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit fixed-horizon direction and return forecasts.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default="models/direction_predictor")
    parser.add_argument("--regime", default="models/regime_detector")
    parser.add_argument("--tcn", default="models/temporal_cnn")
    args = parser.parse_args(argv)
    from feature_store import FeatureStore
    from ml.regime_detector import RegimeDetector

    candles = FeatureStore(args.root).read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise PredictorError(f"no candles stored for {args.symbol} {args.timeframe}")
    detector = RegimeDetector.load(args.regime)
    regime_frame = detector.predict(candles)
    supporting = _supporting_means(candles, args.tcn)
    predictor = fit_direction_predictor(
        candles,
        regime_frame=regime_frame,
        supporting=supporting,
        feature_params=detector.feature_params,
        symbol=args.symbol,
        timeframe=args.timeframe,
        regime_path=args.regime,
        tcn_path=args.tcn,
    )
    path = predictor.save(args.output)
    bits = []
    for block in predictor.report["horizons_report"]:
        hurdle = "flat" if block["hurdle"] is None else f"{block['hurdle']:g}"
        bits.append(f"h{block['horizon']} mae {block['test']['mae']:.4f} hurdle {hurdle}")
    print(f"saved {path} | " + " | ".join(bits), flush=True)


def _fit_horizon(
    frame: pd.DataFrame,
    matrix: np.ndarray,
    names: tuple[str, ...],
    target: np.ndarray,
    horizon: int,
    params: PredictorParams,
    costs: CostModel,
    *,
    anchor_raw: np.ndarray | None,
    anchor_horizon: int | None,
    supporting: np.ndarray | None,
) -> tuple[HorizonFit, dict, np.ndarray]:
    eligible = np.isfinite(matrix).all(axis=1) & np.isfinite(target)
    split = chronological_split(
        len(frame),
        train_fraction=params.train_fraction,
        validation_fraction=params.validation_fraction,
        label_horizon=horizon,
    )
    train = split.train[eligible[split.train]]
    validation = split.validation[eligible[split.validation]]
    test = split.test[eligible[split.test]]
    if min(train.size, validation.size, test.size) < matrix.shape[1] + 2:
        raise PredictorError(f"horizon {horizon} does not have enough finite rows to fit a ridge")
    location, location_rows = select_location(matrix, target, train, validation, params.penalties)
    train_mean = apply_linear(location, matrix[train])
    validation_mean = apply_linear(location, matrix[validation])
    residual = np.full(len(frame), np.nan)
    residual[train] = target[train] - train_mean
    residual[validation] = target[validation] - validation_mean
    absolute = np.abs(residual)
    volatility, volatility_rows = select_location(
        matrix,
        absolute,
        train,
        validation,
        params.penalties,
        anchor_vol=anchor_raw,
        horizon=None if anchor_raw is None else horizon,
        anchor_horizon=anchor_horizon,
        vol_floor=params.vol_floor,
        target_name="absolute residual",
    )
    raw = raw_volatility(volatility, matrix, horizon, anchor_raw, params.vol_floor)
    standardized = residual[train] / raw[train]
    standardized = standardized[np.isfinite(standardized)]
    if standardized.size < 20:
        raise PredictorError(f"horizon {horizon} does not have enough residuals to shape the distribution")
    quantiles = np.quantile(standardized, params.quantiles)
    knot_probs = np.linspace(0.0, 1.0, KNOTS)
    knots = _increasing(np.quantile(standardized, knot_probs))
    scale, scale_rows = _select_probability_scale(
        target[validation],
        validation_mean,
        raw[validation],
        params,
        knots,
        knot_probs,
    )
    full_mean = apply_linear(location, matrix)
    decisions = nonoverlapping(validation, horizon)
    book = validation_book(frame, decisions, full_mean, horizon, params.hurdle, costs, params.min_trades)
    hurdle = float(params.hurdle) if book["deployed"] else math.inf
    fit = HorizonFit(
        horizon=horizon,
        location=location,
        volatility=volatility,
        residual_quantiles=np.asarray(quantiles, dtype=np.float64),
        residual_knots=knots,
        knot_probs=knot_probs,
        probability_scale=scale,
        hurdle=hurdle,
    )
    test_mean = full_mean[test]
    width = raw[test] * scale
    quantile_rows = location_scale_quantiles(test_mean, width, fit.residual_quantiles)
    probabilities = class_probabilities(test_mean, width, params.band, knots, knot_probs)
    labels = _classify(target[test], params.band)
    metrics = direction_metrics(labels, np.asarray([-1, 0, 1])[np.argmax(probabilities, axis=1)], probabilities)
    test_decisions = nonoverlapping(test, horizon)
    deployed = score_book(frame, test_decisions, full_mean, horizon, hurdle, costs)
    precommitted = score_book(frame, test_decisions, full_mean, horizon, params.hurdle, costs)
    constant_mean = float(target[train].mean())
    constant_forecast = np.full(len(frame), constant_mean)
    constant_book = score_book(frame, test_decisions, constant_forecast, horizon, params.hurdle, costs)
    supporting_mae = None
    supporting_book = None
    if supporting is not None:
        support = np.asarray(supporting, dtype=np.float64)
        known = np.isfinite(support[validation]) & np.isfinite(target[validation])
        if int(known.sum()) > 0:
            location_rows.append(
                {
                    "kind": "tcn",
                    "penalty": None,
                    "validation_mae": _mae(target[validation][known], support[validation][known]),
                    "target": "return",
                    "eligible": False,
                }
            )
        known_test = np.isfinite(support[test]) & np.isfinite(target[test])
        if int(known_test.sum()) > 0:
            supporting_mae = _mae(target[test][known_test], support[test][known_test])
        supporting_book = score_book(frame, test_decisions, support, horizon, params.hurdle, costs)
    flat = score_book(frame, test_decisions, np.zeros(len(frame)), horizon, math.inf, costs)
    block = {
        "horizon": horizon,
        "purged_train": int(split.purged_train.size),
        "purged_validation": int(split.purged_validation.size),
        "train_rows": int(train.size),
        "validation_rows": int(validation.size),
        "test_rows": int(test.size),
        "return_selection": location_rows,
        "selected_return": {
            "kind": location.kind,
            "penalty": location.penalty,
            "validation_mae": _selected_mae(location_rows, location),
        },
        "volatility_selection": volatility_rows,
        "selected_volatility": {
            "kind": volatility.kind,
            "penalty": volatility.penalty,
            "reference_horizon": volatility.reference_horizon,
            "validation_mae": _selected_mae(volatility_rows, volatility),
        },
        "probability_scale": scale,
        "probability_scales": scale_rows,
        "residual_quantiles": {
            "q10": float(quantiles[0]),
            "q50": float(quantiles[1]),
            "q90": float(quantiles[2]),
        },
        "hurdle": None if math.isinf(hurdle) else hurdle,
        "validation_book": book,
        "coefficients": _coefficient_rows(names, location),
        "test": {
            "rows": int(test.size),
            "mae": _mae(target[test], test_mean),
            "constant_mae": _mae(target[test], np.full(test.size, constant_mean)),
            "supporting_mae": supporting_mae,
            "volatility_mae": _mae(np.abs(target[test] - test_mean), raw[test]),
            "log_loss": metrics["log_loss"],
            "brier": metrics["brier"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "pinball": {
                "q10": _pinball(target[test], quantile_rows[:, 0], params.quantiles[0]),
                "q50": _pinball(target[test], quantile_rows[:, 1], params.quantiles[1]),
                "q90": _pinball(target[test], quantile_rows[:, 2], params.quantiles[2]),
            },
            "models": [
                _model_row("direction", deployed),
                _model_row("precommitted", precommitted),
                _model_row("constant", constant_book),
                _model_row("tcn", supporting_book),
                _model_row("flat", flat),
            ],
        },
    }
    return fit, block, raw


def _select_probability_scale(
    actual: np.ndarray,
    mean: np.ndarray,
    raw_vol: np.ndarray,
    params: PredictorParams,
    knots: np.ndarray,
    knot_probs: np.ndarray,
) -> tuple[float, list[dict]]:
    """Widen or narrow the residual by validation log loss. The hurdle stays put."""

    labels = _classify(actual, params.band)
    rows = []
    best_scale = None
    best_loss = np.inf
    best_distance = np.inf
    for scale in params.probability_scales:
        width = np.maximum(raw_vol, params.vol_floor) * float(scale)
        probabilities = class_probabilities(mean, width, params.band, knots, knot_probs)
        predicted = np.asarray([-1, 0, 1], dtype=np.float64)[np.argmax(probabilities, axis=1)]
        loss = float(direction_metrics(labels, predicted, probabilities)["log_loss"])
        rows.append({"scale": float(scale), "validation_log_loss": loss})
        distance = abs(float(scale) - 1.0)
        if loss < best_loss - 1e-12 or (abs(loss - best_loss) <= 1e-12 and distance < best_distance):
            best_loss = loss
            best_distance = distance
            best_scale = float(scale)
    if best_scale is None:
        raise PredictorError("the probability scale was not fit")
    return best_scale, rows


def _supporting_means(candles: pd.DataFrame, directory: str) -> dict[int, np.ndarray]:
    from ml.temporal_cnn import ReturnModel

    model = ReturnModel.load(directory)
    distribution = model.predict_distribution(candles, calibrated=True)
    ordered = _ordered_candles(candles)
    if len(ordered) != len(next(iter(distribution.values()))):
        raise PredictorError("the TCN forecast does not line up with the candle rows")
    return {int(horizon): rows[:, 0] for horizon, rows in distribution.items()}


def _align_supporting(frame: pd.DataFrame, supporting: dict[int, np.ndarray] | None) -> dict[int, np.ndarray] | None:
    if supporting is None:
        return None
    aligned = {}
    for horizon, values in supporting.items():
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1 or array.shape[0] != len(frame):
            raise PredictorError(f"the supporting forecast at horizon {horizon} must have one value per bar")
        aligned[int(horizon)] = array
    return aligned


def _report(
    frame: pd.DataFrame,
    params: PredictorParams,
    costs: CostModel,
    blocks: list[dict],
    *,
    feature_params: FeatureParams,
    condition_names: tuple[str, ...],
    symbol: str,
    timeframe: str,
    reference_condition: str | None,
    regime_path: str | None,
    tcn_path: str | None,
) -> dict:
    deployed_horizons = [block["horizon"] for block in blocks if block["hurdle"] is not None]
    test_net = 0.0
    precommitted_net = 0.0
    for block in blocks:
        by_name = {row["model"]: row for row in block["test"]["models"]}
        test_net += float(by_name["direction"]["net_sum"])
        precommitted_net += float(by_name["precommitted"]["net_sum"])
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    return {
        "predictor_version": PREDICTOR_VERSION,
        "predictor_name": PREDICTOR_NAME,
        "feature_spec_version": spec_version(feature_params),
        "condition_names": list(condition_names),
        "label_formula": LABEL_FORMULA,
        "horizons": list(params.horizons),
        "quantiles": list(params.quantiles),
        "band": params.band,
        "regime_path": regime_path,
        "tcn_path": tcn_path,
        "reference_condition": reference_condition,
        "protocol": {
            "selection": "validation MAE",
            "hurdle": params.hurdle,
            "hurdles_evaluated": [params.hurdle],
            "min_trades": params.min_trades,
            "tcn_role": "supporting",
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "bootstrap_block": BOOTSTRAP_BLOCK,
            "bootstrap_quantile": BOOTSTRAP_QUANTILE,
        },
        "series": {
            "symbol": symbol,
            "timeframe": timeframe,
            "rows": int(len(frame)),
            "first_open_time_utc": format_utc(int(opens[0])),
            "last_open_time_utc": format_utc(int(opens[-1])),
        },
        "costs": {
            **_cost_payload(costs),
            "round_trip": round_trip_fraction(costs),
        },
        "deployment": {
            "horizons": deployed_horizons,
            "test_net_sum": test_net,
            "precommitted_net_sum": precommitted_net,
        },
        "horizons_report": blocks,
    }


def _horizon_lines(block: dict) -> list[str]:
    hurdle = "flat" if block["hurdle"] is None else f"{block['hurdle']:g}"
    selected = block["selected_return"]
    penalty = selected["kind"] if selected["penalty"] is None else f"ridge penalty {selected['penalty']:g}"
    volatility = block["selected_volatility"]
    vol_name = volatility["kind"] if volatility["penalty"] is None else f"ridge {volatility['penalty']:g}"
    lines = [
        f"## Horizon {block['horizon']}",
        "",
        (
            f"Train rows {block['train_rows']}. Validation rows {block['validation_rows']}. "
            f"Test rows {block['test_rows']}. "
            f"The purge drops {block['purged_train']} training bars and "
            f"{block['purged_validation']} validation bars whose labels reach the next block. "
            f"Return model {penalty}, validation MAE {selected['validation_mae']:.4f}. "
            f"Volatility model {vol_name}, validation MAE {volatility['validation_mae']:.4f}. "
            f"Probability scale {block['probability_scale']:g}. Cost multiple {hurdle}."
        ),
        "",
        "| candidate | penalty | validation MAE | role |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in block["return_selection"]:
        penalty_text = "" if row["penalty"] is None else f"{row['penalty']:g}"
        role = "supporting" if row.get("eligible") is False else "eligible"
        lines.append(f"| {row['kind']} | {penalty_text} | {row['validation_mae']:.4f} | {role} |")
    lines.extend(
        [
            "",
            "| volatility candidate | penalty | validation MAE |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in block["volatility_selection"]:
        penalty_text = "" if row["penalty"] is None else f"{row['penalty']:g}"
        lines.append(f"| {row['kind']} | {penalty_text} | {row['validation_mae']:.4f} |")
    test = block["test"]
    lines.extend(
        [
            "",
            (
                f"Test MAE {test['mae']:.4f}. Constant MAE {test['constant_mae']:.4f}. "
                + (
                    "This horizon has no TCN head."
                    if test["supporting_mae"] is None
                    else f"Supporting TCN MAE {test['supporting_mae']:.4f}."
                )
                + f" Volatility MAE {test['volatility_mae']:.4f}."
            ),
            (
                f"Log loss {test['log_loss']:.4f}. Brier {test['brier']:.4f}. "
                f"Balanced accuracy {_fmt(test['balanced_accuracy'])}."
            ),
            (
                f"Pinball Q10 {test['pinball']['q10']:.4f}, "
                f"Q50 {test['pinball']['q50']:.4f}, "
                f"Q90 {test['pinball']['q90']:.4f}."
            ),
            "",
            "| model | decisions | trades | hit rate | gross sum | net sum |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in test["models"]:
        if row["decisions"] is None:
            lines.append(f"| {row['model']} |  |  |  |  |  |")
            continue
        lines.append(
            f"| {row['model']} | {row['decisions']} | {row['trades']} | {_fmt(row['hit_rate'])} | "
            f"{row['gross_sum']:.6f} | {row['net_sum']:.6f} |"
        )
    lines.extend(["", "Largest return weights:", "", "| feature | weight |", "| --- | ---: |"])
    for row in block["coefficients"][:8]:
        lines.append(f"| {row['name']} | {row['weight']:.4f} |")
    book = block["validation_book"]
    lines.extend(
        [
            "",
            _validation_sentence(book),
            "",
        ]
    )
    return lines


def _coefficient_rows(names: tuple[str, ...], spec: LinearSpec) -> list[dict]:
    if spec.kind != "ridge":
        return [{"name": "intercept", "weight": float(spec.coefficients[0])}] if spec.coefficients.size else []
    labels = ("intercept",) + names
    order = np.argsort(-np.abs(spec.coefficients))
    return [{"name": labels[int(index)], "weight": float(spec.coefficients[int(index)])} for index in order]


def _selected_mae(rows: list[dict], spec: LinearSpec) -> float:
    for row in rows:
        if row["kind"] != spec.kind:
            continue
        if spec.kind == "ridge" and row["penalty"] != spec.penalty:
            continue
        return float(row["validation_mae"])
    raise PredictorError("the selected candidate is missing from the MAE table")


def _model_row(name: str, summary: dict | None) -> dict:
    if summary is None:
        return {
            "model": name,
            "decisions": None,
            "trades": None,
            "hit_rate": None,
            "gross_sum": None,
            "net_sum": None,
        }
    return {"model": name, **summary}


def _constant_spec(width: int, mean: float) -> LinearSpec:
    return LinearSpec(
        "constant",
        None,
        np.zeros(width),
        np.ones(width),
        np.concatenate([[mean], np.zeros(width)]),
    )


def _design_names(feature_columns: tuple[str, ...], condition_columns: tuple[str, ...]) -> tuple[str, ...]:
    if not feature_columns:
        raise PredictorError("the forecast needs at least one feature")
    names = tuple(feature_columns) + tuple(condition_columns)
    if len(set(names)) != len(names):
        raise PredictorError("feature and condition names must be unique")
    for name in names:
        if name.startswith("return_") or name.startswith("label_"):
            raise PredictorError("a forward label cannot be a feature")
    return names


def _design_matrix(frame: pd.DataFrame, names: tuple[str, ...]) -> np.ndarray:
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise PredictorError(f"feature frame is missing {', '.join(missing)}")
    return frame.loc[:, list(names)].to_numpy(dtype=np.float64)


def _price_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = ("open_time_ms", "available_at_ms", "close", "atr")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise PredictorError(f"price frame is missing {', '.join(missing)}")
    return frame


def _target(frame: pd.DataFrame, horizon: int) -> np.ndarray:
    column = f"return_{horizon}"
    if column not in frame.columns:
        raise PredictorError(f"the frame is missing {column}")
    return frame[column].to_numpy(dtype=np.float64)


def _attach_regime(frame: pd.DataFrame, regime_frame: pd.DataFrame) -> None:
    if "open_time_ms" not in regime_frame.columns or "regime" not in regime_frame.columns:
        raise PredictorError("the regime frame needs open_time_ms and regime")
    if regime_frame["open_time_ms"].duplicated().any():
        raise PredictorError("regime rows must have unique open times")
    columns = condition_columns(regime_frame)
    if not columns:
        raise PredictorError("the regime frame needs filtered condition probabilities")
    aligned = regime_frame.set_index("open_time_ms")
    order = frame["open_time_ms"]
    regimes = aligned["regime"].reindex(order.to_numpy())
    frame["regime"] = regimes.astype(object).where(pd.notna(regimes), "").to_numpy()
    for column in columns:
        frame[column] = aligned[column].reindex(order.to_numpy()).to_numpy(dtype=np.float64)


def _cost_atr(close: np.ndarray, atr: np.ndarray, costs: CostModel) -> np.ndarray:
    cost = round_trip_fraction(costs)
    known = np.isfinite(close) & np.isfinite(atr) & (atr > 0) & (close > 0)
    series = np.full(close.shape, np.nan)
    series[known] = cost * close[known] / atr[known]
    return series


def _position_paths(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    horizon: int,
    costs: CostModel,
    *,
    expected: np.ndarray,
    hurdle: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    close = frame["close"].to_numpy(dtype=np.float64)
    atr = frame["atr"].to_numpy(dtype=np.float64)
    available = frame["available_at_ms"].to_numpy(dtype=np.int64)
    index = np.asarray(decisions, dtype=np.int64)
    exit_index = index + int(horizon)
    keep = (index >= 0) & (exit_index < len(close))
    index = index[keep]
    exit_index = exit_index[keep]
    good = (
        np.isfinite(close[index])
        & np.isfinite(close[exit_index])
        & np.isfinite(atr[index])
        & (atr[index] > 0)
        & (close[index] > 0)
    )
    index = index[good]
    exit_index = exit_index[good]
    if index.size == 0:
        raise PredictorError("the policy has no decision bars")
    forecast = np.asarray(expected, dtype=np.float64)[index]
    side = np.zeros(index.shape, dtype=np.float64)
    known = np.isfinite(forecast)
    if np.isfinite(hurdle):
        cost_atr = round_trip_fraction(costs) * close[index] / atr[index]
        clear = known & (np.abs(forecast) > hurdle * cost_atr)
        side[clear] = np.sign(forecast[clear])
    gross = side * (close[exit_index] - close[index]) / close[index]
    took = side != 0.0
    counts = _funding_counts(available[index], available[exit_index], int(costs.funding_interval_ms))
    paid = np.zeros(index.shape, dtype=np.float64)
    paid[took] = round_trip_fraction(costs) + side[took] * float(costs.funding_rate) * counts[took]
    return gross - paid, gross, took


def _funding_counts(opens: np.ndarray, closes: np.ndarray, interval: int) -> np.ndarray:
    first = (opens // interval + 1) * interval
    counts = np.zeros(opens.shape, dtype=np.int64)
    hit = first <= closes
    counts[hit] = (closes[hit] - first[hit]) // interval + 1
    return counts


def _policy_summary(net: np.ndarray, gross: np.ndarray, traded: np.ndarray) -> dict:
    trades = int(traded.sum())
    hits = int(np.sum(traded & (gross > 0)))
    return {
        "decisions": int(net.size),
        "trades": trades,
        "hit_rate": None if trades == 0 else hits / trades,
        "gross_sum": float(gross.sum()),
        "net_sum": float(net.sum()),
    }


def _block_bootstrap_lower(values: np.ndarray) -> float:
    """One-sided lower bound on the mean. The block length, draws, and seed are fixed."""

    series = np.asarray(values, dtype=np.float64)
    count = int(series.size)
    if count < 2 or not np.isfinite(series).all():
        return -math.inf
    width = min(BOOTSTRAP_BLOCK, count)
    blocks = (count + width - 1) // width
    starts = np.random.default_rng(BOOTSTRAP_SEED).integers(0, count, size=(BOOTSTRAP_DRAWS, blocks))
    index = (starts[..., None] + np.arange(width)) % count
    means = series[index].reshape(BOOTSTRAP_DRAWS, blocks * width)[:, :count].mean(axis=1)
    return float(np.quantile(means, BOOTSTRAP_QUANTILE))


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    error = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    if error.size == 0 or not np.isfinite(error).all():
        raise PredictorError("MAE needs a finite forecast and a finite target")
    return float(np.mean(np.abs(error)))


def _pinball(actual: np.ndarray, quantile: np.ndarray, level: float) -> float:
    error = np.asarray(actual, dtype=np.float64) - np.asarray(quantile, dtype=np.float64)
    if not np.isfinite(error).all():
        raise PredictorError("pinball loss needs a finite quantile forecast")
    loss = np.where(error >= 0, level * error, (level - 1.0) * error)
    return float(np.mean(loss))


def _classify(values: np.ndarray, band: float) -> np.ndarray:
    label = np.zeros(values.shape, dtype=np.float64)
    label[values >= band] = 1.0
    label[values <= -band] = -1.0
    return label


def _empirical_cdf(knots: np.ndarray, probs: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.interp(np.asarray(values, dtype=np.float64), knots, probs, left=0.0, right=1.0)


def _increasing(values: np.ndarray) -> np.ndarray:
    knots = np.asarray(values, dtype=np.float64).copy()
    for index in range(1, knots.size):
        if knots[index] <= knots[index - 1]:
            knots[index] = knots[index - 1] + 1e-9
    return knots


def _cost_payload(costs: CostModel) -> dict:
    return {
        "spread_bps": costs.spread_bps,
        "commission_bps": costs.commission_bps,
        "slippage_bps": costs.slippage_bps,
        "funding_rate": costs.funding_rate,
        "funding_interval_ms": costs.funding_interval_ms,
        "ambiguity": costs.ambiguity,
    }


def _ordered_candles(candles: pd.DataFrame) -> pd.DataFrame:
    required = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in candles.columns]
    if missing:
        raise PredictorError(f"candles are missing {', '.join(missing)}")
    frame = candles.loc[:, list(required)].copy()
    return frame.sort_values(["open_time_ms", "available_at_ms"], kind="mergesort").reset_index(drop=True)


def _require_horizons(horizons: tuple[int, ...]) -> tuple[int, ...]:
    if not horizons:
        raise PredictorError("horizons must include at least one lookforward")
    ordered = []
    for horizon in horizons:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise PredictorError("each horizon must be a positive integer number of bars")
        ordered.append(horizon)
    if len(set(ordered)) != len(ordered):
        raise PredictorError("horizons must be unique")
    if tuple(sorted(ordered)) != tuple(horizons):
        raise PredictorError("horizons must be listed shortest first")
    return tuple(ordered)


def _check_linear(spec: LinearSpec) -> None:
    if spec.kind == "scaled":
        if spec.reference_horizon is None or spec.reference_horizon < 1:
            raise PredictorError("scaled volatility needs the shorter horizon")
        return
    if spec.kind not in {"constant", "ridge"}:
        raise PredictorError("a forecast must be constant, ridge, or scaled")
    if spec.coefficients.shape != (spec.center.shape[0] + 1,):
        raise PredictorError("forecast coefficients must include an intercept")
    if spec.scale.shape != spec.center.shape:
        raise PredictorError("forecast scale must have one value per feature")


def _validation_sentence(book: dict) -> str:
    if book["trades"] == 0:
        detail = "Validation trades 0."
    elif book["bootstrap_lower"] is None:
        detail = f"Validation trades {book['trades']}. Net per trade {book['net_per_trade']:.6f}."
    else:
        detail = (
            f"Validation trades {book['trades']}. "
            f"Net per trade {book['net_per_trade']:.6f}. "
            f"Bootstrap lower bound {book['bootstrap_lower']:.6f}."
        )
    return detail + f" Deployed: {'yes' if book['deployed'] else 'no'}."


def _condition_sentence(report: dict) -> str:
    if report.get("reference_condition"):
        return f"The reference condition left out of the ridge is `{report['reference_condition']}`."
    if report.get("condition_names"):
        return "The filtered regime probability enters the ridge."
    return "The ridge uses the point-in-time feature row."


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


if __name__ == "__main__":
    main()
