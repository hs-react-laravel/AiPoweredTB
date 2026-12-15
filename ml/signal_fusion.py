"""SmartBS Prediction Engine: fuse trend, regime, Gaussian, and TCN forecasts.

Each component is already trained. The blend is a ridge regression from those
point-in-time outputs to the ATR-scaled forward return. Coefficients are fit
on the earlier part of the chronological validation block. The ridge penalty
is the one with the lowest MAE on the later part. The cost hurdle is not
searched: it is precommitted at one round trip. The test block is scored once.

The ridge is a filter, not a second forecast. A position takes a component's
side only when the blend has that same sign and both clear the hurdle. On
the validation slice, that confirmed book is deployed only when its net
beats the same component traded raw. A copy of the best component only ties
the winner, so it cannot pass the strict test gate. If no confirmed book
beats its component, the engine stays flat.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.costs import CostModel, funding_times
from data.availability import format_utc
from data.errors import DataError
from features.indicators import atr as wilder_atr
from features.spec import spec_version
from ml.gaussian_direction import CLASS_LABELS, CLASS_NAMES, direction_labels, direction_metrics
from ml.gaussian_direction import GaussianDirection
from ml.regime_detector import RegimeDetector
from ml.tcn_dataset import split_ends
from ml.temporal_cnn import ReturnModel, TCNModel
from ml.trend_scanner import TrendScanner

ENGINE_VERSION = "1.0.0"
ENGINE_NAME = "SmartBS Prediction Engine"
MODEL_NAMES = ("ensemble", "gaussian", "tcn_classification", "tcn_return", "trend", "regime", "flat")
COMPONENT_NAMES = ("gaussian", "tcn_classification", "tcn_return", "trend", "regime")
PENALTIES = (0.1, 1.0, 10.0)
HURDLE = 1.0
MIN_TRADES = 30
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_BLOCK = 10
BOOTSTRAP_QUANTILE = 0.05
BOOTSTRAP_SEED = 0
EDGES = ("g_edge", "c_edge", "r_mean", "trend_edge")


class FusionError(DataError):
    """The prediction engine cannot be fit or applied."""


@dataclass(frozen=True)
class FusionParams:
    """Split, ridge penalties, the precommitted cost hurdle, and the shared direction horizons."""

    horizons: tuple[int, ...] = (1, 4, 8)
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    penalties: tuple[float, ...] = PENALTIES
    hurdle: float = HURDLE
    min_trades: int = MIN_TRADES

    def validate(self) -> None:
        if not self.horizons or tuple(sorted(set(self.horizons))) != tuple(self.horizons):
            raise FusionError("horizons must be unique and listed shortest first")
        if any(isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 for horizon in self.horizons):
            raise FusionError("each horizon must be a positive integer number of bars")
        fractions = (self.train_fraction, self.validation_fraction)
        if any(not np.isfinite(value) or value <= 0 for value in fractions):
            raise FusionError("train and validation fractions must be positive")
        if self.train_fraction + self.validation_fraction >= 1:
            raise FusionError("train and validation fractions must leave a test block")
        if not self.penalties or any(not np.isfinite(value) or value < 0 for value in self.penalties):
            raise FusionError("ridge penalties must be zero or positive")
        if not np.isfinite(self.hurdle) or self.hurdle < 0:
            raise FusionError("the cost hurdle must be zero or positive")
        if isinstance(self.min_trades, bool) or not isinstance(self.min_trades, int) or self.min_trades < 1:
            raise FusionError("the validation book needs a positive minimum trade count")


@dataclass(frozen=True)
class LinearModel:
    """Validation ridge for one horizon, plus the precommitted cost multiple.

    On the blend, the hurdle is infinite when no confirmed component book
    beat its raw component on the validation slice.
    """

    names: tuple[str, ...]
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    residual_std: float
    hurdle: float
    penalty: float

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        values = np.asarray(matrix, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.names):
            raise FusionError("the design matrix does not match this blend")
        ready = np.isfinite(values).all(axis=1)
        output = np.full(values.shape[0], np.nan)
        if not ready.any():
            return output
        width = np.where(self.scale > 0, self.scale, 1.0)
        standardized = (values[ready] - self.center) / width
        output[ready] = self.coefficients[0] + standardized @ self.coefficients[1:]
        return output

    def to_dict(self) -> dict:
        return {
            "names": list(self.names),
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "residual_std": self.residual_std,
            "hurdle": None if math.isinf(self.hurdle) else self.hurdle,
            "penalty": self.penalty,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> LinearModel:
        hurdle = payload["hurdle"]
        model = cls(
            names=tuple(payload["names"]),
            center=np.asarray(payload["center"], dtype=np.float64),
            scale=np.asarray(payload["scale"], dtype=np.float64),
            coefficients=np.asarray(payload["coefficients"], dtype=np.float64),
            residual_std=float(payload["residual_std"]),
            hurdle=math.inf if hurdle is None else float(hurdle),
            penalty=float(payload["penalty"]),
        )
        if model.coefficients.shape != (len(model.names) + 1,):
            raise FusionError("blend coefficients must include an intercept")
        if model.center.shape != (len(model.names),) or model.scale.shape != model.center.shape:
            raise FusionError("blend scale must have one value per feature")
        if not np.isfinite(model.residual_std) or model.residual_std <= 0:
            raise FusionError("residual std must be positive")
        return model


@dataclass
class ComponentBundle:
    """Loaded component models. None of them is refit by the engine."""

    gaussian: GaussianDirection
    tcn: TCNModel
    returns: ReturnModel
    trend: TrendScanner
    regime: RegimeDetector


class PredictionEngine:
    """Validation-fitted blend and the prediction API."""

    version = ENGINE_VERSION
    name = ENGINE_NAME

    def __init__(
        self,
        params: FusionParams,
        costs: CostModel,
        band: float,
        regime_names: tuple[str, ...],
        kept_regimes: tuple[str, ...],
        models: dict[int, LinearModel],
        components: dict[str, str],
        *,
        blend_is_filter: bool = False,
        confirmed: dict[int, str | None] | None = None,
        sources: dict[int, LinearModel] | None = None,
    ) -> None:
        self.params = params
        self.costs = costs
        self.band = float(band)
        self.regime_names = regime_names
        self.kept_regimes = kept_regimes
        self.models = models
        self.components = components
        self.blend_is_filter = blend_is_filter
        self.confirmed = {} if confirmed is None else confirmed
        self.sources = {} if sources is None else sources
        self.bundle: ComponentBundle | None = None
        self.report: dict | None = None

    def predict(self, candles: pd.DataFrame) -> pd.DataFrame:
        """One row per candle and horizon.

        ``expected_return`` is the blend's ATR-scaled mean. It confirms a
        component; it is not the traded forecast. Probabilities integrate a
        Gaussian of that mean and the validation residual width across the
        sideways band. ``uncertainty`` is that residual standard deviation.
        ``position`` is a component's side when the blend has the same sign
        and both clear the precommitted hurdle. Otherwise it is flat.
        """

        if self.bundle is None:
            raise FusionError("predict needs the component models loaded beside the blend")
        frame = build_signal_frame(candles, self.bundle, self.params.horizons, self.band)
        return forecast_frame(frame, self)

    def save(self, directory: str | Path) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "engine_version": ENGINE_VERSION,
            "engine_name": ENGINE_NAME,
            "band": self.band,
            "regime_names": list(self.regime_names),
            "kept_regimes": list(self.kept_regimes),
            "components": self.components,
            "params": {
                "horizons": list(self.params.horizons),
                "train_fraction": self.params.train_fraction,
                "validation_fraction": self.params.validation_fraction,
                "penalties": list(self.params.penalties),
                "hurdle": self.params.hurdle,
                "min_trades": self.params.min_trades,
            },
            "costs": {
                "spread_bps": self.costs.spread_bps,
                "commission_bps": self.costs.commission_bps,
                "slippage_bps": self.costs.slippage_bps,
                "funding_rate": self.costs.funding_rate,
                "funding_interval_ms": self.costs.funding_interval_ms,
                "ambiguity": self.costs.ambiguity,
            },
            "models": {str(horizon): model.to_dict() for horizon, model in self.models.items()},
            "blend_is_filter": self.blend_is_filter,
            "confirmed": {str(horizon): name for horizon, name in self.confirmed.items()},
            "sources": {str(horizon): model.to_dict() for horizon, model in self.sources.items()},
        }
        (path / "engine.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if self.report is not None:
            (path / "fusion_report.json").write_text(
                json.dumps(self.report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            (path / "fusion_report.md").write_text(render_report(self.report), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path, *, root: str | Path | None = None) -> PredictionEngine:
        path = Path(directory)
        payload = json.loads((path / "engine.json").read_text(encoding="utf-8"))
        if payload.get("engine_version") != ENGINE_VERSION:
            raise FusionError(f"engine version {payload.get('engine_version')} is not {ENGINE_VERSION}")
        stored = payload["params"]
        params = FusionParams(
            horizons=tuple(int(horizon) for horizon in stored["horizons"]),
            train_fraction=float(stored["train_fraction"]),
            validation_fraction=float(stored["validation_fraction"]),
            penalties=tuple(float(value) for value in stored["penalties"]),
            hurdle=float(stored["hurdle"]) if "hurdle" in stored else HURDLE,
            min_trades=int(stored["min_trades"]) if "min_trades" in stored else MIN_TRADES,
        )
        params.validate()
        costs = CostModel(**payload["costs"])
        costs.validate()
        models = {int(horizon): LinearModel.from_dict(model) for horizon, model in payload["models"].items()}
        confirmed_payload = payload.get("confirmed", {})
        confirmed = {
            int(horizon): None if name is None else str(name) for horizon, name in confirmed_payload.items()
        }
        sources = {
            int(horizon): LinearModel.from_dict(model) for horizon, model in payload.get("sources", {}).items()
        }
        engine = cls(
            params,
            costs,
            float(payload["band"]),
            tuple(payload["regime_names"]),
            tuple(payload["kept_regimes"]),
            models,
            dict(payload["components"]),
            blend_is_filter=bool(payload.get("blend_is_filter", False)),
            confirmed=confirmed,
            sources=sources,
        )
        base = Path(root) if root is not None else Path()
        components = payload["components"]
        engine.bundle = ComponentBundle(
            gaussian=GaussianDirection.load(base / components["gaussian"]),
            tcn=TCNModel.load(base / components["tcn"]),
            returns=ReturnModel.load(base / components["tcn_return"]),
            trend=TrendScanner.load(base / components["trend"]),
            regime=RegimeDetector.load(base / components["regime"]),
        )
        report_path = path / "fusion_report.json"
        if report_path.is_file():
            engine.report = json.loads(report_path.read_text(encoding="utf-8"))
        return engine


def fit_prediction_engine(
    candles: pd.DataFrame,
    bundle: ComponentBundle,
    params: FusionParams | None = None,
    costs: CostModel | None = None,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    components: dict[str, str] | None = None,
) -> PredictionEngine:
    """Fit the blend on the validation block and score the test block once."""

    params = params or FusionParams()
    costs = costs or CostModel()
    params.validate()
    costs.validate()
    band = _shared_band(bundle)
    horizons = params.horizons
    _require_components(bundle, horizons, band)
    print("building component signals", flush=True)
    frame = build_signal_frame(candles, bundle, horizons, band)
    regime_names = tuple(sorted(name for name in bundle.regime.selected_model().names))
    kept = regime_names[:-1]
    if not kept:
        raise FusionError("the regime model needs at least two names")
    ready = _ready_mask(frame, horizons, regime_names)
    labeled = ready & np.isfinite(frame[[f"y_{horizon}" for horizon in horizons]].to_numpy(dtype=np.float64)).all(axis=1)
    indices = np.flatnonzero(labeled)
    _train, validation, test, purged_train, purged_validation = split_ends(
        indices,
        max(horizons),
        params.train_fraction,
        params.validation_fraction,
    )
    models: dict[int, LinearModel] = {}
    confirmed: dict[int, str | None] = {}
    sources: dict[int, LinearModel] = {}
    blocks = []
    for horizon in horizons:
        print(f"fitting horizon {horizon}", flush=True)
        target = frame[f"y_{horizon}"].to_numpy(dtype=np.float64)
        fitted, scores = _fit_horizon(
            frame,
            target,
            validation,
            test,
            horizon,
            kept,
            params,
            costs,
            band,
        )
        models[horizon] = fitted["ensemble"]
        confirmed[horizon] = scores["confirmed_component"]
        if scores["confirmed_component"] is not None:
            sources[horizon] = fitted[scores["confirmed_component"]]
        blocks.append(scores)
    engine = PredictionEngine(
        params,
        costs,
        band,
        regime_names,
        kept,
        models,
        components or _default_components(),
        blend_is_filter=True,
        confirmed=confirmed,
        sources=sources,
    )
    engine.bundle = bundle
    opens = frame["open_time_ms"].to_numpy(dtype=np.int64)
    engine.report = {
        "engine_version": ENGINE_VERSION,
        "engine_name": ENGINE_NAME,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "series": {
            "symbol": symbol,
            "timeframe": timeframe,
            "rows": int(len(frame)),
            "first_open_time_utc": format_utc(int(opens[0])),
            "last_open_time_utc": format_utc(int(opens[-1])),
        },
        "label": {
            "formula": "r_h(t) = (close[t+h] - close[t]) / ATR[t]",
            "band": band,
            "horizons": list(horizons),
        },
        "costs": {
            "round_trip": round_trip_fraction(costs),
            "spread_bps": costs.spread_bps,
            "commission_bps": costs.commission_bps,
            "slippage_bps": costs.slippage_bps,
            "funding_rate": costs.funding_rate,
        },
        "splits": {
            "purged_train": purged_train,
            "purged_validation": purged_validation,
            "validation_rows": int(validation.size),
            "test_rows": int(test.size),
            "weights_fit_on": "earlier validation slice",
            "penalty_fit_on": "later validation slice, by MAE",
            "hurdle": params.hurdle,
            "position": "component side when the blend agrees and both clear the hurdle",
        },
        "kept_regimes": list(kept),
        "horizons": blocks,
        "gate": _gate(blocks),
    }
    return engine


def build_signal_frame(
    candles: pd.DataFrame,
    bundle: ComponentBundle,
    horizons: tuple[int, ...],
    band: float,
) -> pd.DataFrame:
    """Point-in-time component outputs and the ATR forward return beside them."""

    ordered = _ordered(candles)
    close = ordered["close"].to_numpy(dtype=np.float64)
    atr = wilder_atr(
        ordered["high"].to_numpy(dtype=np.float64),
        ordered["low"].to_numpy(dtype=np.float64),
        close,
        bundle.gaussian.feature_params.atr_length,
    )
    forward = direction_labels(close, atr, horizons, band)
    gaussian = bundle.gaussian.predict(ordered)
    tcn = bundle.tcn.predict(ordered)
    trend = bundle.trend.predict(ordered)
    regime = bundle.regime.predict(ordered)
    distribution = bundle.returns.predict_distribution(ordered, calibrated=True)
    times = ordered["open_time_ms"].to_numpy(dtype=np.int64)
    for name, frame in ("gaussian", gaussian), ("tcn", tcn), ("trend", trend), ("regime", regime):
        _require_clock(name, frame, times)
    data: dict[str, np.ndarray] = {
        "open_time_ms": times,
        "available_at_ms": ordered["available_at_ms"].to_numpy(dtype=np.int64),
        "close": close,
        "atr": atr,
        "trend_edge": trend["strength"].to_numpy(dtype=np.float64),
    }
    for name in sorted({str(item) for item in regime["regime"].tolist() if str(item)} | set(bundle.regime.selected_model().names)):
        column = f"p_{name}"
        if column not in regime.columns:
            raise FusionError(f"regime frame is missing {column}")
        data[column] = regime[column].to_numpy(dtype=np.float64)
    for horizon in horizons:
        data[f"g_down_{horizon}"] = gaussian[f"p_down_{horizon}"].to_numpy(dtype=np.float64)
        data[f"g_side_{horizon}"] = gaussian[f"p_sideways_{horizon}"].to_numpy(dtype=np.float64)
        data[f"g_up_{horizon}"] = gaussian[f"p_up_{horizon}"].to_numpy(dtype=np.float64)
        data[f"c_down_{horizon}"] = tcn[f"p_down_{horizon}"].to_numpy(dtype=np.float64)
        data[f"c_side_{horizon}"] = tcn[f"p_sideways_{horizon}"].to_numpy(dtype=np.float64)
        data[f"c_up_{horizon}"] = tcn[f"p_up_{horizon}"].to_numpy(dtype=np.float64)
        rows = distribution[horizon]
        if len(rows) != len(ordered):
            raise FusionError("the return head does not have one row per candle")
        data[f"r_mean_{horizon}"] = rows[:, 0]
        data[f"y_{horizon}"] = forward[f"return_{horizon}"].to_numpy(dtype=np.float64)
    return pd.DataFrame(data)


def forecast_frame(frame: pd.DataFrame, engine: PredictionEngine) -> pd.DataFrame:
    """Long prediction frame. One row per candle and horizon."""

    cost = round_trip_fraction(engine.costs)
    close = frame["close"].to_numpy(dtype=np.float64)
    atr = frame["atr"].to_numpy(dtype=np.float64)
    known_price = np.isfinite(close) & np.isfinite(atr) & (atr > 0) & (close > 0)
    cost_atr = np.full(len(frame), np.nan)
    cost_atr[known_price] = cost * close[known_price] / atr[known_price]
    pieces = []
    for horizon, model in engine.models.items():
        expected = model.predict(design_matrix(frame, horizon, "ensemble", engine.kept_regimes))
        finite = np.isfinite(expected)
        width = np.full(len(frame), model.residual_std)
        probabilities = class_probabilities(expected, width, engine.band)
        uncertainty = np.full(len(frame), np.nan)
        uncertainty[finite] = model.residual_std
        if engine.blend_is_filter:
            source_name = engine.confirmed.get(horizon)
            source = engine.sources.get(horizon)
            if source_name is None or source is None:
                position = _flat_position(cost_atr)
            else:
                component = source.predict(design_matrix(frame, horizon, source_name, engine.kept_regimes))
                position = confirmed_position(component, expected, cost_atr, engine.params.hurdle)
        else:
            position = gated_position(expected, cost_atr, model.hurdle)
        pieces.append(
            pd.DataFrame(
                {
                    "open_time_ms": frame["open_time_ms"].to_numpy(dtype=np.int64),
                    "available_at_ms": frame["available_at_ms"].to_numpy(dtype=np.int64),
                    "horizon": np.full(len(frame), int(horizon), dtype=np.int64),
                    "expected_return": expected,
                    "p_down": probabilities[:, 0],
                    "p_sideways": probabilities[:, 1],
                    "p_up": probabilities[:, 2],
                    "uncertainty": uncertainty,
                    "position": position,
                    "engine_version": ENGINE_VERSION,
                }
            )
        )
    return pd.concat(pieces, ignore_index=True)


def design_matrix(
    frame: pd.DataFrame,
    horizon: int,
    kind: str,
    kept_regimes: tuple[str, ...],
) -> np.ndarray:
    """Columns used by one model. The ensemble adds regime interactions."""

    names = feature_names(kind, kept_regimes)
    columns = []
    for name in names:
        columns.append(_feature_column(frame, horizon, name))
    return np.column_stack(columns)


def feature_names(kind: str, kept_regimes: tuple[str, ...]) -> tuple[str, ...]:
    if kind == "gaussian":
        return ("g_down", "g_up")
    if kind == "tcn_classification":
        return ("c_down", "c_up")
    if kind == "tcn_return":
        return ("r_mean",)
    if kind == "trend":
        return ("trend_edge",)
    if kind == "regime":
        return tuple(f"p_{name}" for name in kept_regimes)
    if kind == "ensemble":
        base = ("g_down", "g_up", "c_down", "c_up", "r_mean", "trend_edge")
        regimes = tuple(f"p_{name}" for name in kept_regimes)
        crosses = tuple(f"{edge}_x_{name}" for edge in EDGES for name in kept_regimes)
        return base + regimes + crosses
    if kind == "flat":
        return ()
    raise FusionError(f"unknown model {kind}")


def fit_ridge(matrix: np.ndarray, target: np.ndarray, penalty: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intercept plus coefficients on standardized columns. The intercept is not penalized."""

    values = np.asarray(matrix, dtype=np.float64)
    observed = np.asarray(target, dtype=np.float64)
    if values.ndim != 2 or observed.shape != (values.shape[0],) or values.shape[0] < values.shape[1] + 2:
        raise FusionError("ridge needs more rows than features")
    if not np.isfinite(values).all() or not np.isfinite(observed).all():
        raise FusionError("ridge inputs must be finite")
    if not np.isfinite(penalty) or penalty < 0:
        raise FusionError("ridge penalty must be zero or positive")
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


def class_probabilities(mean: np.ndarray, std: np.ndarray, band: float) -> np.ndarray:
    """Integrate a normal over down, sideways, and up. Missing rows stay missing."""

    center = np.asarray(mean, dtype=np.float64)
    width = np.asarray(std, dtype=np.float64)
    probabilities = np.full((center.shape[0], 3), np.nan)
    known = np.isfinite(center) & np.isfinite(width) & (width > 0)
    if not known.any():
        return probabilities
    p_down = _normal_cdf((-band - center[known]) / width[known])
    p_up = 1.0 - _normal_cdf((band - center[known]) / width[known])
    stacked = np.column_stack((p_down, 1.0 - p_down - p_up, p_up))
    stacked = np.clip(stacked, 1e-6, None)
    stacked /= stacked.sum(axis=1, keepdims=True)
    probabilities[known] = stacked
    return probabilities


def round_trip_fraction(costs: CostModel) -> float:
    """Fraction of notional paid to enter and leave. Funding is separate."""

    costs.validate()
    return (costs.spread_bps + 2.0 * costs.slippage_bps + 2.0 * costs.commission_bps) / 10_000.0


def confirmed_position(
    component: np.ndarray,
    blend: np.ndarray,
    cost_atr: np.ndarray,
    hurdle: float,
) -> np.ndarray:
    """Component side when the blend agrees and both clear the hurdle. Otherwise flat."""

    component_side = gated_position(component, cost_atr, hurdle)
    blend_side = gated_position(blend, cost_atr, hurdle)
    position = np.full(component_side.shape, np.nan)
    known = np.isfinite(component_side) & np.isfinite(blend_side)
    if not known.any():
        return position
    chosen = np.zeros(int(known.sum()), dtype=np.float64)
    agree = component_side[known] == blend_side[known]
    active = agree & (component_side[known] != 0.0)
    chosen[active] = component_side[known][active]
    position[known] = chosen
    return position


def gated_position(expected: np.ndarray, cost_atr: np.ndarray, hurdle: float) -> np.ndarray:
    """Sign of the forecast when it clears ``hurdle`` times the ATR cost. Otherwise flat."""

    forecast = np.asarray(expected, dtype=np.float64)
    cost = np.asarray(cost_atr, dtype=np.float64)
    position = np.full(forecast.shape, np.nan)
    known = np.isfinite(forecast) & np.isfinite(cost) & (cost >= 0)
    if not known.any():
        return position
    clear = np.abs(forecast[known]) > hurdle * cost[known]
    chosen = np.zeros(int(known.sum()), dtype=np.float64)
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


def score_policy(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    expected: np.ndarray,
    horizon: int,
    hurdle: float,
    costs: CostModel,
) -> dict:
    """Net simple return of the non-overlapping policy. Flats count as zero."""

    net, gross, traded = _position_paths(frame, decisions, horizon, costs, expected=expected, hurdle=hurdle)
    return _policy_summary(net, gross, traded)


def score_positions(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    sides: np.ndarray,
    horizon: int,
    costs: CostModel,
) -> dict:
    """Net simple return of an already chosen position series. Flats count as zero."""

    net, gross, traded = _position_paths(frame, decisions, horizon, costs, sides=sides)
    return _policy_summary(net, gross, traded)


def render_report(report: dict) -> str:
    """Markdown fusion summary and the cost gate."""

    series = report["series"]
    gate = report["gate"]
    lines = [
        f"# {ENGINE_NAME}",
        "",
        f"Engine {report['engine_version']}.",
        "",
        "## Protocol",
        "",
        (
            f"{series['rows']} bars"
            + (f" of {series['symbol']} {series['timeframe']}" if series["symbol"] else "")
            + f", from {series['first_open_time_utc']} to {series['last_open_time_utc']}."
        ),
        (
            "Component models stay as they were trained. The blend is a ridge from their "
            "point-in-time outputs to the ATR-scaled forward return, and it is used as a "
            "filter rather than a second forecast. Coefficients are fit on the earlier part "
            "of the validation block. The penalty is the lowest MAE on the later "
            f"part ({report['splits']['validation_rows']} validation bars in total). "
            f"The purge drops {report['splits']['purged_train']} training bars and "
            f"{report['splits']['purged_validation']} validation bars whose labels reach the next block. "
            "The test block is scored once."
        ),
        (
            f"Round-trip execution cost is {report['costs']['round_trip'] * 10_000:.2f} bps "
            f"before funding (spread {report['costs']['spread_bps']:g}, "
            f"commission {report['costs']['commission_bps']:g} each side, "
            f"slippage {report['costs']['slippage_bps']:g} each side). "
            f"The cost multiple is precommitted at {report['splits']['hurdle']:g}. "
            "A position takes a component's side only when the blend has the same sign and both "
            "clear that multiple. The confirmed book is deployed only when its validation net "
            "beats the raw component. A copy of the best component ties that component and fails "
            "the strict gate. Otherwise the book is flat. Entries are non-overlapping. "
            "`flat` takes no position."
        ),
        "",
        "## Gate",
        "",
        (
            f"Best individual baseline on test net return: `{gate['best_baseline']}` "
            f"at {gate['best_net_sum']:.6f}. Ensemble net sum is {gate['ensemble_net_sum']:.6f}. "
            f"Incremental value: {'yes' if gate['passed'] else 'no'}."
        ),
        "",
    ]
    for block in report["horizons"]:
        lines.extend(_horizon_lines(block))
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit the SmartBS prediction engine on stored candles.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--output", default="models/prediction_engine")
    parser.add_argument("--gaussian", default="models/gaussian_direction")
    parser.add_argument("--tcn", default="models/temporal_cnn")
    parser.add_argument("--trend", default="models/trend_scanner")
    parser.add_argument("--regime", default="models/regime_detector")
    args = parser.parse_args(argv)
    from feature_store import FeatureStore

    candles = FeatureStore(args.root).read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise FusionError(f"no candles stored for {args.symbol} {args.timeframe}")
    bundle = ComponentBundle(
        gaussian=GaussianDirection.load(args.gaussian),
        tcn=TCNModel.load(args.tcn),
        returns=ReturnModel.load(args.tcn),
        trend=TrendScanner.load(args.trend),
        regime=RegimeDetector.load(args.regime),
    )
    engine = fit_prediction_engine(
        candles,
        bundle,
        symbol=args.symbol,
        timeframe=args.timeframe,
        components={
            "gaussian": args.gaussian,
            "tcn": args.tcn,
            "tcn_return": args.tcn,
            "trend": args.trend,
            "regime": args.regime,
        },
    )
    path = engine.save(args.output)
    gate = engine.report["gate"]
    print(
        f"saved {path} | gate {'pass' if gate['passed'] else 'fail'} | "
        f"ensemble {gate['ensemble_net_sum']:.6f} | best {gate['best_baseline']} {gate['best_net_sum']:.6f}",
        flush=True,
    )


def _fit_horizon(
    frame: pd.DataFrame,
    target: np.ndarray,
    validation: np.ndarray,
    test: np.ndarray,
    horizon: int,
    kept: tuple[str, ...],
    params: FusionParams,
    costs: CostModel,
    band: float,
) -> tuple[dict[str, LinearModel], dict]:
    fitted: dict[str, LinearModel] = {}
    rows = []
    fit_rows, select_rows = _selection_split(validation, horizon)
    select_decisions = nonoverlapping(select_rows, horizon)
    test_decisions = nonoverlapping(test, horizon)
    for kind in ("ensemble",) + COMPONENT_NAMES:
        matrix = design_matrix(frame, horizon, kind, kept)
        fitted[kind] = _select_model(matrix, target, fit_rows, select_rows, kind, kept, params)
    confirmed_name, confirmation = _choose_confirmation(
        frame, select_decisions, fitted, horizon, kept, params, costs
    )
    if confirmed_name is None:
        ensemble = fitted["ensemble"]
        fitted["ensemble"] = LinearModel(
            names=ensemble.names,
            center=ensemble.center,
            scale=ensemble.scale,
            coefficients=ensemble.coefficients,
            residual_std=ensemble.residual_std,
            hurdle=math.inf,
            penalty=ensemble.penalty,
        )
    blend = fitted["ensemble"].predict(design_matrix(frame, horizon, "ensemble", kept))
    for kind in ("ensemble",) + COMPONENT_NAMES:
        chosen = fitted[kind]
        matrix = design_matrix(frame, horizon, kind, kept)
        expected = chosen.predict(matrix)
        if kind == "ensemble" and confirmed_name is not None:
            component = fitted[confirmed_name].predict(design_matrix(frame, horizon, confirmed_name, kept))
            sides = confirmed_position(component, blend, _cost_atr(frame, costs), params.hurdle)
            trading = score_positions(frame, test_decisions, sides, horizon, costs)
        elif kind == "ensemble":
            trading = score_policy(frame, test_decisions, np.zeros(len(frame)), horizon, math.inf, costs)
        else:
            trading = score_policy(frame, test_decisions, expected, horizon, params.hurdle, costs)
        trading["model"] = kind
        trading["hurdle"] = None if math.isinf(chosen.hurdle) else chosen.hurdle
        trading["penalty"] = chosen.penalty
        trading["prediction"] = _prediction_scores(target[test], expected[test], band, chosen.residual_std)
        rows.append(trading)
    flat = score_policy(frame, test_decisions, np.zeros(len(frame)), horizon, math.inf, costs)
    flat["model"] = "flat"
    flat["hurdle"] = None
    flat["penalty"] = None
    flat["prediction"] = None
    rows.append(flat)
    ensemble = fitted["ensemble"]
    chosen_row = next((row for row in confirmation if row["component"] == confirmed_name), None)
    return fitted, {
        "horizon": horizon,
        "fit_rows": int(fit_rows.size),
        "select_rows": int(select_rows.size),
        "residual_std": ensemble.residual_std,
        "penalty": ensemble.penalty,
        "hurdle": None if math.isinf(ensemble.hurdle) else ensemble.hurdle,
        "confirmed_component": confirmed_name,
        "validation_raw_net": None if chosen_row is None else chosen_row["raw_net"],
        "validation_confirmed_net": None if chosen_row is None else chosen_row["confirmed_net"],
        "deployed": confirmed_name is not None,
        "confirmation": confirmation,
        "coefficients": [
            {"name": name, "weight": float(weight)}
            for name, weight in zip(("intercept",) + ensemble.names, ensemble.coefficients)
        ],
        "models": rows,
    }


def _select_model(
    matrix: np.ndarray,
    target: np.ndarray,
    fit_rows: np.ndarray,
    select_rows: np.ndarray,
    kind: str,
    kept: tuple[str, ...],
    params: FusionParams,
) -> LinearModel:
    """Pick the penalty by later-slice MAE. The hurdle stays at the precommitted multiple."""

    model_names = feature_names(kind, kept)
    if len(model_names) != matrix.shape[1]:
        raise FusionError("feature names do not match the design matrix")
    if fit_rows.size == 0 or select_rows.size == 0:
        raise FusionError("the penalty needs both a fit slice and a later validation slice")
    best: LinearModel | None = None
    best_mae = np.inf
    for penalty in params.penalties:
        coefficients, center, scale = fit_ridge(matrix[fit_rows], target[fit_rows], penalty)
        fitted = _apply(matrix[fit_rows], coefficients, center, scale)
        residual = target[fit_rows] - fitted
        width = float(np.std(residual, ddof=1))
        width = width if np.isfinite(width) and width > 1e-3 else 1e-3
        held_out = target[select_rows] - _apply(matrix[select_rows], coefficients, center, scale)
        if not np.isfinite(held_out).all():
            raise FusionError("validation MAE needs a finite later slice")
        mae = float(np.mean(np.abs(held_out)))
        if best is None or mae < best_mae - 1e-15 or (abs(mae - best_mae) <= 1e-15 and penalty > best.penalty):
            best_mae = mae
            best = LinearModel(
                names=model_names,
                center=center,
                scale=scale,
                coefficients=coefficients,
                residual_std=width,
                hurdle=float(params.hurdle),
                penalty=float(penalty),
            )
    if best is None:
        raise FusionError("the validation search did not produce a model")
    return best


def _choose_confirmation(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    fitted: dict[str, LinearModel],
    horizon: int,
    kept: tuple[str, ...],
    params: FusionParams,
    costs: CostModel,
) -> tuple[str | None, list[dict]]:
    """Deploy a confirmed component only when its validation net beats that component raw.

    The eligible book with the largest validation net is the one that is traded.
    Copying the raw winner is not eligible: the confirmed net has to be strictly
    larger, which is also what the test gate requires against the best baseline.
    """

    blend = fitted["ensemble"].predict(design_matrix(frame, horizon, "ensemble", kept))
    cost = _cost_atr(frame, costs)
    chosen: str | None = None
    best_net = -np.inf
    rows = []
    for kind in COMPONENT_NAMES:
        expected = fitted[kind].predict(design_matrix(frame, horizon, kind, kept))
        raw = score_policy(frame, decisions, expected, horizon, params.hurdle, costs)
        sides = confirmed_position(expected, blend, cost, params.hurdle)
        confirmed = score_positions(frame, decisions, sides, horizon, costs)
        beats = confirmed["net_sum"] > raw["net_sum"] + 1e-15
        rows.append(
            {
                "component": kind,
                "raw_net": raw["net_sum"],
                "raw_trades": raw["trades"],
                "confirmed_net": confirmed["net_sum"],
                "confirmed_trades": confirmed["trades"],
                "beats_raw": bool(beats),
            }
        )
        if beats and confirmed["net_sum"] > best_net + 1e-15:
            chosen = kind
            best_net = confirmed["net_sum"]
    return chosen, rows


def _validation_book(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    expected: np.ndarray,
    horizon: int,
    hurdle: float,
    costs: CostModel,
    min_trades: int,
) -> dict:
    """Trade count, mean net per trade, and the block-bootstrap lower bound."""

    net, _gross, traded = _position_paths(frame, decisions, horizon, costs, expected=expected, hurdle=hurdle)
    trade_nets = net[traded]
    count = int(trade_nets.size)
    net_per_trade = None if count == 0 else float(trade_nets.mean())
    lower = None if count < 2 else _block_bootstrap_lower(trade_nets)
    clears_cost = (
        count >= min_trades and net_per_trade is not None and net_per_trade > round_trip_fraction(costs)
    )
    clears_bootstrap = count >= min_trades and lower is not None and lower > 0.0
    return {
        "trades": count,
        "net_per_trade": net_per_trade,
        "bootstrap_lower": lower,
        "deployed": bool(clears_cost or clears_bootstrap),
    }


def _block_bootstrap_lower(values: np.ndarray) -> float:
    """One-sided lower bound on the mean from a circular block bootstrap.

    The block length, draw count, quantile, and seed are fixed. They are not
    chosen from the same book that the bound is asked to clear.
    """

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


def _policy_summary(net: np.ndarray, gross: np.ndarray, traded: np.ndarray) -> dict:
    if net.size == 0:
        raise FusionError("the policy has no decision bars")
    trades = int(traded.sum())
    hits = int(np.sum(traded & (gross > 0)))
    return {
        "decisions": int(net.size),
        "trades": trades,
        "hit_rate": None if trades == 0 else hits / trades,
        "gross_sum": float(gross.sum()),
        "net_sum": float(net.sum()),
        "net_mean": float(net.mean()),
    }


def _cost_atr(frame: pd.DataFrame, costs: CostModel) -> np.ndarray:
    cost = round_trip_fraction(costs)
    close = frame["close"].to_numpy(dtype=np.float64)
    atr = frame["atr"].to_numpy(dtype=np.float64)
    known = np.isfinite(close) & np.isfinite(atr) & (atr > 0) & (close > 0)
    series = np.full(len(frame), np.nan)
    series[known] = cost * close[known] / atr[known]
    return series


def _flat_position(cost_atr: np.ndarray) -> np.ndarray:
    position = np.full(np.asarray(cost_atr).shape, np.nan)
    known = np.isfinite(cost_atr) & (np.asarray(cost_atr, dtype=np.float64) >= 0)
    position[known] = 0.0
    return position


def _position_paths(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    horizon: int,
    costs: CostModel,
    expected: np.ndarray | None = None,
    hurdle: float | None = None,
    sides: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-decision net, gross, and whether that decision took a trade."""

    close = frame["close"].to_numpy(dtype=np.float64)
    atr = frame["atr"].to_numpy(dtype=np.float64)
    available = frame["available_at_ms"].to_numpy(dtype=np.int64)
    cost = round_trip_fraction(costs)
    nets = []
    grosses = []
    traded = []
    for index in decisions:
        exit_index = int(index) + int(horizon)
        if exit_index >= len(close):
            continue
        if atr[index] <= 0 or close[index] <= 0 or not np.isfinite(atr[index]) or not np.isfinite(close[index]):
            continue
        if not np.isfinite(close[exit_index]):
            continue
        if sides is not None:
            side = float(sides[index])
            if not np.isfinite(side):
                continue
        else:
            if expected is None or hurdle is None or not np.isfinite(expected[index]):
                continue
            cost_atr = cost * close[index] / atr[index]
            if abs(float(expected[index])) > hurdle * cost_atr:
                side = float(np.sign(expected[index]))
            else:
                side = 0.0
        gross = side * (close[exit_index] - close[index]) / close[index]
        paid = 0.0
        took = side != 0.0
        if took:
            instants = funding_times(int(available[index]), int(available[exit_index]), costs.funding_interval_ms)
            paid = cost + side * costs.funding_rate * len(instants)
        nets.append(gross - paid)
        grosses.append(gross)
        traded.append(took)
    return (
        np.asarray(nets, dtype=np.float64),
        np.asarray(grosses, dtype=np.float64),
        np.asarray(traded, dtype=bool),
    )


def _selection_split(validation: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit on the earlier validation bars. Score the book after a purge, on the later bars."""

    rows = np.asarray(validation, dtype=np.int64)
    if rows.size < 40:
        raise FusionError("the validation block is too small to separate the fit from the book")
    cut = int(rows.size * 0.7)
    fit_rows = rows[:cut]
    select_rows = rows[cut:]
    boundary = int(select_rows[0])
    fit_rows = fit_rows[fit_rows + int(horizon) < boundary]
    if fit_rows.size < 20 or select_rows.size < 10:
        raise FusionError("the validation split left too few bars to fit or to score the book")
    return fit_rows, select_rows


def _prediction_scores(actual: np.ndarray, expected: np.ndarray, band: float, residual_std: float) -> dict:
    observed = np.asarray(actual, dtype=np.float64)
    forecast = np.asarray(expected, dtype=np.float64)
    known = np.isfinite(observed) & np.isfinite(forecast)
    if int(known.sum()) == 0:
        raise FusionError("prediction scores need a finite test row")
    error = forecast[known] - observed[known]
    correlation = None
    if float(np.std(observed[known])) > 1e-12 and float(np.std(forecast[known])) > 1e-12:
        correlation = float(np.corrcoef(observed[known], forecast[known])[0, 1])
    labels = np.zeros(int(known.sum()))
    labels[observed[known] >= band] = 1.0
    labels[observed[known] <= -band] = -1.0
    probabilities = class_probabilities(forecast[known], np.full(int(known.sum()), residual_std), band)
    predicted = np.asarray(CLASS_LABELS)[np.argmax(probabilities, axis=1)]
    metrics = direction_metrics(labels, predicted, probabilities)
    return {
        "rows": int(known.sum()),
        "mae": float(np.mean(np.abs(error))),
        "correlation": correlation,
        "log_loss": metrics["log_loss"],
        "brier": metrics["brier"],
        "balanced_accuracy": metrics["balanced_accuracy"],
    }


def _gate(blocks: list[dict]) -> dict:
    totals = {name: 0.0 for name in MODEL_NAMES}
    for block in blocks:
        for row in block["models"]:
            totals[row["model"]] += float(row["net_sum"])
    baselines = {name: value for name, value in totals.items() if name != "ensemble"}
    best = max(baselines, key=lambda name: baselines[name])
    return {
        "totals": totals,
        "best_baseline": best,
        "best_net_sum": baselines[best],
        "ensemble_net_sum": totals["ensemble"],
        "passed": bool(totals["ensemble"] > baselines[best]),
    }


def _apply(matrix: np.ndarray, coefficients: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    standardized = (matrix - center) / np.where(scale > 0, scale, 1.0)
    return coefficients[0] + standardized @ coefficients[1:]


def _feature_column(frame: pd.DataFrame, horizon: int, name: str) -> np.ndarray:
    if name == "trend_edge":
        return frame["trend_edge"].to_numpy(dtype=np.float64)
    if name.startswith("p_"):
        return frame[name].to_numpy(dtype=np.float64)
    if "_x_" in name:
        edge, regime = name.split("_x_", 1)
        return _feature_column(frame, horizon, edge) * frame[f"p_{regime}"].to_numpy(dtype=np.float64)
    if name == "g_edge":
        return frame[f"g_up_{horizon}"].to_numpy(dtype=np.float64) - frame[f"g_down_{horizon}"].to_numpy(dtype=np.float64)
    if name == "c_edge":
        return frame[f"c_up_{horizon}"].to_numpy(dtype=np.float64) - frame[f"c_down_{horizon}"].to_numpy(dtype=np.float64)
    return frame[f"{name}_{horizon}"].to_numpy(dtype=np.float64)


def _ready_mask(frame: pd.DataFrame, horizons: tuple[int, ...], regime_names: tuple[str, ...]) -> np.ndarray:
    columns = ["trend_edge", "close", "atr"]
    columns.extend(f"p_{name}" for name in regime_names)
    for horizon in horizons:
        columns.extend(
            [
                f"g_down_{horizon}",
                f"g_up_{horizon}",
                f"c_down_{horizon}",
                f"c_up_{horizon}",
                f"r_mean_{horizon}",
            ]
        )
    values = frame.loc[:, columns].to_numpy(dtype=np.float64)
    return np.isfinite(values).all(axis=1) & (frame["atr"].to_numpy(dtype=np.float64) > 0)


def _shared_band(bundle: ComponentBundle) -> float:
    band = float(bundle.gaussian.direction_params.band)
    if float(bundle.tcn.config.band) != band or float(bundle.returns.config.band) != band:
        raise FusionError("the Gaussian model and the TCN must share the sideways band")
    versions = {
        spec_version(bundle.gaussian.feature_params),
        spec_version(bundle.tcn.feature_params),
        spec_version(bundle.returns.feature_params),
        spec_version(bundle.trend.feature_params),
        spec_version(bundle.regime.feature_params),
    }
    if len(versions) != 1:
        raise FusionError("component feature specs must match")
    return band


def _require_components(bundle: ComponentBundle, horizons: tuple[int, ...], band: float) -> None:
    for horizon in horizons:
        if horizon not in bundle.gaussian.direction_params.horizons:
            raise FusionError(f"the Gaussian model has no horizon {horizon}")
        if horizon not in bundle.tcn.config.horizons or horizon not in bundle.returns.config.horizons:
            raise FusionError(f"the TCN has no horizon {horizon}")
    if float(bundle.gaussian.direction_params.band) != band:
        raise FusionError("band mismatch")


def _require_clock(name: str, frame: pd.DataFrame, times: np.ndarray) -> None:
    observed = frame["open_time_ms"].to_numpy(dtype=np.int64)
    if observed.shape != times.shape or not np.array_equal(observed, times):
        raise FusionError(f"{name} rows are not aligned with the candles")


def _ordered(candles: pd.DataFrame) -> pd.DataFrame:
    required = ("open_time_ms", "available_at_ms", "open", "high", "low", "close", "volume")
    missing = [name for name in required if name not in candles.columns]
    if missing:
        raise FusionError(f"candles are missing {', '.join(missing)}")
    return candles.loc[:, list(required)].sort_values(["open_time_ms", "available_at_ms"], kind="mergesort").reset_index(drop=True)


def _default_components() -> dict[str, str]:
    return {
        "gaussian": "models/gaussian_direction",
        "tcn": "models/temporal_cnn",
        "tcn_return": "models/temporal_cnn",
        "trend": "models/trend_scanner",
        "regime": "models/regime_detector",
    }


def _normal_cdf(values: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(values, dtype=np.float64) / math.sqrt(2.0)))


def _horizon_lines(block: dict) -> list[str]:
    hurdle = "flat" if block["hurdle"] is None else f"{block['hurdle']:g}"
    confirmed = block.get("confirmed_component") or "flat"
    lines = [
        f"## Horizon {block['horizon']}",
        "",
        (
            f"Fit rows {block['fit_rows']}. Validation rows {block['select_rows']}. "
            f"Ensemble residual standard deviation {block['residual_std']:.4f}. "
            f"Penalty {block['penalty']:g} by validation MAE. Cost multiple {hurdle}. "
            f"Confirmed component `{confirmed}`. "
            f"Validation confirmed net {_money(block.get('validation_confirmed_net'))}. "
            f"Validation raw net {_money(block.get('validation_raw_net'))}."
        ),
        "",
        "| component | raw trades | raw net | confirmed trades | confirmed net | beats raw |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in block.get("confirmation", []):
        lines.append(
            f"| {row['component']} | {row['raw_trades']} | {row['raw_net']:.6f} | "
            f"{row['confirmed_trades']} | {row['confirmed_net']:.6f} | "
            f"{'yes' if row['beats_raw'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "| model | decisions | trades | hit rate | gross sum | net sum | net mean | MAE | log loss |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in block["models"]:
        prediction = row["prediction"] or {}
        lines.append(
            f"| {row['model']} | {row['decisions']} | {row['trades']} | {_fmt(row['hit_rate'])} | "
            f"{row['gross_sum']:.6f} | {row['net_sum']:.6f} | {row['net_mean']:.6f} | "
            f"{_fmt(prediction.get('mae'))} | {_fmt(prediction.get('log_loss'))} |"
        )
    weights = sorted(block["coefficients"], key=lambda item: abs(item["weight"]), reverse=True)[:8]
    lines.extend(["", "Largest ensemble weights:", ""])
    lines.append("| feature | weight |")
    lines.append("| --- | ---: |")
    for item in weights:
        lines.append(f"| {item['name']} | {item['weight']:.4f} |")
    lines.append("")
    return lines


def _fmt(value: object) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


def _money(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.6f}"


if __name__ == "__main__":
    main()
