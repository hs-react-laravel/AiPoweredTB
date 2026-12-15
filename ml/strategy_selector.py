"""Strategy router for trend-following, mean-reversion, and no-trade.

SmartBS Market Intelligence v1 reads a fitted regime filter and, when one is
available, the trend scanner's class probabilities. Both are known at the bar
close. The fixed router maps each regime name to the eligible family:

- bull trending, bear trending, uptrend, downtrend, rally, and selloff follow the trend
- a low-volatility range, and quiet, range, drift, and fade, fade the trailing stretch
- a high-volatility range, and volatile, stand aside

Flat is always eligible. A bar whose filtered distribution is diffuse, or whose
confidence is below the threshold, stands aside. That is the conservative fallback.

The learned router is a gradient-boosted classifier. Its label is the family of
the training-quantile rule: downtrend and uptrend follow the trend, range fades,
and volatile stands aside. Its features are the filtered state probabilities,
the confidence and entropy of that distribution, and the trend model's
probabilities. A completed trade's return is not a feature and not a label.

After both routes are fixed, the test block scores a one-position proxy. Trend
takes the sign of the trailing trend strength. Reversion takes the opposite
sign. Flat earns zero. That score is written into the report and is not read
back by either router.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from data.availability import format_utc
from data.errors import DataError
from ml.regime_detector import rule_labels

INTELLIGENCE_NAME = "SmartBS Market Intelligence v1"
SELECTOR_VERSION = "1.0.0"
FAMILIES = ("trend", "reversion", "flat")
FAMILY_INDEX = {name: index for index, name in enumerate(FAMILIES)}

# Trading family plus flat. Flat is the no-trade choice, including the fallback.
ELIGIBLE: dict[str, frozenset[str]] = {
    "bull_trending": frozenset({"trend", "flat"}),
    "bear_trending": frozenset({"trend", "flat"}),
    "uptrend": frozenset({"trend", "flat"}),
    "downtrend": frozenset({"trend", "flat"}),
    "rally": frozenset({"trend", "flat"}),
    "selloff": frozenset({"trend", "flat"}),
    "low_volatility_range": frozenset({"reversion", "flat"}),
    "quiet": frozenset({"reversion", "flat"}),
    "range": frozenset({"reversion", "flat"}),
    "drift": frozenset({"reversion", "flat"}),
    "fade": frozenset({"reversion", "flat"}),
    "high_volatility_range": frozenset({"flat"}),
    "volatile": frozenset({"flat"}),
}

# Side implied by a directional regime. Reversion regimes fade trend strength instead.
DIRECTION = {
    "bull_trending": "long",
    "uptrend": "long",
    "rally": "long",
    "bear_trending": "short",
    "downtrend": "short",
    "selloff": "short",
}

RULE_FAMILY = {
    "uptrend": "trend",
    "downtrend": "trend",
    "range": "reversion",
    "volatile": "flat",
}

LEARNED_FEATURES = (
    "confidence",
    "uncertainty",
    "p_state_0",
    "p_state_1",
    "p_state_2",
    "p_state_3",
    "p_bearish",
    "p_neutral",
    "p_bullish",
    "trend_model_strength",
    "trend_model_present",
)

# Kept out of the booster. The rule label is derived from the first two, and the
# last two are evaluation-only quantities.
EXCLUDED_FEATURES = ("trend_strength", "realized_vol", "log_return", "future_return", "utility")

MAX_STATES = 4


class SelectorError(DataError):
    """The strategy router cannot be fit or applied."""


@dataclass(frozen=True)
class SelectorParams:
    """Confidence gates, the utility horizon, and the learned router."""

    min_confidence: float = 0.55
    max_uncertainty: float = 0.80
    min_family_mass: float = 0.50
    min_stretch: float = 0.25
    utility_horizon: int = 16
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    policy: str = "fixed"
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 80
    early_stopping_rounds: int = 30
    seed: int = 7

    def validate(self) -> None:
        for name, value in (
            ("min_confidence", self.min_confidence),
            ("max_uncertainty", self.max_uncertainty),
            ("min_family_mass", self.min_family_mass),
        ):
            if not np.isfinite(value) or not 0 < value <= 1:
                raise SelectorError(f"{name} must be in (0, 1]")
        if not np.isfinite(self.min_stretch) or self.min_stretch < 0:
            raise SelectorError("min_stretch must be zero or a positive trend-strength band")
        if self.policy not in ("fixed", "learned", "agree"):
            raise SelectorError("policy must be fixed, learned, or agree")
        if not np.isfinite(self.train_fraction) or not 0.5 <= self.train_fraction < 1:
            raise SelectorError("train_fraction must be from 0.5 up to but not including 1")
        if not np.isfinite(self.validation_fraction) or not 0 < self.validation_fraction < 0.5:
            raise SelectorError("validation_fraction must be between 0 and 0.5")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise SelectorError("learning_rate must be positive")
        integers = {
            "utility_horizon": self.utility_horizon,
            "n_estimators": self.n_estimators,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "early_stopping_rounds": self.early_stopping_rounds,
            "seed": self.seed,
        }
        for name, value in integers.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise SelectorError(f"{name} must be a positive integer")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> SelectorParams:
        params = cls(**payload)
        params.validate()
        return params


def primary_family(regime: str) -> str:
    """The family the fixed router emits when the posterior clears the gates."""

    choices = ELIGIBLE.get(str(regime))
    if not choices:
        return "flat"
    trading = choices - {"flat"}
    if not trading:
        return "flat"
    if len(trading) != 1:
        raise SelectorError(f"{regime} has more than one trading family")
    return next(iter(trading))


def eligible_families(regime: str) -> frozenset[str]:
    """Families the fixed router may emit for this regime, including no-trade."""

    return ELIGIBLE.get(str(regime), frozenset({"flat"}))


def normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Entropy of each row divided by log(K). Zero is a point mass and one is uniform."""

    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise SelectorError("entropy is defined for two or more states")
    logged = np.zeros(probs.shape, dtype=np.float64)
    positive = probs > 0
    logged[positive] = probs[positive] * np.log(probs[positive])
    entropy = -logged.sum(axis=1)
    scale = np.log(probs.shape[1])
    return entropy / scale


def rule_family_labels(
    trend_strength: np.ndarray,
    realized_vol: np.ndarray,
    *,
    trend_low: float,
    trend_high: float,
    vol_cut: float,
) -> np.ndarray:
    """Map the point-in-time regime rule onto trend, reversion, or flat.

    The thresholds are the ones frozen on the training prefix. The inputs are
    the trailing trend strength and realized volatility of the current bar.
    """

    rules = rule_labels(
        trend_strength,
        realized_vol,
        trend_low=trend_low,
        trend_high=trend_high,
        vol_cut=vol_cut,
    )
    return np.array([RULE_FAMILY.get(str(name), "") for name in rules], dtype=object)


def build_learned_matrix(
    state_probabilities: np.ndarray,
    trend_probabilities: np.ndarray | None = None,
    trend_model_strength: np.ndarray | None = None,
    trend_model_present: np.ndarray | None = None,
) -> np.ndarray:
    """Rows of ``LEARNED_FEATURES``. Missing trend-model inputs stay at zero."""

    probs = np.asarray(state_probabilities, dtype=np.float64)
    if probs.ndim != 2 or not 2 <= probs.shape[1] <= MAX_STATES:
        raise SelectorError(f"state probabilities must have 2 to {MAX_STATES} columns")
    rows, states = probs.shape
    ready = np.isfinite(probs).all(axis=1)
    confidence = np.zeros(rows, dtype=np.float64)
    uncertainty = np.zeros(rows, dtype=np.float64)
    if ready.any():
        confidence[ready] = probs[ready].max(axis=1)
        uncertainty[ready] = normalized_entropy(probs[ready])
    padded = np.zeros((rows, MAX_STATES), dtype=np.float64)
    finite = np.where(np.isfinite(probs), probs, 0.0)
    padded[:, :states] = finite
    if trend_probabilities is None:
        trend_probabilities = np.zeros((rows, 3), dtype=np.float64)
    else:
        trend_probabilities = np.asarray(trend_probabilities, dtype=np.float64)
        if trend_probabilities.shape != (rows, 3):
            raise SelectorError("trend probabilities must have one bearish, neutral, and bullish column")
        trend_probabilities = np.where(np.isfinite(trend_probabilities), trend_probabilities, 0.0)
    if trend_model_strength is None:
        trend_model_strength = np.zeros(rows, dtype=np.float64)
    else:
        trend_model_strength = np.asarray(trend_model_strength, dtype=np.float64)
        if trend_model_strength.shape != (rows,):
            raise SelectorError("trend_model_strength must have one value per row")
        trend_model_strength = np.where(np.isfinite(trend_model_strength), trend_model_strength, 0.0)
    if trend_model_present is None:
        trend_model_present = np.zeros(rows, dtype=np.float64)
    else:
        trend_model_present = np.asarray(trend_model_present, dtype=np.float64)
        if trend_model_present.shape != (rows,):
            raise SelectorError("trend_model_present must have one value per row")
    return np.column_stack(
        [
            confidence,
            uncertainty,
            padded,
            trend_probabilities,
            trend_model_strength,
            trend_model_present,
        ]
    )


def route_fixed(
    regime: np.ndarray,
    probabilities: np.ndarray,
    state_names: tuple[str, ...],
    trend_strength: np.ndarray,
    params: SelectorParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fixed family, side, fallback flag, confidence, and uncertainty.

    Unready rows stay empty. A ready row that fails a gate is flat and marked
    as a fallback. Volatile is flat without that mark: no-trade is its family.
    """

    params.validate()
    regime = np.asarray(regime, dtype=object)
    probs = np.asarray(probabilities, dtype=np.float64)
    trend = np.asarray(trend_strength, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(state_names):
        raise SelectorError("each state needs one probability column")
    if not (len(regime) == len(trend) == len(probs)):
        raise SelectorError("regime, probabilities, and trend strength must share a length")
    rows = len(regime)
    ready = np.isfinite(probs).all(axis=1)
    confidence = np.full(rows, np.nan)
    uncertainty = np.full(rows, np.nan)
    if ready.any():
        confidence[ready] = probs[ready].max(axis=1)
        uncertainty[ready] = normalized_entropy(probs[ready])

    family = np.array([""] * rows, dtype=object)
    side = np.array([""] * rows, dtype=object)
    fallback = np.zeros(rows, dtype=bool)
    if not ready.any():
        return family, side, fallback, confidence, uncertainty

    known = np.fromiter((str(name) in ELIGIBLE for name in regime), dtype=bool, count=rows)
    confident = confidence >= params.min_confidence
    settled = uncertainty <= params.max_uncertainty
    gated = ready & ~(confident & settled & known)
    family[gated] = "flat"
    fallback[gated] = True

    primary = np.array([primary_family(str(name)) for name in regime], dtype=object)
    mass = _family_mass(probs, state_names, primary)
    open_rows = ready & confident & settled & known
    designated_flat = open_rows & (primary == "flat")
    family[designated_flat] = "flat"

    trend_rows = open_rows & (primary == "trend")
    thin = trend_rows & (mass < params.min_family_mass)
    family[thin] = "flat"
    fallback[thin] = True
    trend_rows = trend_rows & ~thin
    agrees = _direction_agrees(regime, trend)
    disagree = trend_rows & ~agrees
    family[disagree] = "flat"
    fallback[disagree] = True
    take_trend = trend_rows & agrees
    family[take_trend] = "trend"
    side[take_trend] = np.array([DIRECTION[str(name)] for name in regime[take_trend]], dtype=object)

    revert_rows = open_rows & (primary == "reversion")
    thin_revert = revert_rows & (mass < params.min_family_mass)
    family[thin_revert] = "flat"
    fallback[thin_revert] = True
    revert_rows = revert_rows & ~thin_revert
    stretched = np.isfinite(trend) & (np.abs(trend) >= params.min_stretch)
    weak = revert_rows & ~stretched
    family[weak] = "flat"
    fallback[weak] = True
    fade = revert_rows & stretched
    family[fade] = "reversion"
    side[fade] = np.where(trend[fade] > 0.0, "short", "long").astype(object)
    return family, side, fallback, confidence, uncertainty


def route_learned(
    regime: np.ndarray,
    probabilities: np.ndarray,
    family_probabilities: np.ndarray,
    trend_strength: np.ndarray,
    params: SelectorParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gated learned family, its raw argmax, side, fallback, and class confidence.

    The raw argmax is the booster's call. The gated family still stands aside
    when the regime posterior itself is uncertain.
    """

    params.validate()
    regime = np.asarray(regime, dtype=object)
    probs = np.asarray(probabilities, dtype=np.float64)
    family_probs = np.asarray(family_probabilities, dtype=np.float64)
    trend = np.asarray(trend_strength, dtype=np.float64)
    rows = len(regime)
    if family_probs.shape != (rows, len(FAMILIES)):
        raise SelectorError("learned probabilities must have one column per family")
    ready = np.isfinite(probs).all(axis=1) & np.isfinite(family_probs).all(axis=1)
    raw = np.array([""] * rows, dtype=object)
    family = np.array([""] * rows, dtype=object)
    side = np.array([""] * rows, dtype=object)
    fallback = np.zeros(rows, dtype=bool)
    class_confidence = np.full(rows, np.nan)
    if ready.any():
        chosen = np.argmax(family_probs[ready], axis=1)
        raw[ready] = np.asarray(FAMILIES, dtype=object)[chosen]
        class_confidence[ready] = family_probs[ready].max(axis=1)
    if not ready.any():
        return family, raw, side, fallback, class_confidence

    regime_confidence = np.full(rows, np.nan)
    regime_uncertainty = np.full(rows, np.nan)
    regime_confidence[ready] = probs[ready].max(axis=1)
    regime_uncertainty[ready] = normalized_entropy(probs[ready])
    known = np.fromiter((str(name) in ELIGIBLE for name in regime), dtype=bool, count=rows)
    regime_ok = (
        (regime_confidence >= params.min_confidence)
        & (regime_uncertainty <= params.max_uncertainty)
        & known
    )
    forced = ready & ~regime_ok
    family[forced] = "flat"
    fallback[forced] = True

    class_uncertainty = np.full(rows, np.nan)
    class_uncertainty[ready] = normalized_entropy(family_probs[ready])
    class_ok = (class_confidence >= params.min_confidence) & (class_uncertainty <= params.max_uncertainty)
    unsure = ready & regime_ok & ~class_ok
    family[unsure] = "flat"
    fallback[unsure] = True

    called = ready & regime_ok & class_ok
    stand = called & (raw == "flat")
    family[stand] = "flat"
    trade = called & (raw != "flat")
    proxy = _proxy_side(raw, trend)
    tradable = trade & (proxy != "")
    family[tradable] = raw[tradable]
    side[tradable] = proxy[tradable]
    missing_side = trade & (proxy == "")
    family[missing_side] = "flat"
    fallback[missing_side] = True
    return family, raw, side, fallback, class_confidence


def proxy_position(family: np.ndarray, trend_strength: np.ndarray) -> np.ndarray:
    """Position known at the close: trend follows the trailing strength, reversion fades it."""

    trend = np.asarray(trend_strength, dtype=np.float64)
    sign = np.sign(trend)
    sign[~np.isfinite(trend)] = 0.0
    family = np.asarray(family, dtype=object)
    position = np.zeros(len(family), dtype=np.float64)
    position[family == "trend"] = sign[family == "trend"]
    position[family == "reversion"] = -sign[family == "reversion"]
    return position


def score_policies(
    close: np.ndarray,
    trend_strength: np.ndarray,
    families: dict[str, np.ndarray],
    *,
    horizon: int,
    mask: np.ndarray | None = None,
) -> dict:
    """Mean proxy utility of each route on ``mask``.

    The forward log return is applied after the family arrays are already
    chosen. This function does not choose a route.
    """

    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise SelectorError("horizon must be a positive integer number of bars")
    prices = np.asarray(close, dtype=np.float64)
    trend = np.asarray(trend_strength, dtype=np.float64)
    if len(prices) != len(trend):
        raise SelectorError("close and trend strength must share a length")
    for name, family in families.items():
        if len(family) != len(prices):
            raise SelectorError(f"{name} must have one family per row")
    forward = _forward_log_return(prices, horizon)
    if mask is None:
        mask = np.ones(len(prices), dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(prices),):
            raise SelectorError("mask must have one flag per row")
    scored = mask & np.isfinite(forward) & np.isfinite(trend)
    utilities = {
        name: _bar_utility(np.asarray(family, dtype=object), trend, forward, scored) for name, family in families.items()
    }
    stats = {
        name: _policy_stats(np.asarray(family, dtype=object), trend, forward, scored) for name, family in families.items()
    }
    constant_names = [name for name in ("always_trend", "always_reversion", "always_flat") if name in utilities]
    best_constant_name = None
    best_constant = None
    if constant_names:
        best_constant_name = max(constant_names, key=lambda name: float(utilities[name].mean()) if utilities[name].size else -np.inf)
        best_constant = float(utilities[best_constant_name].mean()) if utilities[best_constant_name].size else None
    incremental = {}
    paired = {}
    for name, values in utilities.items():
        if name in constant_names or best_constant is None or values.size == 0:
            continue
        diff = values - utilities[best_constant_name]
        se = float(diff.std(ddof=1) / np.sqrt(diff.size)) if diff.size > 1 else None
        mean = float(diff.mean())
        incremental[name] = mean
        paired[name] = {
            "mean": mean,
            "se": se,
            "clears_two_se": bool(se is not None and mean > 2.0 * se),
        }
    return {
        "horizon_bars": int(horizon),
        "scored_bars": int(scored.sum()),
        "policies": stats,
        "best_constant_policy": best_constant_name,
        "best_constant_mean_utility": best_constant,
        "incremental_vs_best_constant": incremental,
        "paired_vs_best_constant": paired,
        "utility_improves_on_constant_policies": any(item["clears_two_se"] for item in paired.values()),
    }


class StrategySelector:
    """Fitted learned router and the fixed eligibility map."""

    name = INTELLIGENCE_NAME
    version = SELECTOR_VERSION

    def __init__(
        self,
        params: SelectorParams,
        classifier: lgb.Booster,
        *,
        state_names: tuple[str, ...],
        trend_low: float,
        trend_high: float,
        vol_cut: float,
        classifier_iteration: int,
    ) -> None:
        self.params = params
        self.classifier = classifier
        self.state_names = tuple(state_names)
        self.trend_low = float(trend_low)
        self.trend_high = float(trend_high)
        self.vol_cut = float(vol_cut)
        self.classifier_iteration = int(classifier_iteration)
        self.report: dict | None = None

    def route(self, regime_frame: pd.DataFrame, trend_frame: pd.DataFrame | None = None) -> pd.DataFrame:
        """One row per regime row. Decisions use only that row's probabilities and trend strength."""

        frame = _require_regime_frame(regime_frame, len(self.state_names))
        probs = _state_matrix(frame, len(self.state_names))
        trend_probs, trend_model_strength, trend_present = _align_trend(frame, trend_frame)
        matrix = build_learned_matrix(probs, trend_probs, trend_model_strength, trend_present)
        ready = np.isfinite(probs).all(axis=1)
        family_probs = np.full((len(frame), len(FAMILIES)), np.nan)
        if ready.any():
            predicted = np.asarray(
                self.classifier.predict(matrix[ready], num_iteration=self.classifier_iteration),
                dtype=np.float64,
            )
            family_probs[ready] = predicted
        regime = frame["regime"].to_numpy(dtype=object)
        strength = frame["trend_strength"].to_numpy(dtype=np.float64)
        fixed_family, fixed_side, fixed_fallback, confidence, uncertainty = route_fixed(
            regime, probs, self.state_names, strength, self.params
        )
        learned_family, learned_raw, learned_side, learned_fallback, learned_confidence = route_learned(
            regime, probs, family_probs, strength, self.params
        )
        agreed_family, agreed_side, agreed_fallback = _agree(
            fixed_family,
            fixed_side,
            fixed_fallback,
            learned_family,
            learned_side,
            learned_fallback,
        )
        policy = self.params.policy
        if policy == "learned":
            family, side, fallback = learned_family, learned_side, learned_fallback
        elif policy == "agree":
            family, side, fallback = agreed_family, agreed_side, agreed_fallback
        else:
            family, side, fallback = fixed_family, fixed_side, fixed_fallback
        rule = rule_family_labels(
            strength,
            frame["realized_vol"].to_numpy(dtype=np.float64),
            trend_low=self.trend_low,
            trend_high=self.trend_high,
            vol_cut=self.vol_cut,
        )
        eligible = np.array([_eligible_label(name) for name in regime], dtype=object)
        data = {
            "open_time_ms": frame["open_time_ms"].to_numpy(dtype=np.int64),
            "regime": regime,
            "confidence": confidence,
            "uncertainty": uncertainty,
            "rule_family": rule,
            "eligible": eligible,
            "fixed_family": fixed_family,
            "fixed_side": fixed_side,
            "fixed_fallback": fixed_fallback,
            "learned_raw": learned_raw,
            "learned_family": learned_family,
            "learned_side": learned_side,
            "learned_fallback": learned_fallback,
            "learned_confidence": learned_confidence,
            "p_trend": family_probs[:, FAMILY_INDEX["trend"]],
            "p_reversion": family_probs[:, FAMILY_INDEX["reversion"]],
            "p_flat": family_probs[:, FAMILY_INDEX["flat"]],
            "agreed_family": agreed_family,
            "agreed_side": agreed_side,
            "agreed_fallback": agreed_fallback,
            "family": family,
            "side": side,
            "fallback": fallback,
        }
        if "split" in frame.columns:
            data["split"] = frame["split"].to_numpy(dtype=object)
        return pd.DataFrame(data)

    def save(self, directory: str | Path) -> Path:
        """Write the learned router, the eligibility contract, and the report when one is attached."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.classifier.save_model(str(path / "classifier.txt"), num_iteration=self.classifier_iteration)
        payload = {
            "intelligence": INTELLIGENCE_NAME,
            "selector_version": SELECTOR_VERSION,
            "selector_params": self.params.to_dict(),
            "state_names": list(self.state_names),
            "trend_low": self.trend_low,
            "trend_high": self.trend_high,
            "vol_cut": self.vol_cut,
            "classifier_best_iteration": self.classifier_iteration,
            "families": list(FAMILIES),
            "learned_features": list(LEARNED_FEATURES),
            "excluded_features": list(EXCLUDED_FEATURES),
            "eligibility": {name: sorted(families) for name, families in ELIGIBLE.items()},
            "direction": dict(DIRECTION),
            "rule_family": dict(RULE_FAMILY),
            "routing_uses_future_trade_outcomes": False,
        }
        (path / "selector.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if self.report is not None:
            (path / "intelligence_report.json").write_text(
                json.dumps(self.report, indent=2) + "\n",
                encoding="utf-8",
            )
            (path / "intelligence_report.md").write_text(render_report(self.report), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> StrategySelector:
        path = Path(directory)
        payload = json.loads((path / "selector.json").read_text(encoding="utf-8"))
        if payload.get("selector_version") != SELECTOR_VERSION:
            raise SelectorError(f"selector version {payload.get('selector_version')} is not {SELECTOR_VERSION}")
        if list(payload.get("learned_features", [])) != list(LEARNED_FEATURES):
            raise SelectorError("saved learned features do not match this router")
        if list(payload.get("families", [])) != list(FAMILIES):
            raise SelectorError("saved family order does not match this router")
        selector = cls(
            SelectorParams.from_dict(payload["selector_params"]),
            lgb.Booster(model_file=str(path / "classifier.txt")),
            state_names=tuple(payload["state_names"]),
            trend_low=float(payload["trend_low"]),
            trend_high=float(payload["trend_high"]),
            vol_cut=float(payload["vol_cut"]),
            classifier_iteration=int(payload["classifier_best_iteration"]),
        )
        report_path = path / "intelligence_report.json"
        if report_path.is_file():
            selector.report = json.loads(report_path.read_text(encoding="utf-8"))
        return selector


def fit_strategy_selector(
    regime_frame: pd.DataFrame,
    *,
    state_names: tuple[str, ...],
    trend_low: float,
    trend_high: float,
    vol_cut: float,
    trend_frame: pd.DataFrame | None = None,
    close: np.ndarray | None = None,
    params: SelectorParams | None = None,
    symbol: str | None = None,
    timeframe: str | None = None,
    trend_report: dict | None = None,
    regime_report: dict | None = None,
) -> StrategySelector:
    """Fit the learned router on the training prefix and score the test block once.

    ``close`` is used only for the utility table. Omitting it leaves that table empty.
    """

    params = params or SelectorParams()
    params.validate()
    names = tuple(str(name) for name in state_names)
    if not 2 <= len(names) <= MAX_STATES:
        raise SelectorError(f"the router expects 2 to {MAX_STATES} regime states")
    if any(name == "" for name in names):
        raise SelectorError("each regime state needs a name")
    frame = _require_regime_frame(regime_frame, len(names))
    _require_time_order(frame)
    labeled = frame.copy()
    if "split" not in labeled.columns:
        labeled["split"] = _chronological_split(labeled, params.train_fraction, len(names))
    strength = labeled["trend_strength"].to_numpy(dtype=np.float64)
    realized = labeled["realized_vol"].to_numpy(dtype=np.float64)
    labels = rule_family_labels(strength, realized, trend_low=trend_low, trend_high=trend_high, vol_cut=vol_cut)
    probs = _state_matrix(labeled, len(names))
    ready = np.isfinite(probs).all(axis=1) & np.array([label in FAMILIES for label in labels], dtype=bool)
    train_rows = np.flatnonzero((labeled["split"].to_numpy(dtype=object) == "train") & ready)
    test_rows = np.flatnonzero((labeled["split"].to_numpy(dtype=object) == "test") & ready)
    if train_rows.size < params.min_child_samples * 3 or test_rows.size == 0:
        raise SelectorError("the training prefix does not leave a test block of labeled rows")
    cut = int(train_rows.size * (1.0 - params.validation_fraction))
    if cut < params.min_child_samples or cut >= train_rows.size:
        raise SelectorError("the learned router has no validation tail")
    fit_rows = train_rows[:cut]
    valid_rows = train_rows[cut:]
    _require_families(labels[fit_rows], "fit")
    if valid_rows.size == 0:
        raise SelectorError("the learned router has no validation tail")
    trend_probs, trend_model_strength, trend_present = _align_trend(labeled, trend_frame)
    matrix = build_learned_matrix(probs, trend_probs, trend_model_strength, trend_present)
    if matrix.shape[1] != len(LEARNED_FEATURES):
        raise SelectorError("the learned feature matrix does not match LEARNED_FEATURES")
    y_fit = np.array([FAMILY_INDEX[label] for label in labels[fit_rows]], dtype=np.int64)
    y_valid = np.array([FAMILY_INDEX[label] for label in labels[valid_rows]], dtype=np.int64)
    classifier = _fit_booster(matrix[fit_rows], y_fit, matrix[valid_rows], y_valid, params)
    iteration = _best_iteration(classifier, params.n_estimators)
    selector = StrategySelector(
        params,
        classifier,
        state_names=names,
        trend_low=float(trend_low),
        trend_high=float(trend_high),
        vol_cut=float(vol_cut),
        classifier_iteration=iteration,
    )
    routed = selector.route(labeled, trend_frame)
    selector.report = _build_report(
        selector,
        labeled,
        routed,
        labels,
        ready,
        symbol=symbol,
        timeframe=timeframe,
        close=None if close is None else np.asarray(close, dtype=np.float64),
        trend_report=trend_report,
        regime_report=regime_report,
    )
    return selector


def render_report(report: dict) -> str:
    """Markdown market-intelligence report."""

    series = report["series"]
    lines = [
        f"# {report['intelligence']}",
        "",
        f"Selector {report['selector_version']}.",
        "",
        "## Eligible families",
        "",
        "Flat is no-trade. It is eligible in every regime, and it is the conservative fallback when the filtered posterior is uncertain or the trailing evidence disagrees with the family.",
        "",
        "| regime | primary family | eligible |",
        "| --- | --- | --- |",
    ]
    for regime, payload in report["eligibility"].items():
        lines.append(f"| {regime} | {payload['primary']} | {', '.join(payload['eligible'])} |")
    lines.extend(
        [
            "",
            "## Gates",
            "",
            (
                f"A ready bar stands aside when confidence is below {report['gates']['min_confidence']:g}, "
                f"when normalized entropy is above {report['gates']['max_uncertainty']:g}, "
                f"or when the summed probability of the chosen family is below {report['gates']['min_family_mass']:g}. "
                f"Reversion also requires a trailing trend strength of at least {report['gates']['min_stretch']:g} in absolute value. "
                "Trend requires the regime's direction to agree with the sign of that trailing strength."
            ),
            "",
            "## Sample",
            "",
            (
                f"{series['ready_rows']} labeled bars"
                + (f" of {series['symbol']} {series['timeframe']}" if series.get("symbol") else "")
                + f", from {series['first_open_time_utc']} to {series['last_open_time_utc']}."
            ),
            (
                f"The learned router fits on {series['fit_rows']} bars, early-stops on {series['validation_rows']} bars, "
                f"and the test block is {series['test_rows']} bars from {series['test_first_open_time_utc']}."
            ),
            "",
            "The learned label is the family of the training-quantile rule on trailing trend strength and realized volatility. The booster does not see that trend strength, that volatility, or any later trade return.",
            "",
            "## Fixed and learned routes",
            "",
            "Agreement is the share of test bars whose emitted family matches the rule family. The majority baseline predicts the most common training family on every test bar. `fixed_primary` is the eligibility map with the confidence gates off. Raw learned calls are the booster's argmax before those gates.",
            "",
            "| route | agreement vs rule family | fallback share | trend share | reversion share | flat share |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in ("fixed", "fixed_primary", "learned", "learned_raw", "agree", "majority_family"):
        payload = report["routes"][name]
        agreement = _blank(payload.get("agreement_vs_rule_family"))
        fallback_share = _blank(payload.get("fallback_share"))
        shares = payload.get("share") or {}
        lines.append(
            f"| {name} | {agreement} | {fallback_share} | {_blank(shares.get('trend'))} | "
            f"{_blank(shares.get('reversion'))} | {_blank(shares.get('flat'))} |"
        )
    lines.extend(
        [
            "",
            (
            f"Learned booster iteration {report['learned']['best_iteration']}. "
            f"Test log loss {report['learned']['test_log_loss']:.4f}."
        ),
        "",
        _agreement_sentence(report["routes"]),
        "",
            "Mean run length of the fixed family, in bars:",
            "",
            "| family | train | test |",
            "| --- | ---: | ---: |",
        ]
    )
    runs = report["fixed_run_bars"]
    for family in FAMILIES:
        lines.append(f"| {family} | {_blank(runs['train'].get(family))} | {_blank(runs['test'].get(family))} |")
    lines.extend(
        [
            "",
            f"Fixed-family persistence is {report['fixed_persistence']['train']:.3f} on the training prefix and {report['fixed_persistence']['test']:.3f} on the test block.",
            "",
        ]
    )
    utility = report.get("utility")
    if utility:
        lines.extend(
            [
                "## Proxy utility",
                "",
                (
                    f"Horizon {utility['horizon_bars']} bars. The position is the sign of trailing trend strength for a trend route "
                    "and the opposite sign for a reversion route. Flat scores zero. "
                    "These means were computed after the routes were fixed."
                ),
                "",
                "| policy | bars | active fraction | mean utility | active mean utility | selection skill |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, payload in utility["policies"].items():
            lines.append(
                f"| {name} | {payload['bars']} | {_blank(payload['active_fraction'])} | "
                f"{_small(payload['mean_utility'])} | {_small(payload['active_mean_utility'])} | "
                f"{_blank(payload['selection_skill'])} |"
            )
        best_name = utility.get("best_constant_policy") or "the best constant"
        lines.extend(
            [
                "",
                (
                    f"Best constant policy is {best_name} at {_small(utility['best_constant_mean_utility'])}. "
                    "The paired edge is the route's bar utility minus that constant. "
                    "It clears the constant when the mean edge exceeds two standard errors."
                ),
                "",
            ]
        )
        for name, payload in utility.get("paired_vs_best_constant", {}).items():
            verdict = "clears two standard errors" if payload["clears_two_se"] else "within two standard errors"
            lines.append(f"- {name}: {_small(payload['mean'])} (se {_small(payload['se'])}, {verdict})")
        lines.append("")
    lines.extend(_gate_lines(report["gate_m2"]))
    lines.extend(
        [
            "## Holdout",
            "",
            (
                "State probabilities and trend-model probabilities on a bar use only information through that close. "
                "The learned router is fit on the training prefix. Its validation tail is the last part of that prefix. "
                "The test agreement and the proxy utility are computed once, after that fit. "
                "Routing does not use future trade outcomes."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def assess_trend_baselines(report: dict) -> dict:
    """Held-out accuracy of the trend model against the EMA and ribbon rules."""

    model_accuracy = float(report["test"]["model"]["accuracy"])
    baselines = {
        name: float(report["test"]["baselines"][name]["accuracy"])
        for name in ("ema", "ribbon_depth", "ribbon_full")
    }
    return {
        "model_accuracy": model_accuracy,
        "baselines": baselines,
        "beats_baselines": all(model_accuracy > accuracy for accuracy in baselines.values()),
    }


def assess_regime_mappings(report: dict) -> dict:
    """Whether the selected HMM's names are interpretable and its states persist."""

    selected = int(report["selected_states"])
    model = next(item for item in report["models"] if int(item["states"]) == selected)
    names = [str(name) for name in model["names"]]
    persistence = [float(value) for value in model["train_path"]["persistence"]]
    duration = [float(value) for value in model["train_path"]["expected_duration_bars"]]
    majority = max(float(value) for value in report["rule"]["train_share"].values())
    accuracy = float(report["classifier"]["test_accuracy"])
    interpretable = all(name in ELIGIBLE for name in names)
    return {
        "states": selected,
        "names": names,
        "names_interpretable": interpretable,
        "min_persistence": min(persistence),
        "min_expected_bars": min(duration),
        "classifier_test_accuracy": accuracy,
        "majority_baseline": majority,
        "beats_majority_baseline": accuracy > majority,
        "stable": interpretable and min(persistence) >= 0.90 and min(duration) >= 10.0,
    }


def attach_model_gate(report: dict, trend_report: dict | None, regime_report: dict | None) -> dict:
    """Fill the M2 checks from the saved trend and regime reports."""

    trend = None if trend_report is None else assess_trend_baselines(trend_report)
    regime = None if regime_report is None else assess_regime_mappings(regime_report)
    report["trend_baseline"] = trend
    report["regime_baseline"] = regime
    report["gate_m2"] = _gate_payload(report, trend, regime)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fit the strategy router on stored candles.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--regime", default="models/regime_detector")
    parser.add_argument("--scanner", default="models/trend_scanner")
    parser.add_argument("--output", default="models/market_intelligence")
    args = parser.parse_args(argv)
    from feature_store import FeatureStore
    from ml.regime_detector import RegimeDetector
    from ml.trend_scanner import TrendScanner

    candles = FeatureStore(args.root).read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise SelectorError(f"no candles stored for {args.symbol} {args.timeframe}")
    detector = RegimeDetector.load(args.regime)
    scanner = TrendScanner.load(args.scanner)
    regime = detector.predict(candles)
    trend = scanner.predict(candles)
    prices = candles.loc[:, ["open_time_ms", "close"]].drop_duplicates("open_time_ms", keep="last")
    aligned = regime.loc[:, ["open_time_ms"]].merge(prices, on="open_time_ms", how="left")
    if aligned["close"].isna().any():
        raise SelectorError("every regime row needs a close")
    trend_report = _read_json(Path(args.regime).parent / "trend_scanner" / "calibration_report.json")
    if trend_report is None:
        trend_report = _read_json(Path(args.scanner) / "calibration_report.json")
    regime_report = _read_json(Path(args.regime) / "regime_report.json")
    selector = fit_strategy_selector(
        regime,
        state_names=detector.selected_model().names,
        trend_low=detector.trend_low,
        trend_high=detector.trend_high,
        vol_cut=detector.vol_cut,
        trend_frame=trend,
        close=aligned["close"].to_numpy(dtype=np.float64),
        symbol=args.symbol,
        timeframe=args.timeframe,
        trend_report=trend_report,
        regime_report=regime_report,
    )
    path = selector.save(args.output)
    gate = selector.report["gate_m2"]
    routes = selector.report["routes"]
    passed = gate["passed"]
    if passed is None:
        status = "not scored"
    elif passed:
        status = "pass"
    else:
        status = "fail"
    print(
        f"saved {path} | fixed agreement {routes['fixed']['agreement_vs_rule_family']:.3f} | "
        f"learned agreement {routes['learned']['agreement_vs_rule_family']:.3f} | "
        f"gate {status}"
    )


def _family_mass(probabilities: np.ndarray, state_names: tuple[str, ...], primary: np.ndarray) -> np.ndarray:
    mass = np.zeros(len(primary), dtype=np.float64)
    for family in FAMILIES:
        columns = [index for index, name in enumerate(state_names) if primary_family(name) == family]
        rows = primary == family
        if columns and rows.any():
            mass[rows] = probabilities[rows][:, columns].sum(axis=1)
    return mass


def _direction_agrees(regime: np.ndarray, trend: np.ndarray) -> np.ndarray:
    agrees = np.zeros(len(regime), dtype=bool)
    for name, side in DIRECTION.items():
        rows = regime == name
        if not rows.any():
            continue
        if side == "long":
            agrees[rows] = np.isfinite(trend[rows]) & (trend[rows] > 0.0)
        else:
            agrees[rows] = np.isfinite(trend[rows]) & (trend[rows] < 0.0)
    return agrees


def _proxy_side(family: np.ndarray, trend: np.ndarray) -> np.ndarray:
    side = np.array([""] * len(family), dtype=object)
    known = np.isfinite(trend) & (trend != 0.0)
    trend_rows = (family == "trend") & known
    revert_rows = (family == "reversion") & known
    side[trend_rows] = np.where(trend[trend_rows] > 0.0, "long", "short").astype(object)
    side[revert_rows] = np.where(trend[revert_rows] > 0.0, "short", "long").astype(object)
    return side


def _agree(
    fixed_family: np.ndarray,
    fixed_side: np.ndarray,
    fixed_fallback: np.ndarray,
    learned_family: np.ndarray,
    learned_side: np.ndarray,
    learned_fallback: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = len(fixed_family)
    family = np.array([""] * rows, dtype=object)
    side = np.array([""] * rows, dtype=object)
    fallback = np.zeros(rows, dtype=bool)
    both = (fixed_family != "") & (learned_family != "")
    same = both & (fixed_family == learned_family)
    family[both & ~same] = "flat"
    fallback[both & ~same] = True
    family[same] = fixed_family[same]
    same_side = same & (fixed_side == learned_side)
    side[same_side] = fixed_side[same_side]
    side_conflict = same & (fixed_family != "flat") & (fixed_side != learned_side)
    family[side_conflict] = "flat"
    side[side_conflict] = ""
    fallback[side_conflict] = True
    fallback[same] = fallback[same] | fixed_fallback[same] | learned_fallback[same]
    return family, side, fallback


def _forward_log_return(close: np.ndarray, horizon: int) -> np.ndarray:
    out = np.full(close.shape, np.nan)
    if close.size <= horizon:
        return out
    current = close[:-horizon]
    future = close[horizon:]
    known = np.isfinite(current) & np.isfinite(future) & (current > 0.0) & (future > 0.0)
    out[:-horizon][known] = np.log(future[known] / current[known])
    return out


def _bar_utility(
    family: np.ndarray,
    trend_strength: np.ndarray,
    forward: np.ndarray,
    scored: np.ndarray,
) -> np.ndarray:
    position = proxy_position(family, trend_strength)
    return position[scored] * forward[scored]


def _policy_stats(
    family: np.ndarray,
    trend_strength: np.ndarray,
    forward: np.ndarray,
    scored: np.ndarray,
) -> dict:
    position = proxy_position(family, trend_strength)
    values = position[scored] * forward[scored]
    active = scored & ((family == "trend") | (family == "reversion")) & (position != 0.0)
    active_values = position[active] * forward[active]
    return {
        "bars": int(scored.sum()),
        "active_bars": int(active.sum()),
        "active_fraction": float(active.sum() / scored.sum()) if scored.any() else None,
        "mean_utility": float(values.mean()) if values.size else None,
        "active_mean_utility": float(active_values.mean()) if active_values.size else None,
        "hit_rate": float(np.mean(values > 0.0)) if values.size else None,
        "selection_skill": _selection_skill(family, trend_strength, forward, scored),
    }


def _selection_skill(
    family: np.ndarray,
    trend_strength: np.ndarray,
    forward: np.ndarray,
    scored: np.ndarray,
) -> float | None:
    active = scored & ((family == "trend") | (family == "reversion"))
    usable = active & np.isfinite(forward) & (forward != 0.0) & np.isfinite(trend_strength) & (trend_strength != 0.0)
    if not usable.any():
        return None
    momentum = np.sign(trend_strength[usable]) == np.sign(forward[usable])
    chose_trend = family[usable] == "trend"
    return float(np.mean(chose_trend == momentum))


def _build_report(
    selector: StrategySelector,
    frame: pd.DataFrame,
    routed: pd.DataFrame,
    labels: np.ndarray,
    ready: np.ndarray,
    *,
    symbol: str | None,
    timeframe: str | None,
    close: np.ndarray | None,
    trend_report: dict | None,
    regime_report: dict | None,
) -> dict:
    split = frame["split"].to_numpy(dtype=object)
    test = (split == "test") & ready
    train = (split == "train") & ready
    train_index = np.flatnonzero(train)
    cut = int(train_index.size * (1.0 - selector.params.validation_fraction))
    majority = _majority_family(labels[train_index[:cut]])
    majority_family = np.array([majority] * len(labels), dtype=object)
    majority_family[~ready] = ""
    routes = {
        "fixed": _route_score(routed["fixed_family"].to_numpy(dtype=object), routed["fixed_fallback"].to_numpy(dtype=bool), labels, test),
        "learned": _route_score(routed["learned_family"].to_numpy(dtype=object), routed["learned_fallback"].to_numpy(dtype=bool), labels, test),
        "fixed_primary": _route_score(_primary_family_route(routed), np.zeros(len(routed), dtype=bool), labels, test),
        "learned_raw": _route_score(routed["learned_raw"].to_numpy(dtype=object), np.zeros(len(routed), dtype=bool), labels, test),
        "agree": _route_score(
            routed["agreed_family"].to_numpy(dtype=object),
            routed["agreed_fallback"].to_numpy(dtype=bool),
            labels,
            test,
        ),
        "majority_family": _route_score(majority_family, np.zeros(len(routed), dtype=bool), labels, test),
    }
    fixed = routed["fixed_family"].to_numpy(dtype=object)
    utility = None
    if close is not None:
        if len(close) != len(frame):
            raise SelectorError("close must have one price per regime row")
        families = {
            "fixed": fixed,
            "learned": routed["learned_family"].to_numpy(dtype=object),
            "agree": routed["agreed_family"].to_numpy(dtype=object),
            "always_trend": np.array(["trend"] * len(frame), dtype=object),
            "always_reversion": np.array(["reversion"] * len(frame), dtype=object),
            "always_flat": np.array(["flat"] * len(frame), dtype=object),
        }
        utility = score_policies(
            close,
            frame["trend_strength"].to_numpy(dtype=np.float64),
            families,
            horizon=selector.params.utility_horizon,
            mask=test,
        )
    report = {
        "intelligence": INTELLIGENCE_NAME,
        "selector_version": SELECTOR_VERSION,
        "routing_uses_future_trade_outcomes": False,
        "eligibility": {
            name: {"primary": primary_family(name), "eligible": sorted(families)}
            for name, families in ELIGIBLE.items()
        },
        "gates": {
            "min_confidence": selector.params.min_confidence,
            "max_uncertainty": selector.params.max_uncertainty,
            "min_family_mass": selector.params.min_family_mass,
            "min_stretch": selector.params.min_stretch,
            "policy": selector.params.policy,
        },
        "learned_features": list(LEARNED_FEATURES),
        "excluded_features": list(EXCLUDED_FEATURES),
        "series": _series_payload(frame, labels, ready, selector.params, symbol, timeframe),
        "learned": {
            "best_iteration": selector.classifier_iteration,
            "train_majority_family": majority,
            "test_log_loss": _log_loss(routed, labels, test),
        },
        "routes": routes,
        "fixed_run_bars": {
            "train": _mean_run_bars(fixed[train]),
            "test": _mean_run_bars(fixed[test]),
        },
        "fixed_persistence": {
            "train": _persistence(fixed[train]),
            "test": _persistence(fixed[test]),
        },
        "utility": utility,
    }
    return attach_model_gate(report, trend_report, regime_report)


def _gate_payload(report: dict, trend: dict | None, regime: dict | None) -> dict:
    utility = report.get("utility") or {}
    incremental = utility.get("utility_improves_on_constant_policies")
    trend_pass = None if trend is None else bool(trend["beats_baselines"])
    regime_pass = None if regime is None else bool(regime["beats_majority_baseline"] and regime["stable"])
    models_pass = None
    if trend_pass is not None and regime_pass is not None:
        models_pass = trend_pass and regime_pass
    performance_pass = models_pass
    if models_pass is False and incremental:
        performance_pass = True
    passed = None
    if performance_pass is not None and regime is not None:
        passed = bool(performance_pass and regime["stable"] and report["routing_uses_future_trade_outcomes"] is False)
    return {
        "routing_uses_future_trade_outcomes": False,
        "trend_beats_baselines": trend_pass,
        "regime_beats_majority_baseline": None if regime is None else regime["beats_majority_baseline"],
        "regime_mappings_stable": None if regime is None else regime["stable"],
        "utility_improves_on_constant_policies": incremental,
        "passed": passed,
    }


def _gate_lines(gate: dict) -> list[str]:
    lines = [
        "## Validation gate M2",
        "",
        "Trend and regime models need to beat their simple held-out baselines, or a routed proxy needs to clear every constant family by two standard errors. Regime names need to stay interpretable and persistent. Routing uses no future trade outcome.",
        "",
    ]
    rows = (
        ("routing uses future trade outcomes", "no" if gate["routing_uses_future_trade_outcomes"] is False else "yes"),
        ("trend model beats EMA and ribbon rules", _yes_no(gate["trend_beats_baselines"])),
        ("regime classifier beats the training-majority rule", _yes_no(gate["regime_beats_majority_baseline"])),
        ("regime state mappings are stable", _yes_no(gate["regime_mappings_stable"])),
        ("routing utility clears constant policies by two standard errors", _yes_no(gate["utility_improves_on_constant_policies"])),
        ("gate", "pass" if gate["passed"] else ("not scored" if gate["passed"] is None else "fail")),
    )
    lines.extend(["| check | result |", "| --- | --- |"])
    for name, result in rows:
        lines.append(f"| {name} | {result} |")
    lines.append("")
    return lines


def _yes_no(value: bool | None) -> str:
    if value is None:
        return "not scored"
    return "yes" if value else "no"


def _route_score(family: np.ndarray, fallback: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> dict:
    chosen = family[mask]
    actual = labels[mask]
    comparable = np.array([label in FAMILIES for label in actual], dtype=bool) & (chosen != "")
    agreement = float(np.mean(chosen[comparable] == actual[comparable])) if comparable.any() else None
    return {
        "rows": int(mask.sum()),
        "agreement_vs_rule_family": agreement,
        "fallback_share": float(np.mean(fallback[mask])) if mask.any() else None,
        "share": _share(chosen),
    }


def _share(labels: np.ndarray) -> dict:
    if len(labels) == 0:
        return {family: None for family in FAMILIES}
    return {family: float(np.mean(labels == family)) for family in FAMILIES}


def _mean_run_bars(labels: np.ndarray) -> dict:
    runs: dict[str, list[int]] = {family: [] for family in FAMILIES}
    previous = None
    length = 0
    for label in labels:
        if label == previous:
            length += 1
            continue
        if previous in runs and length:
            runs[previous].append(length)
        previous = label
        length = 1
    if previous in runs and length:
        runs[previous].append(length)
    return {family: (float(np.mean(values)) if values else None) for family, values in runs.items()}


def _persistence(labels: np.ndarray) -> float:
    if len(labels) < 2:
        return float("nan")
    return float(np.mean(labels[1:] == labels[:-1]))


def _majority_family(labels: np.ndarray) -> str:
    counts = {family: int(np.sum(labels == family)) for family in FAMILIES}
    return max(counts, key=lambda family: (counts[family], -FAMILY_INDEX[family]))


def _series_payload(
    frame: pd.DataFrame,
    labels: np.ndarray,
    ready: np.ndarray,
    params: SelectorParams,
    symbol: str | None,
    timeframe: str | None,
) -> dict:
    split = frame["split"].to_numpy(dtype=object)
    train = np.flatnonzero((split == "train") & ready)
    test = np.flatnonzero((split == "test") & ready)
    cut = int(train.size * (1.0 - params.validation_fraction))
    ready_frame = frame.iloc[np.flatnonzero(ready)]
    test_frame = frame.iloc[test]
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "ready_rows": int(ready.sum()),
        "fit_rows": int(cut),
        "validation_rows": int(train.size - cut),
        "test_rows": int(test.size),
        "train_family_share": _share(labels[train[:cut]]),
        "test_family_share": _share(labels[test]),
        "first_open_time_utc": format_utc(int(ready_frame["open_time_ms"].iloc[0])),
        "last_open_time_utc": format_utc(int(ready_frame["open_time_ms"].iloc[-1])),
        "test_first_open_time_utc": format_utc(int(test_frame["open_time_ms"].iloc[0])),
    }


def _log_loss(routed: pd.DataFrame, labels: np.ndarray, mask: np.ndarray) -> float:
    index = np.flatnonzero(mask)
    if index.size == 0:
        return float("nan")
    predicted = routed.iloc[index].loc[:, [f"p_{name}" for name in FAMILIES]].to_numpy(dtype=np.float64)
    actual = np.array([FAMILY_INDEX[label] for label in labels[index]], dtype=np.int64)
    picked = np.clip(predicted[np.arange(actual.size), actual], 1e-15, 1.0)
    return float(-np.mean(np.log(picked)))


def _chronological_split(frame: pd.DataFrame, train_fraction: float, states: int) -> np.ndarray:
    probs = _state_matrix(frame, states)
    ready = np.flatnonzero(np.isfinite(probs).all(axis=1))
    labels = np.array(["unready"] * len(frame), dtype=object)
    if ready.size == 0:
        return labels
    split_at = int(ready.size * train_fraction)
    labels[ready[:split_at]] = "train"
    labels[ready[split_at:]] = "test"
    return labels


def _require_families(labels: np.ndarray, name: str) -> None:
    present = set(labels.tolist())
    missing = [family for family in FAMILIES if family not in present]
    if missing:
        raise SelectorError(f"the {name} block is missing {', '.join(missing)}")


def _fit_booster(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    params: SelectorParams,
) -> lgb.Booster:
    counts = np.bincount(y_fit, minlength=len(FAMILIES)).astype(np.float64)
    present = counts > 0
    per_class = np.zeros(len(FAMILIES), dtype=np.float64)
    per_class[present] = counts[present].sum() / (float(present.sum()) * counts[present])
    weights = per_class[y_fit]
    train = lgb.Dataset(
        x_fit,
        label=y_fit,
        weight=weights,
        feature_name=list(LEARNED_FEATURES),
        free_raw_data=False,
    )
    valid = lgb.Dataset(
        x_valid,
        label=y_valid,
        reference=train,
        feature_name=list(LEARNED_FEATURES),
        free_raw_data=False,
    )
    return lgb.train(
        {
            "objective": "multiclass",
            "num_class": len(FAMILIES),
            "metric": "multi_logloss",
            "learning_rate": params.learning_rate,
            "num_leaves": params.num_leaves,
            "min_child_samples": params.min_child_samples,
            "feature_fraction": 1.0,
            "bagging_fraction": 1.0,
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


def _best_iteration(booster: lgb.Booster, fallback: int) -> int:
    iteration = int(booster.best_iteration or 0)
    if iteration < 1:
        return int(fallback)
    return iteration


def _eligible_label(regime: object) -> str:
    return ",".join(sorted(eligible_families(str(regime))))


def _require_regime_frame(frame: pd.DataFrame, states: int) -> pd.DataFrame:
    required = ["open_time_ms", "regime", "trend_strength", "realized_vol", *[f"p_state_{index}" for index in range(states)]]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise SelectorError(f"regime frame is missing {', '.join(missing)}")
    return frame


def _state_matrix(frame: pd.DataFrame, states: int) -> np.ndarray:
    columns = [f"p_state_{index}" for index in range(states)]
    return frame.loc[:, columns].to_numpy(dtype=np.float64)


def _require_time_order(frame: pd.DataFrame) -> None:
    times = frame["open_time_ms"].to_numpy(dtype=np.int64)
    if times.size == 0:
        raise SelectorError("the regime frame is empty")
    if np.any(times[1:] <= times[:-1]):
        raise SelectorError("open_time_ms must be unique and in time order")


def _align_trend(
    regime_frame: pd.DataFrame,
    trend_frame: pd.DataFrame | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = len(regime_frame)
    if trend_frame is None:
        return np.zeros((rows, 3), dtype=np.float64), np.zeros(rows, dtype=np.float64), np.zeros(rows, dtype=np.float64)
    required = ["open_time_ms", "p_bearish", "p_neutral", "p_bullish", "strength"]
    missing = [name for name in required if name not in trend_frame.columns]
    if missing:
        raise SelectorError(f"trend frame is missing {', '.join(missing)}")
    merged = regime_frame.loc[:, ["open_time_ms"]].merge(
        trend_frame.loc[:, required],
        on="open_time_ms",
        how="left",
        sort=False,
    )
    if len(merged) != rows:
        raise SelectorError("trend open times must be unique to align with the regime frame")
    probs = merged.loc[:, ["p_bearish", "p_neutral", "p_bullish"]].to_numpy(dtype=np.float64)
    strength = merged["strength"].to_numpy(dtype=np.float64)
    present = np.isfinite(probs).all(axis=1) & np.isfinite(strength)
    probs = np.where(present[:, None], probs, 0.0)
    strength = np.where(present, strength, 0.0)
    return probs, strength, present.astype(np.float64)


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _agreement_sentence(routes: dict) -> str:
    learned = routes["learned"]["agreement_vs_rule_family"]
    fixed = routes["fixed"]["agreement_vs_rule_family"]
    majority = routes["majority_family"]["agreement_vs_rule_family"]
    return (
        f"The learned route agrees with the rule family on {learned:.1%} of test bars and the fixed route on {fixed:.1%}. "
        f"The training-majority family agrees on {majority:.1%}."
    )


def _primary_family_route(routed: pd.DataFrame) -> np.ndarray:
    regime = routed["regime"].to_numpy(dtype=object)
    family = np.array(
        [primary_family(str(name)) if str(name) in ELIGIBLE else "flat" for name in regime],
        dtype=object,
    )
    family[regime == ""] = ""
    return family


def _small(value: float | None) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    return f"{value:.3e}"


def _blank(value: float | None) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    return f"{value:.4f}"


if __name__ == "__main__":
    main()
