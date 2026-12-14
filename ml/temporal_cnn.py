"""Causal temporal CNN for multi-horizon direction probabilities.

Each residual block is a pair of dilated convolutions. A convolution of
kernel size ``k`` and dilation ``d`` left-pads by ``(k - 1) * d`` and does
not pad on the right, so the output at time ``t`` reads inputs at ``t`` and
earlier. The network uses no normalization across time: a batch norm over
the time axis would mix later bars into the scale of earlier ones.

The decision step is the last time index of the window from
``tcn_dataset``. That window ends on the current bar. Horizons share the
trunk and keep separate class logits. Training is chronological, with the
forward-label overlap purged. The checkpoint keeps the weights with the
lowest validation loss. Early stopping ends the run after ``patience``
epochs without an improvement of at least ``min_delta``. ``set_seed`` fixes
Python, NumPy, and PyTorch before the network is built.

The default hyperparameters live in ``configs/temporal_cnn.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from data.availability import format_utc
from features.spec import FeatureParams, spec_version
from ml.gaussian_direction import CLASS_LABELS, CLASS_NAMES, FEATURE_COLUMNS, LABEL_FORMULA, direction_metrics
from ml.tcn_dataset import (
    TCN_VERSION,
    DirectionSeries,
    FeatureScale,
    ReturnDataset,
    TCNDataset,
    TCNError,
    class_weights,
    encode_labels,
    finite_windows,
    fit_scale,
    gather_windows,
    point_in_time_matrix,
    prepare_direction_series,
    sequence_ends,
    split_ends,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "temporal_cnn.json"


def receptive_field_width(kernel_size: int, dilations: tuple[int, ...]) -> int:
    """Bars that reach the last output of one dilation stack with two convolutions each."""

    return 1 + 2 * (kernel_size - 1) * int(sum(dilations))


def set_seed(seed: int) -> None:
    """Reset the RNGs used to initialize and shuffle a training run."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class TCNConfig:
    """Architecture, split, optimization, and the seed for one training run."""

    sequence_length: int = 64
    channels: int = 32
    kernel_size: int = 3
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    dropout: float = 0.1
    horizons: tuple[int, ...] = (1, 4, 8)
    band: float = 0.5
    train_fraction: float = 0.7
    validation_fraction: float = 0.15
    batch_size: int = 256
    max_epochs: int = 30
    patience: int = 5
    min_delta: float = 0.0
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    grad_clip: float = 1.0
    seed: int = 7
    device: str = "cpu"

    def validate(self) -> None:
        _require_positive("sequence_length", self.sequence_length)
        _require_positive("channels", self.channels)
        _require_positive("kernel_size", self.kernel_size)
        if self.kernel_size < 2:
            raise TCNError("kernel_size must be at least 2 so the convolution reads a past bar")
        if not self.dilations:
            raise TCNError("dilations must include at least one width")
        parsed = []
        for dilation in self.dilations:
            if isinstance(dilation, bool) or not isinstance(dilation, int) or dilation < 1:
                raise TCNError("each dilation must be a positive integer")
            parsed.append(dilation)
        if len(set(parsed)) != len(parsed) or tuple(sorted(parsed)) != tuple(self.dilations):
            raise TCNError("dilations must be unique and listed smallest first")
        if not np.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise TCNError("dropout must be from 0 up to but not including 1")
        _require_horizons(self.horizons)
        if not np.isfinite(self.band) or self.band <= 0:
            raise TCNError("band must be a positive finite ATR multiple")
        fractions = (self.train_fraction, self.validation_fraction)
        if any(not np.isfinite(value) or value <= 0 for value in fractions):
            raise TCNError("train and validation fractions must be positive")
        if self.train_fraction + self.validation_fraction >= 1:
            raise TCNError("train and validation fractions must leave a test block")
        _require_positive("batch_size", self.batch_size)
        _require_positive("max_epochs", self.max_epochs)
        _require_positive("patience", self.patience)
        if not np.isfinite(self.min_delta) or self.min_delta < 0:
            raise TCNError("min_delta must be zero or a positive finite loss")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise TCNError("learning_rate must be positive")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise TCNError("weight_decay must be zero or positive")
        if not np.isfinite(self.grad_clip) or self.grad_clip <= 0:
            raise TCNError("grad_clip must be a positive finite norm")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise TCNError("seed must be a non-negative integer")
        if self.device not in ("cpu", "cuda", "auto"):
            raise TCNError("device must be cpu, cuda, or auto")
        width = receptive_field_width(self.kernel_size, self.dilations)
        if self.sequence_length < width:
            raise TCNError(
                f"sequence_length must cover the receptive field of {width} bars "
                "so the decision step is not filled with zero padding"
            )

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["classes"] = list(CLASS_NAMES)
        payload["tcn_version"] = TCN_VERSION
        return payload

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict) -> TCNConfig:
        data = dict(payload)
        version = data.pop("tcn_version", TCN_VERSION)
        if version != TCN_VERSION:
            raise TCNError(f"training config version {version} is not {TCN_VERSION}")
        classes = data.pop("classes", list(CLASS_NAMES))
        if [str(item) for item in classes] != list(CLASS_NAMES):
            raise TCNError("classes must be down, sideways, and up")
        known = {item.name for item in fields(cls)}
        extra = sorted(set(data) - known)
        if extra:
            raise TCNError("unknown training config fields: " + ", ".join(extra))
        if "horizons" in data:
            data["horizons"] = _int_tuple(data["horizons"], "horizon")
        if "dilations" in data:
            data["dilations"] = _int_tuple(data["dilations"], "dilation")
        for name in (
            "dropout",
            "band",
            "train_fraction",
            "validation_fraction",
            "min_delta",
            "learning_rate",
            "weight_decay",
            "grad_clip",
        ):
            if name in data:
                data[name] = float(data[name])
        if "device" in data:
            data["device"] = str(data["device"])
        config = cls(**data)
        config.validate()
        return config

    @classmethod
    def from_json(cls, path: str | Path | None = None) -> TCNConfig:
        file = Path(path) if path is not None else DEFAULT_CONFIG
        if not file.is_file():
            raise TCNError(f"training config does not exist: {file}")
        return cls.from_dict(json.loads(file.read_text(encoding="utf-8")))


class EarlyStop:
    """Stop after ``patience`` epochs that miss ``best - min_delta``."""

    def __init__(self, patience: int, min_delta: float) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = float("inf")
        self.wait = 0
        self.best_epoch = 0

    def update(self, epoch: int, loss: float) -> tuple[bool, bool]:
        """Return ``(improved, stop)`` for this epoch's validation loss."""

        if not np.isfinite(loss):
            raise TCNError("validation loss must be finite")
        if loss < self.best - self.min_delta:
            self.best = float(loss)
            self.best_epoch = int(epoch)
            self.wait = 0
            return True, False
        self.wait += 1
        return False, self.wait >= self.patience


class CausalConv1d(nn.Module):
    """Dilated convolution whose output time ``t`` depends on inputs through ``t``."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation, padding=0)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(sequences, (self.pad, 0)))


class TemporalBlock(nn.Module):
    """Two causal convolutions and a pointwise residual, then a ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(F.relu(self.conv1(sequences)))
        hidden = self.dropout(F.relu(self.conv2(hidden)))
        residual = sequences if self.downsample is None else self.downsample(sequences)
        return F.relu(hidden + residual)


class TemporalCNN(nn.Module):
    """Shared causal trunk and one logit vector per horizon at each time step."""

    def __init__(
        self,
        n_features: int,
        n_horizons: int,
        n_classes: int,
        channels: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        dropout: float,
    ) -> None:
        super().__init__()
        blocks = []
        in_channels = n_features
        for dilation in dilations:
            blocks.append(TemporalBlock(in_channels, channels, kernel_size, dilation, dropout))
            in_channels = channels
        self.trunk = nn.Sequential(*blocks)
        self.head = nn.Linear(channels, n_horizons * n_classes)
        self.n_features = int(n_features)
        self.n_horizons = int(n_horizons)
        self.n_classes = int(n_classes)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(dilations)

    def receptive_field(self) -> int:
        return receptive_field_width(self.kernel_size, self.dilations)

    def forward_sequence(self, sequences: torch.Tensor) -> torch.Tensor:
        """Logits shaped ``(batch, time, horizons, classes)``."""

        if sequences.ndim != 3 or sequences.shape[1] != self.n_features:
            raise TCNError("sequences must have shape (batch, channels, time)")
        hidden = self.trunk(sequences)
        batch, channels, length = hidden.shape
        flat = hidden.transpose(1, 2).reshape(batch * length, channels)
        logits = self.head(flat).reshape(batch, length, self.n_horizons, self.n_classes)
        return logits

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """Logits at the last time step, shaped ``(batch, horizons, classes)``."""

        return self.forward_sequence(sequences)[:, -1]


class ReturnCNN(nn.Module):
    """Shared causal trunk and a Gaussian return head at each time step.

    The head predicts the mean and the log variance of the ATR-scaled
    forward return. One pair is produced per horizon. The variance is the
    predictive uncertainty. Dropout is off when the module is evaluated, so
    an interval comes from this head and not from a random pass.
    """

    def __init__(
        self,
        n_features: int,
        n_horizons: int,
        channels: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        dropout: float,
    ) -> None:
        super().__init__()
        blocks = []
        in_channels = n_features
        for dilation in dilations:
            blocks.append(TemporalBlock(in_channels, channels, kernel_size, dilation, dropout))
            in_channels = channels
        self.trunk = nn.Sequential(*blocks)
        self.head = nn.Linear(channels, n_horizons * 2)
        self.n_features = int(n_features)
        self.n_horizons = int(n_horizons)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(dilations)

    def receptive_field(self) -> int:
        return receptive_field_width(self.kernel_size, self.dilations)

    def forward_sequence(self, sequences: torch.Tensor) -> torch.Tensor:
        """Mean and log variance at every step, shaped ``(batch, time, horizons, 2)``."""

        if sequences.ndim != 3 or sequences.shape[1] != self.n_features:
            raise TCNError("sequences must have shape (batch, channels, time)")
        hidden = self.trunk(sequences)
        batch, channels, length = hidden.shape
        flat = hidden.transpose(1, 2).reshape(batch * length, channels)
        return self.head(flat).reshape(batch, length, self.n_horizons, 2)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """Mean and log variance at the last step, shaped ``(batch, horizons, 2)``."""

        return self.forward_sequence(sequences)[:, -1]


class TCNModel:
    """Trained network, the feature scale, and the probability API."""

    version = TCN_VERSION

    def __init__(
        self,
        network: TemporalCNN,
        config: TCNConfig,
        feature_params: FeatureParams,
        scale: FeatureScale,
        device: torch.device,
    ) -> None:
        self.network = network
        self.config = config
        self.feature_params = feature_params
        self.scale = scale
        self.device = device
        self.report: dict | None = None
        self.best_epoch = 0
        self.best_validation_loss: float | None = None
        self.temperature = {int(horizon): 1.0 for horizon in config.horizons}

    def logits(self, windows: np.ndarray) -> np.ndarray:
        """Class logits for windows shaped ``(batch, channels, length)``."""

        return _forward_tensor(self.network, windows, self.config.batch_size, self.device)

    def predict_proba(self, candles: pd.DataFrame) -> dict[int, np.ndarray]:
        """Class probabilities for each horizon.

        The result maps a horizon to an array of shape ``(n_bars, 3)``.
        Columns are ``P(down)``, ``P(sideways)``, and ``P(up)``. A bar whose
        window is incomplete stays NaN. The window ends on that bar.
        """

        _ordered, _frame, matrix = point_in_time_matrix(candles, self.feature_params)
        return self._probabilities(matrix)

    def predict(self, candles: pd.DataFrame) -> pd.DataFrame:
        """One row per candle. Direction is the class with the highest probability."""

        _ordered, frame, matrix = point_in_time_matrix(candles, self.feature_params)
        probabilities = self._probabilities(matrix)
        data: dict[str, np.ndarray] = {
            "open_time_ms": frame["open_time_ms"].to_numpy(dtype=np.int64),
            "available_at_ms": frame["available_at_ms"].to_numpy(dtype=np.int64),
        }
        label_values = np.asarray(CLASS_LABELS, dtype=np.float64)
        label_names = np.asarray(CLASS_NAMES, dtype=object)
        for horizon in self.config.horizons:
            rows = probabilities[horizon]
            ready = np.isfinite(rows).all(axis=1)
            direction = np.full(len(frame), np.nan)
            names = np.array([""] * len(frame), dtype=object)
            if ready.any():
                chosen = np.argmax(rows[ready], axis=1)
                direction[ready] = label_values[chosen]
                names[ready] = label_names[chosen]
            data[f"p_down_{horizon}"] = rows[:, 0]
            data[f"p_sideways_{horizon}"] = rows[:, 1]
            data[f"p_up_{horizon}"] = rows[:, 2]
            data[f"direction_{horizon}"] = direction
            data[f"direction_name_{horizon}"] = names
        return pd.DataFrame(data)

    def _probabilities(self, matrix: np.ndarray) -> dict[int, np.ndarray]:
        scaled = self.scale.apply(matrix)
        ends = finite_windows(scaled, self.config.sequence_length)
        probabilities = {
            horizon: np.full((len(matrix), len(CLASS_NAMES)), np.nan) for horizon in self.config.horizons
        }
        if ends.size == 0:
            return probabilities
        windows = gather_windows(scaled, ends, self.config.sequence_length)
        logits = _forward_tensor(self.network, windows, self.config.batch_size, self.device)
        for index, horizon in enumerate(self.config.horizons):
            temperature = float(self.temperature.get(int(horizon), 1.0))
            probabilities[horizon][ends] = _softmax(logits[:, index] / temperature)
        return probabilities

    def save(self, directory: str | Path) -> Path:
        """Write the best weights, the training configuration, and the run report."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.network.state_dict(), path / "checkpoint.pt")
        self.config.to_json(path / "tcn_config.json")
        payload = {
            "tcn_version": TCN_VERSION,
            "feature_spec_version": spec_version(self.feature_params),
            "feature_params": asdict(self.feature_params),
            "feature_columns": list(FEATURE_COLUMNS),
            "label_formula": LABEL_FORMULA,
            "class_order": list(CLASS_NAMES),
            "scale": self.scale.to_dict(),
            "best_epoch": self.best_epoch,
            "best_validation_loss": self.best_validation_loss,
            "receptive_field": self.network.receptive_field(),
            "temperature": {str(horizon): float(value) for horizon, value in self.temperature.items()},
        }
        (path / "tcn_model.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if self.report is not None:
            (path / "tcn_report.json").write_text(
                json.dumps(self.report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            (path / "tcn_report.md").write_text(render_report(self.report), encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path, *, device: str | None = None) -> TCNModel:
        path = Path(directory)
        payload = json.loads((path / "tcn_model.json").read_text(encoding="utf-8"))
        if payload.get("tcn_version") != TCN_VERSION:
            raise TCNError(f"tcn version {payload.get('tcn_version')} is not {TCN_VERSION}")
        if list(payload.get("feature_columns", [])) != list(FEATURE_COLUMNS):
            raise TCNError("saved feature columns do not match this network")
        if list(payload.get("class_order", [])) != list(CLASS_NAMES):
            raise TCNError("saved class order does not match this network")
        feature_params = FeatureParams(**payload["feature_params"])
        feature_params.validate()
        if spec_version(feature_params) != payload["feature_spec_version"]:
            raise TCNError("saved feature spec does not match these parameters")
        config = TCNConfig.from_json(path / "tcn_config.json")
        if device is not None:
            config = TCNConfig.from_dict({**config.to_dict(), "device": device})
        resolved = _resolve_device(config.device)
        network = _build_network(config).to(resolved)
        state = _load_state(path / "checkpoint.pt")
        network.load_state_dict(state)
        network.eval()
        model = cls(network, config, feature_params, FeatureScale.from_dict(payload["scale"]), resolved)
        model.best_epoch = int(payload["best_epoch"])
        model.best_validation_loss = float(payload["best_validation_loss"])
        model.temperature = _temperature_map(payload.get("temperature"), config.horizons)
        report_path = path / "tcn_report.json"
        if report_path.is_file():
            model.report = json.loads(report_path.read_text(encoding="utf-8"))
        return model


class ReturnModel:
    """Trained return network, the feature scale, and a variance multiplier per horizon.

    ``std_scale`` is fit on the validation block. A value above 1 widens the
    predictive intervals. Class probabilities treat the calibrated Gaussian
    as the distribution of the ATR-scaled return and integrate the sideways
    band.
    """

    version = TCN_VERSION

    def __init__(
        self,
        network: ReturnCNN,
        config: TCNConfig,
        feature_params: FeatureParams,
        scale: FeatureScale,
        device: torch.device,
    ) -> None:
        self.network = network
        self.config = config
        self.feature_params = feature_params
        self.scale = scale
        self.device = device
        self.report: dict | None = None
        self.best_epoch = 0
        self.best_validation_loss: float | None = None
        self.std_scale = {int(horizon): 1.0 for horizon in config.horizons}

    def moments(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Uncalibrated mean and standard deviation, shaped ``(batch, horizons)``."""

        return _gaussian_head(self.network, windows, self.config.batch_size, self.device)

    def predict_distribution(self, candles: pd.DataFrame, *, calibrated: bool = True) -> dict[int, np.ndarray]:
        """Mean and standard deviation of each horizon's ATR-scaled return.

        The array is ``(n_bars, 2)`` with columns ``mean`` and ``std``.
        Incomplete windows stay NaN. ``calibrated`` multiplies the network
        standard deviation by the validation scale.
        """

        _ordered, _frame, matrix = point_in_time_matrix(candles, self.feature_params)
        return self._distribution(matrix, calibrated=calibrated)

    def predict_proba(self, candles: pd.DataFrame) -> dict[int, np.ndarray]:
        """Class probabilities implied by the calibrated predictive Gaussian."""

        distribution = self.predict_distribution(candles, calibrated=True)
        return {
            horizon: _probabilities_from_gaussian(rows[:, 0], rows[:, 1], self.config.band)
            for horizon, rows in distribution.items()
        }

    def _distribution(self, matrix: np.ndarray, *, calibrated: bool) -> dict[int, np.ndarray]:
        scaled = self.scale.apply(matrix)
        ends = finite_windows(scaled, self.config.sequence_length)
        distribution = {horizon: np.full((len(matrix), 2), np.nan) for horizon in self.config.horizons}
        if ends.size == 0:
            return distribution
        windows = gather_windows(scaled, ends, self.config.sequence_length)
        mean, std = _gaussian_head(self.network, windows, self.config.batch_size, self.device)
        for index, horizon in enumerate(self.config.horizons):
            width = std[:, index]
            if calibrated:
                width = width * float(self.std_scale.get(int(horizon), 1.0))
            distribution[horizon][ends, 0] = mean[:, index]
            distribution[horizon][ends, 1] = width
        return distribution

    def save(self, directory: str | Path) -> Path:
        """Write the return head beside the classification checkpoint."""

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.config.to_json(path / "tcn_config.json")
        torch.save(self.network.state_dict(), path / "return_checkpoint.pt")
        payload = {
            "tcn_version": TCN_VERSION,
            "feature_spec_version": spec_version(self.feature_params),
            "feature_params": asdict(self.feature_params),
            "feature_columns": list(FEATURE_COLUMNS),
            "label_formula": LABEL_FORMULA,
            "scale": self.scale.to_dict(),
            "best_epoch": self.best_epoch,
            "best_validation_loss": self.best_validation_loss,
            "receptive_field": self.network.receptive_field(),
            "std_scale": {str(horizon): float(value) for horizon, value in self.std_scale.items()},
            "task": "return",
        }
        (path / "return_model.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path, *, device: str | None = None) -> ReturnModel:
        path = Path(directory)
        payload = json.loads((path / "return_model.json").read_text(encoding="utf-8"))
        if payload.get("tcn_version") != TCN_VERSION or payload.get("task") != "return":
            raise TCNError("return checkpoint does not match this network")
        if list(payload.get("feature_columns", [])) != list(FEATURE_COLUMNS):
            raise TCNError("saved feature columns do not match this network")
        feature_params = FeatureParams(**payload["feature_params"])
        feature_params.validate()
        if spec_version(feature_params) != payload["feature_spec_version"]:
            raise TCNError("saved feature spec does not match these parameters")
        config = TCNConfig.from_json(path / "tcn_config.json")
        if device is not None:
            config = TCNConfig.from_dict({**config.to_dict(), "device": device})
        resolved = _resolve_device(config.device)
        network = _build_return_network(config).to(resolved)
        network.load_state_dict(_load_state(path / "return_checkpoint.pt"))
        network.eval()
        model = cls(network, config, feature_params, FeatureScale.from_dict(payload["scale"]), resolved)
        model.best_epoch = int(payload["best_epoch"])
        model.best_validation_loss = float(payload["best_validation_loss"])
        model.std_scale = _temperature_map(payload.get("std_scale"), config.horizons)
        return model


def train_temporal_cnn(
    candles: pd.DataFrame | None = None,
    config: TCNConfig | None = None,
    feature_params: FeatureParams | None = None,
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    series: DirectionSeries | None = None,
    train_stride: int = 1,
    max_epochs: int | None = None,
    score_test: bool = True,
) -> TCNModel:
    """Fit on a purged prefix, stop on the validation loss, and score the test tail once.

    ``train_stride`` keeps every nth purged window. The hyperparameter search
    uses it so each candidate sees the same chronological subset. The deployed
    network is fit with stride 1. ``score_test`` is false during that search
    so the test tail is not read while a candidate is being ranked.
    """

    config = config or TCNConfig.from_json()
    feature_params = feature_params or FeatureParams()
    config.validate()
    feature_params.validate()
    _require_positive("train_stride", train_stride)
    if max_epochs is not None:
        _require_positive("max_epochs", max_epochs)
        config = TCNConfig.from_dict({**config.to_dict(), "max_epochs": max_epochs, "patience": max_epochs})
    set_seed(config.seed)
    if series is None:
        if candles is None:
            raise TCNError("training needs candles or a prepared direction series")
        series = prepare_direction_series(candles, feature_params, config.horizons, config.band)
    _check_series(series, config.horizons)
    ends = sequence_ends(series.features, series.labels, config.sequence_length)
    train_ends, validation_ends, test_ends, purged_train, purged_validation = split_ends(
        ends,
        max(config.horizons),
        config.train_fraction,
        config.validation_fraction,
    )
    train_ends = _stride_ends(train_ends, train_stride)
    validation_ends = _stride_ends(validation_ends, train_stride)
    scale = fit_scale(series.features, int(train_ends.max()))
    scaled = scale.apply(series.features)
    encoded = encode_labels(series.labels[train_ends])
    weights = class_weights(encoded, config.horizons)
    train_set = TCNDataset(
        gather_windows(scaled, train_ends, config.sequence_length),
        encoded,
    )
    validation_set = TCNDataset(
        gather_windows(scaled, validation_ends, config.sequence_length),
        encode_labels(series.labels[validation_ends]),
    )
    device = _resolve_device(config.device)
    network = _build_network(config).to(device)
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True, generator=generator)
    validation_loader = DataLoader(validation_set, batch_size=config.batch_size, shuffle=False)
    stopper = EarlyStop(config.patience, config.min_delta)
    history = []
    best_state: dict[str, torch.Tensor] | None = None
    stopped_early = False
    for epoch in range(1, config.max_epochs + 1):
        train_loss = _train_epoch(network, train_loader, weight_tensor, optimizer, config.grad_clip, device)
        validation_loss = _evaluate(network, validation_loader, weight_tensor, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss})
        improved, stop = stopper.update(epoch, validation_loss)
        if improved:
            best_state = _cpu_state(network)
        if stop:
            stopped_early = True
            break
    if best_state is None:
        raise TCNError("training produced no checkpoint")
    network.load_state_dict(best_state)
    network.eval()
    model = TCNModel(network, config, feature_params, scale, device)
    model.best_epoch = stopper.best_epoch
    model.best_validation_loss = stopper.best
    if score_test:
        test_windows = gather_windows(scaled, test_ends, config.sequence_length)
        test_proba = _forward_probabilities(network, test_windows, config.batch_size, device)
        test_labels = series.labels[test_ends]
    else:
        test_proba = None
        test_labels = None
    model.report = _build_report(
        model,
        series,
        train_ends,
        validation_ends,
        test_ends,
        purged_train,
        purged_validation,
        history,
        stopped_early,
        test_labels,
        test_proba,
        symbol=symbol,
        timeframe=timeframe,
    )
    return model


def train_return_cnn(
    candles: pd.DataFrame | None = None,
    config: TCNConfig | None = None,
    feature_params: FeatureParams | None = None,
    *,
    series: DirectionSeries | None = None,
    train_stride: int = 1,
    max_epochs: int | None = None,
) -> ReturnModel:
    """Fit a Gaussian return head on the same purged chronological windows.

    The loss is the average negative log likelihood of the ATR-scaled
    forward return. Early stopping watches that validation likelihood.
    """

    config = config or TCNConfig.from_json()
    feature_params = feature_params or FeatureParams()
    config.validate()
    feature_params.validate()
    _require_positive("train_stride", train_stride)
    if max_epochs is not None:
        _require_positive("max_epochs", max_epochs)
        config = TCNConfig.from_dict({**config.to_dict(), "max_epochs": max_epochs, "patience": max_epochs})
    set_seed(config.seed)
    if series is None:
        if candles is None:
            raise TCNError("training needs candles or a prepared direction series")
        series = prepare_direction_series(candles, feature_params, config.horizons, config.band)
    _check_series(series, config.horizons)
    ends = sequence_ends(series.features, series.labels, config.sequence_length)
    train_ends, validation_ends, _test_ends, _purged_train, _purged_validation = split_ends(
        ends,
        max(config.horizons),
        config.train_fraction,
        config.validation_fraction,
    )
    train_ends = _stride_ends(train_ends, train_stride)
    validation_ends = _stride_ends(validation_ends, train_stride)
    scale = fit_scale(series.features, int(train_ends.max()))
    scaled = scale.apply(series.features)
    device = _resolve_device(config.device)
    network = _build_return_network(config).to(device)
    train_set = ReturnDataset(
        gather_windows(scaled, train_ends, config.sequence_length),
        series.returns[train_ends].astype(np.float32),
    )
    validation_set = ReturnDataset(
        gather_windows(scaled, validation_ends, config.sequence_length),
        series.returns[validation_ends].astype(np.float32),
    )
    optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True, generator=generator)
    validation_loader = DataLoader(validation_set, batch_size=config.batch_size, shuffle=False)
    stopper = EarlyStop(config.patience, config.min_delta)
    history = []
    best_state: dict[str, torch.Tensor] | None = None
    stopped_early = False
    for epoch in range(1, config.max_epochs + 1):
        train_loss = _train_return_epoch(network, train_loader, optimizer, config.grad_clip, device)
        validation_loss = _evaluate_return(network, validation_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss})
        improved, stop = stopper.update(epoch, validation_loss)
        if improved:
            best_state = _cpu_state(network)
        if stop:
            stopped_early = True
            break
    if best_state is None:
        raise TCNError("training produced no checkpoint")
    network.load_state_dict(best_state)
    network.eval()
    model = ReturnModel(network, config, feature_params, scale, device)
    model.best_epoch = stopper.best_epoch
    model.best_validation_loss = stopper.best
    model.report = {
        "task": "return",
        "best_epoch": model.best_epoch,
        "best_validation_loss": model.best_validation_loss,
        "stopped_early": stopped_early,
        "history": history,
        "train_rows": int(train_ends.size),
        "validation_rows": int(validation_ends.size),
    }
    return model


def render_report(report: dict) -> str:
    """Markdown training summary."""

    series = report["series"]
    run = report["training"]
    lines = [
        "# Temporal CNN",
        "",
        f"Network {report['tcn_version']} on feature spec {report['feature_spec_version']}.",
        "",
        "## Label",
        "",
        f"`{report['label']['formula']}`",
        "",
        (
            "Horizons "
            + ", ".join(str(horizon) for horizon in report["label"]["horizons"])
            + f". The sideways band is ±{report['label']['band']:g} ATR. "
            f"The receptive field is {report['model']['receptive_field']} bars "
            f"and each window is {report['model']['sequence_length']} bars."
        ),
        "",
        "## Training",
        "",
        (
            f"Seed {run['seed']}. Best validation loss {run['best_validation_loss']:.4f} "
            f"at epoch {run['best_epoch']}."
        ),
        "Early stopping ended the run." if run["stopped_early"] else "The run used every scheduled epoch.",
        "",
        "| epoch | train loss | validation loss |",
        "| ---: | ---: | ---: |",
    ]
    for row in run["history"]:
        lines.append(f"| {row['epoch']} | {row['train_loss']:.4f} | {row['validation_loss']:.4f} |")
    lines.extend(
        [
            "",
            (
                f"{series['rows']} bars"
                + (f" of {series['symbol']} {series['timeframe']}" if series["symbol"] else "")
                + f", from {series['first_open_time_utc']} to {series['last_open_time_utc']}."
            ),
            "",
            "Test scores use the restored best checkpoint.",
            "",
            "| horizon | rows | log loss | brier | balanced accuracy |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for block in report["test"]:
        lines.append(
            f"| {block['horizon']} | {block['metrics']['rows']} | {block['metrics']['log_loss']:.4f} | "
            f"{block['metrics']['brier']:.4f} | {_fmt(block['metrics']['balanced_accuracy'])} |"
        )
    calibration = report.get("calibration")
    if calibration:
        lines.extend(
            [
                "",
                "## Calibration",
                "",
                "Temperature is fit on the validation block. Test scores in the table above use it.",
                "",
                "| horizon | temperature | log loss before | log loss | ECE before | ECE |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in calibration:
            lines.append(
                f"| {row['horizon']} | {row['temperature']:.4f} | {row['log_loss_before']:.4f} | "
                f"{row['log_loss']:.4f} | {row['ece_before']:.4f} | {row['ece']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the causal temporal CNN on stored candles.")
    parser.add_argument("--exchange", default="binance")
    parser.add_argument("--market", default="usdm")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--timeframe", default="15m")
    parser.add_argument("--root", default=None)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output", default="models/temporal_cnn")
    args = parser.parse_args(argv)
    from feature_store import FeatureStore

    candles = FeatureStore(args.root).read(args.exchange, args.market, args.symbol, args.timeframe)
    if candles.empty:
        raise TCNError(f"no candles stored for {args.symbol} {args.timeframe}")
    model = train_temporal_cnn(
        candles,
        TCNConfig.from_json(args.config),
        symbol=args.symbol,
        timeframe=args.timeframe,
    )
    path = model.save(args.output)
    scores = ", ".join(
        f"h{block['horizon']} logloss {block['metrics']['log_loss']:.3f}" for block in model.report["test"]
    )
    print(
        f"saved {path} | epoch {model.best_epoch} | "
        f"val {model.best_validation_loss:.4f} | {scores}"
    )


def _build_network(config: TCNConfig) -> TemporalCNN:
    return TemporalCNN(
        n_features=len(FEATURE_COLUMNS),
        n_horizons=len(config.horizons),
        n_classes=len(CLASS_NAMES),
        channels=config.channels,
        kernel_size=config.kernel_size,
        dilations=config.dilations,
        dropout=config.dropout,
    )


def _build_return_network(config: TCNConfig) -> ReturnCNN:
    return ReturnCNN(
        n_features=len(FEATURE_COLUMNS),
        n_horizons=len(config.horizons),
        channels=config.channels,
        kernel_size=config.kernel_size,
        dilations=config.dilations,
        dropout=config.dropout,
    )


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise TCNError("cuda was requested and no CUDA device is available")
    if name not in ("cpu", "cuda"):
        raise TCNError("device must be cpu, cuda, or auto")
    return torch.device(name)


def _train_epoch(
    network: TemporalCNN,
    loader: DataLoader,
    weights: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    grad_clip: float,
    device: torch.device,
) -> float:
    network.train()
    total = 0.0
    count = 0
    for sequences, targets in loader:
        sequences = sequences.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = _horizon_loss(network(sequences), targets, weights)
        if not torch.isfinite(loss):
            raise TCNError("training loss must be finite")
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), grad_clip)
        optimizer.step()
        batch = int(targets.shape[0])
        total += float(loss.detach()) * batch
        count += batch
    if count == 0:
        raise TCNError("the training loader produced no batches")
    return total / count


def _evaluate(
    network: TemporalCNN,
    loader: DataLoader,
    weights: torch.Tensor,
    device: torch.device,
) -> float:
    network.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for sequences, targets in loader:
            sequences = sequences.to(device)
            targets = targets.to(device)
            loss = _horizon_loss(network(sequences), targets, weights)
            batch = int(targets.shape[0])
            total += float(loss) * batch
            count += batch
    if count == 0:
        raise TCNError("the validation loader produced no batches")
    return total / count


def _train_return_epoch(
    network: ReturnCNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    grad_clip: float,
    device: torch.device,
) -> float:
    network.train()
    total = 0.0
    count = 0
    for sequences, targets in loader:
        sequences = sequences.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = _return_nll(network(sequences), targets)
        if not torch.isfinite(loss):
            raise TCNError("training loss must be finite")
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), grad_clip)
        optimizer.step()
        batch = int(targets.shape[0])
        total += float(loss.detach()) * batch
        count += batch
    if count == 0:
        raise TCNError("the training loader produced no batches")
    return total / count


def _evaluate_return(network: ReturnCNN, loader: DataLoader, device: torch.device) -> float:
    network.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for sequences, targets in loader:
            sequences = sequences.to(device)
            targets = targets.to(device)
            loss = _return_nll(network(sequences), targets)
            batch = int(targets.shape[0])
            total += float(loss) * batch
            count += batch
    if count == 0:
        raise TCNError("the validation loader produced no batches")
    return total / count


def _return_nll(prediction: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Average Gaussian negative log likelihood. ``prediction`` is mean and log variance."""

    mean = prediction[:, :, 0]
    log_var = prediction[:, :, 1].clamp(-6.0, 6.0)
    residual = targets - mean
    nll = 0.5 * (log_var + residual.square() * torch.exp(-log_var))
    return nll.mean()


def _horizon_loss(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    total = logits.new_zeros(())
    for horizon in range(logits.shape[1]):
        total = total + F.cross_entropy(logits[:, horizon], targets[:, horizon], weight=weights[horizon])
    return total / logits.shape[1]


def _forward_tensor(network: nn.Module, windows: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    network.eval()
    blocks = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(windows[start : start + batch_size])).to(device)
            blocks.append(network(batch).detach().cpu().numpy())
    if not blocks:
        horizons = int(getattr(network, "n_horizons"))
        outputs = int(getattr(network, "n_classes", 2))
        return np.empty((0, horizons, outputs), dtype=np.float64)
    return np.concatenate(blocks, axis=0).astype(np.float64, copy=False)


def _forward_probabilities(
    network: TemporalCNN,
    windows: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    logits = _forward_tensor(network, windows, batch_size, device)
    if logits.size == 0:
        return logits
    return _softmax(logits)


def _gaussian_head(
    network: ReturnCNN,
    windows: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    raw = _forward_tensor(network, windows, batch_size, device)
    if raw.size == 0:
        empty = np.empty((0, network.n_horizons), dtype=np.float64)
        return empty, empty
    mean = raw[:, :, 0]
    log_var = np.clip(raw[:, :, 1], -6.0, 6.0)
    return mean, np.exp(0.5 * log_var)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)


def _probabilities_from_gaussian(mean: np.ndarray, std: np.ndarray, band: float) -> np.ndarray:
    """Integrate a normal over down, sideways, and up.

    Missing rows stay NaN. A non-positive standard deviation is treated as
    a missing prediction.
    """

    center = np.asarray(mean, dtype=np.float64)
    width = np.asarray(std, dtype=np.float64)
    if center.shape != width.shape or center.ndim != 1:
        raise TCNError("the predictive Gaussian needs one mean and one std per bar")
    probabilities = np.full((center.shape[0], 3), np.nan)
    known = np.isfinite(center) & np.isfinite(width) & (width > 0)
    if not known.any():
        return probabilities
    z_down = (-band - center[known]) / width[known]
    z_up = (band - center[known]) / width[known]
    p_down = _normal_cdf(z_down)
    p_up = 1.0 - _normal_cdf(z_up)
    p_side = 1.0 - p_down - p_up
    stacked = np.column_stack((p_down, p_side, p_up))
    stacked = np.clip(stacked, 1e-6, None)
    stacked = stacked / stacked.sum(axis=1, keepdims=True)
    probabilities[known] = stacked
    return probabilities


def _normal_cdf(values: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(values, dtype=np.float64) / math.sqrt(2.0)))


def _cpu_state(network: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise TCNError("checkpoint does not contain a state dict")
    return state


def _build_report(
    model: TCNModel,
    build,
    train_ends: np.ndarray,
    validation_ends: np.ndarray,
    test_ends: np.ndarray,
    purged_train: int,
    purged_validation: int,
    history: list[dict],
    stopped_early: bool,
    test_labels: np.ndarray,
    test_proba: np.ndarray,
    *,
    symbol: str | None,
    timeframe: str | None,
) -> dict:
    test_blocks = []
    if test_labels is not None and test_proba is not None:
        for index, horizon in enumerate(model.config.horizons):
            labels = test_labels[:, index]
            probabilities = test_proba[:, index]
            predicted = np.asarray(CLASS_LABELS, dtype=np.int64)[np.argmax(probabilities, axis=1)]
            test_blocks.append(
                {
                    "horizon": horizon,
                    "metrics": direction_metrics(labels, predicted, probabilities),
                }
            )
    opens = build.open_time_ms
    return {
        "tcn_version": TCN_VERSION,
        "feature_spec_version": spec_version(model.feature_params),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "series": {
            "symbol": symbol,
            "timeframe": timeframe,
            "rows": int(build.features.shape[0]),
            "first_open_time_utc": format_utc(int(opens[0])),
            "last_open_time_utc": format_utc(int(opens[-1])),
        },
        "label": {
            "formula": LABEL_FORMULA,
            "band": model.config.band,
            "horizons": list(model.config.horizons),
            "classes": list(CLASS_NAMES),
        },
        "model": {
            "sequence_length": model.config.sequence_length,
            "channels": model.config.channels,
            "kernel_size": model.config.kernel_size,
            "dilations": list(model.config.dilations),
            "dropout": model.config.dropout,
            "receptive_field": model.network.receptive_field(),
        },
        "splits": {
            "purged_train": purged_train,
            "purged_validation": purged_validation,
            "train": _split_summary(build, train_ends, model.config.horizons),
            "validation": _split_summary(build, validation_ends, model.config.horizons),
            "test": _split_summary(build, test_ends, model.config.horizons),
        },
        "training": {
            "seed": model.config.seed,
            "max_epochs": model.config.max_epochs,
            "patience": model.config.patience,
            "min_delta": model.config.min_delta,
            "learning_rate": model.config.learning_rate,
            "best_epoch": model.best_epoch,
            "best_validation_loss": model.best_validation_loss,
            "stopped_early": stopped_early,
            "history": history,
        },
        "test": test_blocks,
    }


def _split_summary(build, ends: np.ndarray, horizons: tuple[int, ...]) -> dict:
    labels = build.labels[ends]
    share = {}
    for index, horizon in enumerate(horizons):
        column = labels[:, index]
        share[str(horizon)] = {
            name: float(np.mean(column == label)) for label, name in zip(CLASS_LABELS, CLASS_NAMES)
        }
    times = build.open_time_ms[ends]
    return {
        "rows": int(ends.size),
        "first_open_time_utc": format_utc(int(times[0])),
        "last_open_time_utc": format_utc(int(times[-1])),
        "class_share": share,
    }


def _check_series(series: DirectionSeries, horizons: tuple[int, ...]) -> None:
    if series.labels.ndim != 2 or series.labels.shape[1] != len(horizons):
        raise TCNError("prepared series does not match the horizons")
    if series.returns.shape != series.labels.shape or series.features.shape[0] != series.labels.shape[0]:
        raise TCNError("prepared series rows do not match")


def _stride_ends(ends: np.ndarray, stride: int) -> np.ndarray:
    kept = np.asarray(ends, dtype=np.int64)[::stride]
    if kept.size == 0:
        raise TCNError("the training stride removed every window")
    return kept


def _temperature_map(payload: dict | None, horizons: tuple[int, ...]) -> dict[int, float]:
    found = payload or {}
    mapped = {}
    for horizon in horizons:
        value = found.get(str(horizon), found.get(horizon, 1.0))
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise TCNError("temperature and variance scales must be positive")
        mapped[int(horizon)] = value
    return mapped


def _fmt(value: object) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


def _require_positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TCNError(f"{name} must be a positive integer")


def _require_horizons(horizons: tuple[int, ...]) -> None:
    if not horizons:
        raise TCNError("horizons must include at least one lookforward")
    parsed = _int_tuple(horizons, "horizon")
    if len(set(parsed)) != len(parsed) or tuple(sorted(parsed)) != parsed:
        raise TCNError("horizons must be unique and listed shortest first")
    if any(horizon < 1 for horizon in parsed):
        raise TCNError("each horizon must be a positive integer number of bars")


def _int_tuple(values, name: str) -> tuple[int, ...]:
    parsed = []
    for value in values:
        if isinstance(value, bool) or isinstance(value, float) or not isinstance(value, (int, np.integer)):
            raise TCNError(f"each {name} must be an integer")
        parsed.append(int(value))
    return tuple(parsed)


if __name__ == "__main__":
    main()
