"""Experiment log and versioned model artifacts.

An experiment is one append-only line in ``experiments.jsonl``: the model
name, the configuration, and the metrics recorded for that run. A model
version is a copy of a trained artifact under ``models/<name>/<version>/``
with a manifest. Versions of one model are consecutive integers starting
at 1. The copy is the version the registry will return later.
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from research.errors import FRAMEWORK_NAME, FRAMEWORK_VERSION, ResearchError, json_ready


@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    name: str
    model: str
    config: dict
    metrics: dict
    created_at: str
    notes: str
    model_version: str | None

    def to_dict(self) -> dict:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "model": self.model,
            "config": self.config,
            "metrics": self.metrics,
            "created_at": self.created_at,
            "notes": self.notes,
            "model_version": self.model_version,
            "framework": FRAMEWORK_NAME,
            "framework_version": FRAMEWORK_VERSION,
        }


@dataclass(frozen=True)
class ModelVersion:
    model: str
    version: str
    path: str
    experiment_id: str | None
    config: dict
    metrics: dict
    created_at: str

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "version": self.version,
            "artifact": Path(self.path).name,
            "experiment_id": self.experiment_id,
            "config": self.config,
            "metrics": self.metrics,
            "created_at": self.created_at,
            "framework": FRAMEWORK_NAME,
            "framework_version": FRAMEWORK_VERSION,
        }


class ExperimentRegistry:
    """Append-only log of model runs and their configurations."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.path = self.root / "experiments.jsonl"

    def record(
        self,
        *,
        name: str,
        model: str,
        config: dict,
        metrics: dict | None = None,
        notes: str = "",
        model_version: str | None = None,
        experiment_id: str | None = None,
    ) -> Experiment:
        experiment = Experiment(
            experiment_id=_identifier(experiment_id, "experiment_id"),
            name=_label(name, "name"),
            model=_label(model, "model"),
            config=_mapping(config, "config"),
            metrics=_mapping(metrics, "metrics"),
            created_at=_utc_now(),
            notes=_notes(notes),
            model_version=None if model_version is None else _label(model_version, "model_version"),
        )
        if any(item.experiment_id == experiment.experiment_id for item in self.list()):
            raise ResearchError(f"experiment {experiment.experiment_id} is already recorded")
        self.root.mkdir(parents=True, exist_ok=True)
        line = json.dumps(experiment.to_dict(), sort_keys=True, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return experiment

    def list(self) -> tuple[Experiment, ...]:
        if not self.path.is_file():
            return ()
        rows = []
        for line_number, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ResearchError(f"experiment log line {line_number} is not JSON") from exc
            rows.append(_experiment(payload, line_number))
        return tuple(rows)

    def get(self, experiment_id: str) -> Experiment:
        identity = _label(experiment_id, "experiment_id")
        for experiment in self.list():
            if experiment.experiment_id == identity:
                return experiment
        raise ResearchError(f"experiment {identity} is not in the registry")


class ModelRegistry:
    """Numbered copies of trained model artifacts."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def register(
        self,
        model: str,
        artifact: str | Path,
        *,
        config: dict | None = None,
        metrics: dict | None = None,
        experiment_id: str | None = None,
    ) -> ModelVersion:
        name = _model_dir(model)
        source = Path(artifact)
        if not source.exists():
            raise ResearchError(f"artifact {source} does not exist")
        if source.name == "manifest.json":
            raise ResearchError("the artifact file must not be named manifest.json")
        version = str(self._next_version(name))
        destination = self.root / "models" / name / version
        destination.mkdir(parents=True)
        if source.is_dir():
            shutil.copytree(source, destination / source.name)
        else:
            shutil.copy2(source, destination / source.name)
        recorded = ModelVersion(
            model=name,
            version=version,
            path=str(destination / source.name),
            experiment_id=None if experiment_id is None else _label(experiment_id, "experiment_id"),
            config=_mapping(config, "config"),
            metrics=_mapping(metrics, "metrics"),
            created_at=_utc_now(),
        )
        manifest = destination / "manifest.json"
        manifest.write_text(json.dumps(recorded.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return recorded

    def list(self, model: str | None = None) -> tuple[ModelVersion, ...]:
        base = self.root / "models"
        if not base.is_dir():
            return ()
        names = [_model_dir(model)] if model is not None else sorted(path.name for path in base.iterdir() if path.is_dir())
        versions: list[ModelVersion] = []
        for name in names:
            for number in self._version_numbers(name):
                versions.append(self._read(name, str(number)))
        return tuple(versions)

    def get(self, model: str, version: str) -> ModelVersion:
        name = _model_dir(model)
        number = _version_label(version)
        return self._read(name, number)

    def latest(self, model: str) -> ModelVersion:
        name = _model_dir(model)
        numbers = self._version_numbers(name)
        if not numbers:
            raise ResearchError(f"model {name} has no registered versions")
        return self._read(name, str(numbers[-1]))

    def _next_version(self, model: str) -> int:
        numbers = self._version_numbers(model)
        return 1 if not numbers else numbers[-1] + 1

    def _version_numbers(self, model: str) -> list[int]:
        base = self.root / "models" / model
        if not base.is_dir():
            return []
        numbers = []
        for child in base.iterdir():
            if child.is_dir() and child.name.isdigit() and str(int(child.name)) == child.name:
                if (child / "manifest.json").is_file():
                    numbers.append(int(child.name))
        return sorted(numbers)

    def _read(self, model: str, version: str) -> ModelVersion:
        manifest = self.root / "models" / model / version / "manifest.json"
        if not manifest.is_file():
            raise ResearchError(f"model {model} version {version} is not in the registry")
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ResearchError(f"model {model} version {version} manifest is not JSON") from exc
        artifact = payload.get("artifact")
        if not isinstance(artifact, str) or not artifact:
            raise ResearchError(f"model {model} version {version} manifest has no artifact")
        path = manifest.parent / artifact
        return ModelVersion(
            model=str(payload.get("model", model)),
            version=str(payload.get("version", version)),
            path=str(path),
            experiment_id=payload.get("experiment_id"),
            config=dict(payload.get("config") or {}),
            metrics=dict(payload.get("metrics") or {}),
            created_at=str(payload.get("created_at", "")),
        )


def _experiment(payload: object, line_number: int) -> Experiment:
    if not isinstance(payload, dict):
        raise ResearchError(f"experiment log line {line_number} must be an object")
    try:
        return Experiment(
            experiment_id=_label(payload["experiment_id"], "experiment_id"),
            name=_label(payload["name"], "name"),
            model=_label(payload["model"], "model"),
            config=dict(payload["config"]),
            metrics=dict(payload["metrics"]),
            created_at=_label(payload["created_at"], "created_at"),
            notes=str(payload.get("notes", "")),
            model_version=None if payload.get("model_version") is None else str(payload["model_version"]),
        )
    except (KeyError, TypeError) as exc:
        raise ResearchError(f"experiment log line {line_number} is missing a field") from exc


def _mapping(value: object, name: str) -> dict:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ResearchError(f"{name} must be an object")
    return dict(json_ready(value, name))


def _identifier(value: str | None, name: str) -> str:
    if value is None:
        return uuid.uuid4().hex[:12]
    return _label(value, name)


def _label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ResearchError(f"{name} must be a non-empty string")
    return value.strip()


def _notes(value: object) -> str:
    if not isinstance(value, str):
        raise ResearchError("notes must be a string")
    return value


def _model_dir(model: object) -> str:
    name = _label(model, "model")
    if any(character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-" for character in name):
        raise ResearchError("model must contain only letters, digits, dots, underscores, and hyphens")
    return name


def _version_label(version: object) -> str:
    label = _label(version, "version")
    if not label.isdigit() or str(int(label)) != label:
        raise ResearchError("version must be a positive integer")
    return label


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
