from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ml.swing_classifier.calibrate import SwingError

_DEFAULT = Path(__file__).resolve().parents[3] / "configs" / "swing_classifier" / "correctness_1_3_0.json"


def manifest_path() -> Path:
    raw = os.environ.get("SWING_CLASSIFIER_CORRECTNESS_CONFIG")
    return Path(raw) if raw else _DEFAULT


def load_correctness_manifest(path: Path | None = None) -> dict[str, Any]:
    location = path or manifest_path()
    if not location.is_file():
        raise SwingError(f"correctness manifest not found: {location}")
    return json.loads(location.read_text(encoding="utf-8"))


def correctness_experiment_ids(manifest: dict[str, Any] | None = None) -> tuple[str, ...]:
    data = manifest or load_correctness_manifest()
    return tuple(str(value) for value in data.get("experiment_ids") or ())


def correctness_spec(experiment_id: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    data = manifest or load_correctness_manifest()
    block = (data.get("experiments") or {}).get(experiment_id)
    if not block:
        known = ", ".join(correctness_experiment_ids(data))
        raise SwingError(f"unknown correctness experiment {experiment_id!r}; choose from: {known}")
    return dict(block)


def output_root(manifest: dict[str, Any] | None = None) -> Path:
    data = manifest or load_correctness_manifest()
    return Path(data.get("output_root") or "models/swing_classifier/correctness/1.3.0-A")


def resolve_repo_path(relative: str) -> Path:
    root = Path(__file__).resolve().parents[3]
    return root / relative.replace("\\", "/")