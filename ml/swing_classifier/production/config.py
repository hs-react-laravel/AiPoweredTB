"""Release 1.2.0 configuration and paths."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RELEASE_VERSION = "1.2.0"

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_SPEC = _REPO_ROOT / "configs" / "swing_classifier" / "release_1_2_0.json"


def default_release_spec_path() -> Path:
    return _DEFAULT_SPEC


def load_release_spec(path: Path | None = None) -> dict[str, Any]:
    location = path or _DEFAULT_SPEC
    if not location.is_file():
        raise FileNotFoundError(f"release spec not found: {location}")
    return json.loads(location.read_text(encoding="utf-8"))


def experiments_root(spec: dict[str, Any]) -> Path:
    return _REPO_ROOT / str(spec.get("experiments_root", "models/swing_classifier/experiments"))


def release_root(spec: dict[str, Any]) -> Path:
    return _REPO_ROOT / str(spec.get("release_root", f"models/swing_classifier/releases/{RELEASE_VERSION}"))


def current_pointer_path() -> Path:
    return _REPO_ROOT / "models" / "swing_classifier" / "current.json"