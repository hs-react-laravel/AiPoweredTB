"""Save and load multi-horizon event model artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb


def save_scale_artifacts(directory: Path, scale: str, artifacts: dict[str, Any]) -> dict[str, Any]:
    """Write boosters for one scale; return a JSON-serializable manifest fragment."""

    variant = artifacts.get("variant", "A")
    manifest: dict[str, Any] = {"variant": variant, "horizons": artifacts.get("horizons", [])}
    if variant == "A":
        iterations = {}
        for horizon, booster in (artifacts.get("boosters") or {}).items():
            tag = int(horizon)
            path = directory / f"{scale}_mh_h{tag}_event.txt"
            iteration = int(artifacts.get("iterations", {}).get(horizon, 1))
            booster.save_model(str(path), num_iteration=iteration)
            iterations[str(tag)] = iteration
        manifest["iterations"] = iterations
    elif variant == "B":
        booster = artifacts.get("booster")
        if booster is not None:
            iteration = int(artifacts.get("iteration", 1))
            path = directory / f"{scale}_mh_shared_event.txt"
            booster.save_model(str(path), num_iteration=iteration)
            manifest["iteration"] = iteration
            manifest["feature_columns"] = artifacts.get("feature_columns", [])
    elif variant == "C":
        booster = artifacts.get("booster")
        if booster is not None:
            iteration = int(artifacts.get("iteration", 1))
            path = directory / f"{scale}_mh_hazard.txt"
            booster.save_model(str(path), num_iteration=iteration)
            manifest["iteration"] = iteration
            manifest["max_horizon"] = artifacts.get("max_horizon")
            manifest["feature_columns"] = artifacts.get("feature_columns", [])
    return manifest


def load_scale_artifacts(directory: Path, scale: str, manifest: dict[str, Any]) -> dict[str, Any]:
    variant = manifest.get("variant", "A")
    if variant == "A":
        boosters = {}
        iterations = {}
        for key, iteration in (manifest.get("iterations") or {}).items():
            horizon = int(key)
            boosters[horizon] = lgb.Booster(model_file=str(directory / f"{scale}_mh_h{horizon}_event.txt"))
            iterations[horizon] = int(iteration)
        return {"variant": "A", "horizons": manifest.get("horizons", []), "boosters": boosters, "iterations": iterations}
    if variant == "B":
        path = directory / f"{scale}_mh_shared_event.txt"
        return {
            "variant": "B",
            "horizons": manifest.get("horizons", []),
            "booster": lgb.Booster(model_file=str(path)),
            "iteration": int(manifest.get("iteration", 1)),
            "feature_columns": manifest.get("feature_columns", []),
        }
    path = directory / f"{scale}_mh_hazard.txt"
    return {
        "variant": "C",
        "horizons": manifest.get("horizons", []),
        "booster": lgb.Booster(model_file=str(path)),
        "iteration": int(manifest.get("iteration", 1)),
        "max_horizon": manifest.get("max_horizon"),
        "feature_columns": manifest.get("feature_columns", []),
    }


def write_manifest(directory: Path, data: dict[str, Any]) -> None:
    path = directory / "multi_horizon.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / "multi_horizon.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))