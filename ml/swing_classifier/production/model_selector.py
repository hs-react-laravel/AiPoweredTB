"""Assemble the 1.2.0 release directory from per-scale experiment artifacts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ml.swing_classifier.experiments import load_evaluation_report
from ml.swing_classifier.production.candidate_registry import (
    ScaleCandidate,
    auto_select_source,
    load_scale_candidate,
)
from ml.swing_classifier.production.config import (
    RELEASE_VERSION,
    experiments_root,
    load_release_spec,
    release_root,
)


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _scale_model_files(source: Path, scale: str, *, hierarchical: bool) -> list[str]:
    names = [f"{scale}.txt"]
    if hierarchical:
        names.extend([f"{scale}_event.txt"])
        if (source / f"{scale}_direction.txt").is_file():
            names.append(f"{scale}_direction.txt")
        elif (source / f"{scale}_shape.txt").is_file():
            names.append(f"{scale}_shape.txt")
        elif (source / f"{scale}_relation.txt").is_file():
            names.append(f"{scale}_relation.txt")
    return names


def _copy_multi_horizon_for_scale(source: Path, dest: Path, scale: str) -> dict[str, Any] | None:
    manifest_path = source / "multi_horizon.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if scale not in manifest:
        return None
    spec = manifest[scale]
    variant = spec.get("variant", "A")
    copied: dict[str, Any] = dict(spec)
    if variant == "A":
        for key, iteration in (spec.get("iterations") or {}).items():
            tag = int(key)
            _copy_if_exists(source / f"{scale}_mh_h{tag}_event.txt", dest / f"{scale}_mh_h{tag}_event.txt")
    elif variant == "B":
        _copy_if_exists(source / f"{scale}_mh_shared_event.txt", dest / f"{scale}_mh_shared_event.txt")
    elif variant == "C":
        _copy_if_exists(source / f"{scale}_mh_hazard.txt", dest / f"{scale}_mh_hazard.txt")
    return {scale: copied}


def assemble_release(
    spec: dict[str, Any] | None = None,
    *,
    output: Path | None = None,
    auto_select: bool = False,
) -> Path:
    """Copy validated scale bundles into ``releases/1.2.0`` and write ``manifest.json``."""

    data = spec or load_release_spec()
    exp_root = experiments_root(data)
    out = output or release_root(data)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    scale_dirs = {name: out / name for name in data.get("scales", {})}
    for path in scale_dirs.values():
        path.mkdir(parents=True)

    policy = data.get("selection_policy") or {}
    candidates = policy.get("candidate_experiments") or []
    tolerance = float(policy.get("prefer_simpler_within_log_loss_delta", 0.002))
    unified_source = data.get("unified_source_experiment")
    if not unified_source:
        source_ids = {
            str(spec.get("source_experiment"))
            for spec in (data.get("scales") or {}).values()
            if spec.get("source_experiment")
        }
        if len(source_ids) == 1:
            unified_source = next(iter(source_ids))

    manifest: dict[str, Any] = {
        "model_version": RELEASE_VERSION,
        "title": data.get("title", ""),
        "scales": {},
    }

    # Base swing.json from the first multiclass source.
    base_payload: dict[str, Any] | None = None
    merged_mh: dict[str, Any] = {}

    for scale_name, scale_spec in (data.get("scales") or {}).items():
        source_id = scale_spec.get("source_experiment")
        if auto_select:
            picked = auto_select_source(exp_root, candidates, scale_name, log_loss_tolerance=tolerance)
            if picked is not None:
                source_id = picked.experiment_id
        if not source_id:
            raise ValueError(f"no source experiment for scale {scale_name!r}")
        source_dir = exp_root / str(source_id)
        if not source_dir.is_dir():
            raise FileNotFoundError(f"missing experiment directory {source_dir}")

        architecture = str(scale_spec.get("architecture", "multiclass"))
        source_payload = json.loads((source_dir / "swing.json").read_text(encoding="utf-8"))
        hierarchical = architecture in ("hierarchical", "staged") or bool(
            source_payload.get("swing_params", {}).get("hierarchical")
            and architecture != "multiclass"
        )
        if architecture == "multiclass":
            hierarchical = False

        for name in _scale_model_files(source_dir, scale_name, hierarchical=hierarchical):
            _copy_if_exists(source_dir / name, out / name)
            _copy_if_exists(source_dir / name, scale_dirs[scale_name] / name)

        mh_spec = scale_spec.get("multi_horizon") or {}
        mh_enabled = bool(mh_spec.get("enabled"))
        mh_entry: dict[str, Any] | None = None
        if mh_enabled:
            mh_source = mh_spec.get("source_experiment") or source_id
            min_skill = float(mh_spec.get("min_reference_event_skill", 0.0))
            mh_candidate = load_scale_candidate(exp_root / str(mh_source), scale_name)
            skill = (mh_candidate.multi_horizon_ref_skill if mh_candidate else None) or float("-inf")
            force_unified_mh = unified_source is not None and str(mh_source) == str(unified_source)
            if skill >= min_skill or force_unified_mh:
                copied = _copy_multi_horizon_for_scale(exp_root / str(mh_source), out, scale_name)
                if copied:
                    merged_mh.update(copied)
                    mh_entry = {"enabled": True, "source_experiment": mh_source, **copied[scale_name]}
                else:
                    mh_enabled = False
            else:
                mh_enabled = False
        if not mh_enabled:
            mh_entry = {"enabled": False}

        candidate_row: ScaleCandidate | None = load_scale_candidate(source_dir, scale_name)
        manifest["scales"][scale_name] = {
            "source_experiment": source_id,
            "architecture": architecture,
            "hierarchical_variant": scale_spec.get("hierarchical_variant")
            or source_payload.get("swing_params", {}).get("hierarchical_variant"),
            "hierarchical_blend": scale_spec.get("hierarchical_blend"),
            "multi_horizon": mh_entry,
            "reference_metrics": (
                {
                    "log_loss": candidate_row.log_loss,
                    "skill": candidate_row.skill,
                    "balanced_accuracy": candidate_row.balanced_accuracy,
                }
                if candidate_row
                else None
            ),
        }

        if base_payload is None and not unified_source:
            base_payload = json.loads((source_dir / "swing.json").read_text(encoding="utf-8"))

    if base_payload is None and unified_source:
        unified_dir = exp_root / str(unified_source)
        if not unified_dir.is_dir():
            raise FileNotFoundError(f"missing unified experiment directory {unified_dir}")
        base_payload = json.loads((unified_dir / "swing.json").read_text(encoding="utf-8"))

    if base_payload is None:
        raise RuntimeError("release assembly did not load a base swing.json")

    if not unified_source:
        major_source = manifest["scales"].get("major", {}).get("source_experiment")
        if major_source:
            major_payload = json.loads((exp_root / major_source / "swing.json").read_text(encoding="utf-8"))
            for key in (
                "event_iterations",
                "shape_iterations",
                "hierarchical_temperatures",
                "hierarchical_blend",
                "staged_head_calibrators",
            ):
                if key in major_payload:
                    base_payload[key] = major_payload[key]
            base_payload["temperatures"]["major"] = major_payload["temperatures"]["major"]
            base_payload["iterations"]["major"] = major_payload["iterations"]["major"]
            base_payload["horizons"]["major"] = major_payload["horizons"]["major"]

    # Per-scale blend overrides from spec.
    blend = dict(base_payload.get("hierarchical_blend") or {})
    for scale_name, scale_spec in (data.get("scales") or {}).items():
        if "hierarchical_blend" in scale_spec and scale_spec["hierarchical_blend"] is not None:
            blend[scale_name] = float(scale_spec["hierarchical_blend"])
    base_payload["hierarchical_blend"] = blend

    swing_params = dict(base_payload.get("swing_params") or {})
    swing_params["experiment_id"] = RELEASE_VERSION
    variant_override = None
    for scale_spec in (data.get("scales") or {}).values():
        if scale_spec.get("hierarchical_variant"):
            variant_override = str(scale_spec["hierarchical_variant"])
            break
    swing_params["hierarchical"] = True
    swing_params["hierarchical_variant"] = variant_override or swing_params.get("hierarchical_variant", "B")
    swing_params["multi_horizon_event"] = bool(merged_mh)
    swing_params["multi_horizon_variant"] = (
        (data.get("scales", {}).get("intermediate", {}).get("multi_horizon") or {}).get("variant", "B")
        if merged_mh
        else swing_params.get("multi_horizon_variant", "A")
    )
    base_payload["swing_params"] = swing_params
    base_payload["release_manifest"] = manifest
    (out / "swing.json").write_text(json.dumps(base_payload, indent=2) + "\n", encoding="utf-8")

    if merged_mh:
        (out / "multi_horizon.json").write_text(json.dumps(merged_mh, indent=2) + "\n", encoding="utf-8")
    elif unified_source:
        mh_path = exp_root / str(unified_source) / "multi_horizon.json"
        if mh_path.is_file():
            shutil.copy2(mh_path, out / "multi_horizon.json")

    # Attach development reports for traceability (not walk-forward holdout).
    assembly_meta = {
        "model_version": RELEASE_VERSION,
        "manifest": manifest,
        "sources": {
            scale: str(exp_root / manifest["scales"][scale]["source_experiment"])
            for scale in manifest["scales"]
        },
    }
    (out / "assembly_report.json").write_text(json.dumps(assembly_meta, indent=2) + "\n", encoding="utf-8")
    primary = exp_root / str(manifest["scales"]["intermediate"]["source_experiment"])
    if (primary / "swing_report.json").is_file():
        shutil.copy2(primary / "swing_report.json", out / "swing_report.json")
        if (primary / "swing_report.md").is_file():
            shutil.copy2(primary / "swing_report.md", out / "swing_report.md")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    gate = validate_release(out)
    gate["assembly"] = assembly_meta
    (out / "validation_report.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    from ml.swing_classifier.production.report import write_validation_markdown

    write_validation_markdown(out / "validation_report.json", out / "validation_report.md")
    return out


def validate_release(directory: Path):
    from ml.swing_classifier.production.validation_gate import validate_release as _validate

    return _validate(directory)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Assemble swing classifier release 1.2.0")
    parser.add_argument("--spec", default=None, help="Path to release_1_2_0.json")
    parser.add_argument("--output", default=None, help="Output directory")
    parser.add_argument(
        "--auto-select",
        action="store_true",
        help="Override spec sources using walk-forward development reports",
    )
    args = parser.parse_args(argv)
    spec = load_release_spec(Path(args.spec)) if args.spec else None
    path = assemble_release(
        spec,
        output=Path(args.output) if args.output else None,
        auto_select=args.auto_select,
    )
    print(f"assembled release at {path}")


if __name__ == "__main__":
    main()