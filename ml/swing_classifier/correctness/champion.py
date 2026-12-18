from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.swing_classifier.correctness.manifest import resolve_repo_path
from ml.swing_classifier.experiments import load_evaluation_report


def load_champion_config(path: Path | None = None) -> dict[str, Any]:
    location = path or resolve_repo_path("configs/swing_classifier/champion_1_2_0_frozen.json")
    return json.loads(location.read_text(encoding="utf-8"))


def run_a1(*, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify the local 1.2.0 release still matches the frozen champion metrics."""

    data = config or load_champion_config()
    release_dir = resolve_repo_path(str(data.get("release_dir", "models/swing_classifier/releases/1.2.0")))
    report_path = release_dir / "swing_report.json"
    manifest_path = release_dir / "manifest.json"
    checks: list[dict[str, Any]] = []

    def _check(name: str, ok: bool, detail: str = "") -> dict[str, Any]:
        return {"name": name, "passed": bool(ok), "detail": detail}

    if not report_path.is_file():
        return {
            "experiment_id": "1.3.0-A1",
            "passed": False,
            "checks": [_check("release swing_report.json present", False, str(report_path))],
        }
    report = load_evaluation_report(release_dir)
    expected = data.get("metrics") or {}
    tol = data.get("tolerance") or {}
    ll_tol = float(tol.get("log_loss_abs", 1e-9))
    skill_tol = float(tol.get("skill_abs", 1e-9))

    by_name = {scale["name"]: scale for scale in report.get("scales") or []}
    for scale_name, metrics in expected.items():
        scale = by_name.get(scale_name)
        if scale is None:
            checks.append(_check(f"{scale_name} report scale present", False))
            continue
        test = scale.get("test") or {}
        ll = float(test.get("log_loss", float("nan")))
        skill = float(test.get("skill", float("nan")))
        exp_ll = float(metrics.get("test_log_loss"))
        exp_skill = float(metrics.get("test_skill"))
        checks.append(
            _check(
                f"{scale_name} test log_loss frozen",
                abs(ll - exp_ll) <= ll_tol,
                f"actual={ll} expected={exp_ll}",
            )
        )
        checks.append(
            _check(
                f"{scale_name} test skill frozen",
                abs(skill - exp_skill) <= skill_tol,
                f"actual={skill} expected={exp_skill}",
            )
        )

    source = str(data.get("source_experiment", "1.2.0-G"))
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for scale_name, spec in (manifest.get("scales") or {}).items():
            src = str(spec.get("source_experiment", ""))
            checks.append(
                _check(
                    f"{scale_name} release sources {source}",
                    src == source,
                    f"source_experiment={src}",
                )
            )
    else:
        checks.append(_check("manifest.json present", False, str(manifest_path)))

    passed = all(row["passed"] for row in checks)
    return {"experiment_id": "1.3.0-A1", "passed": passed, "checks": checks}