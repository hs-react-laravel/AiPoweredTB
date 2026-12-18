from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.swing_classifier.correctness.cache_fingerprint import run_a3
from ml.swing_classifier.correctness.champion import run_a1
from ml.swing_classifier.correctness.comparison import run_a4_comparison_training
from ml.swing_classifier.correctness.manifest import (
    correctness_experiment_ids,
    load_correctness_manifest,
    output_root,
)
from ml.swing_classifier.correctness.parity import run_a0
from ml.swing_classifier.correctness.point_in_time import run_a2

_RUNNERS = {
    "1.3.0-A0": lambda **_kw: run_a0(),
    "1.3.0-A1": lambda **_kw: run_a1(),
    "1.3.0-A2": lambda **_kw: run_a2(),
    "1.3.0-A3": lambda **_kw: run_a3(),
    "1.3.0-A4": lambda **_kw: run_a4_comparison_training(),
}


def run_correctness_experiment(experiment_id: str, **kwargs: Any) -> dict[str, Any]:
    runner = _RUNNERS.get(experiment_id)
    if runner is None:
        raise KeyError(f"no runner for {experiment_id!r}")
    return runner(**kwargs)


def run_acceptance_gate(
    *,
    experiment_ids: tuple[str, ...] | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    manifest = load_correctness_manifest()
    ids = experiment_ids or correctness_experiment_ids(manifest)
    results: list[dict[str, Any]] = []
    for exp_id in ids:
        results.append(run_correctness_experiment(exp_id))
    passed = all(row.get("passed") for row in results)
    payload = {
        "lineage": manifest.get("lineage"),
        "title": manifest.get("title"),
        "passed": passed,
        "experiments": results,
        "acceptance_gate": manifest.get("acceptance_gate"),
    }
    if write_report:
        root = output_root(manifest)
        root.mkdir(parents=True, exist_ok=True)
        (root / "correctness_report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def summarize_gate(report: dict[str, Any]) -> str:
    lines = [
        f"1.3.0-A correctness gate: {'PASS' if report.get('passed') else 'FAIL'}",
        "",
    ]
    for block in report.get("experiments") or []:
        status = "PASS" if block.get("passed") else "FAIL"
        lines.append(f"  {block.get('experiment_id')}  {status}")
        for check in block.get("checks") or []:
            mark = "ok" if check.get("passed") else "FAIL"
            detail = check.get("detail") or ""
            suffix = f" ({detail})" if detail else ""
            lines.append(f"    - {check.get('name')}: {mark}{suffix}")
    return "\n".join(lines)