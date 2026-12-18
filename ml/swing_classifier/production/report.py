"""Markdown validation summaries for production releases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_validation_report(payload: dict[str, Any]) -> str:
    lines = [
        f"# Swing classifier {payload.get('model_version', '?')} validation",
        "",
        f"**Gate:** {'PASS' if payload.get('passed') else 'FAIL'} "
        f"({payload.get('passed_count', 0)}/{payload.get('total_count', 0)} checks)",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "| --- | --- | --- |",
    ]
    for row in payload.get("checks") or []:
        status = "pass" if row.get("passed") else "fail"
        lines.append(f"| {row.get('name', '?')} | {status} | {row.get('detail', '')} |")
    lines.append("")
    return "\n".join(lines)


def write_validation_markdown(validation_json: Path, md_path: Path | None = None) -> Path:
    payload = json.loads(validation_json.read_text(encoding="utf-8"))
    target = md_path or validation_json.with_suffix(".md")
    target.write_text(render_validation_report(payload), encoding="utf-8")
    return target