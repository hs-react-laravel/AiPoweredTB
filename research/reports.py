"""Standardized evaluation reports.

The report records the protocol (walk-forward or a single chronological
split), the cost assumptions, the purged and embargoed bars, and the
comparison against the simple rules. Numbers are the metrics from one
evaluation. The writer does not refit a model.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from backtest.costs import CostModel
from research.errors import FRAMEWORK_NAME, FRAMEWORK_VERSION, ResearchError
from research.purged_split import ChronologicalSplit, PurgedFold


def render_report(
    *,
    model: str,
    metrics: dict,
    costs: CostModel,
    folds: tuple[PurgedFold, ...] | list[PurgedFold] | None = None,
    split: ChronologicalSplit | None = None,
    baselines: pd.DataFrame | None = None,
    notes: str = "",
) -> str:
    """Markdown evaluation for one model on one protocol."""

    if not isinstance(model, str) or not model.strip():
        raise ResearchError("model name must be a non-empty string")
    costs.validate()
    lines = [
        f"# {model.strip()}",
        "",
        f"{FRAMEWORK_NAME} {FRAMEWORK_VERSION}.",
        "",
        "## Protocol",
        "",
        "Training bars whose labels reach the next partition are purged. "
        "The embargo withholds a buffer of bars on either side of a test partition "
        "when those bars were part of the training candidate and the purge did not already remove them.",
        "",
    ]
    if folds is not None:
        lines.extend(_fold_section(tuple(folds)))
    if split is not None:
        lines.extend(_split_section(split))
    lines.extend(_cost_section(costs, metrics))
    lines.extend(_metric_section(metrics))
    if baselines is not None:
        lines.extend(_baseline_section(baselines))
    if notes:
        lines.extend(["## Notes", "", notes.strip(), ""])
    return "\n".join(lines)


def write_report(path: str | Path, text: str) -> Path:
    """Write ``text`` as UTF-8 and return the path."""

    if not isinstance(text, str) or not text.strip():
        raise ResearchError("report text must be a non-empty string")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")
    return destination


def _fold_section(folds: tuple[PurgedFold, ...]) -> list[str]:
    lines = [
        "## Walk-forward",
        "",
        "| fold | train kept | purged | embargoed | test |",
        "| ---: | --- | ---: | ---: | --- |",
    ]
    for fold in folds:
        lines.append(
            f"| {fold.index} | {_span(fold.train)} | {fold.purged.size} | {fold.embargoed.size} | {_span(fold.test)} |"
        )
    lines.append("")
    return lines


def _split_section(split: ChronologicalSplit) -> list[str]:
    lines = [
        "## Chronological split",
        "",
        "| split | kept | purged | embargoed |",
        "| --- | --- | ---: | ---: |",
        f"| train | {_span(split.train)} | {split.purged_train.size} | {split.embargoed_train.size} |",
        f"| validation | {_span(split.validation)} | {split.purged_validation.size} | {split.embargoed_validation.size} |",
        f"| test | {_span(split.test)} | 0 | 0 |",
        "",
    ]
    return lines


def _cost_section(costs: CostModel, metrics: dict) -> list[str]:
    funding = "Funding is charged on each candle that contains a funding instant."
    if not metrics.get("funding_applied"):
        funding = "Funding is recorded as not applied on this evaluation."
    return [
        "## Costs",
        "",
        f"Commission {costs.commission_bps:g} bps, spread {costs.spread_bps:g} bps, "
        f"slippage {costs.slippage_bps:g} bps. Funding rate {costs.funding_rate:g} "
        f"every {costs.funding_interval_ms} ms.",
        "",
        funding,
        "",
        "A unit of turnover pays commission plus half the spread plus slippage. "
        "The book starts flat and flattens after the last bar unless the evaluation says otherwise. "
        "A long pays a positive funding rate and a short receives it.",
        "",
    ]


def _metric_section(metrics: dict) -> list[str]:
    rows = (
        "bars",
        "hit_rate",
        "win_rate",
        "mean_net",
        "mean_gross",
        "total_return",
        "sharpe",
        "max_drawdown",
        "profit_factor",
        "expectancy",
        "turnover",
        "cost_drag",
    )
    lines = ["## Results", "", "| metric | value |", "| --- | ---: |"]
    for name in rows:
        if name not in metrics:
            continue
        lines.append(f"| {name} | {_fmt(metrics[name])} |")
    lines.append("")
    return lines


def _baseline_section(baselines: pd.DataFrame) -> list[str]:
    columns = [name for name in ("name", "hit_rate", "mean_net", "total_return", "sharpe", "max_drawdown", "cost_drag") if name in baselines.columns]
    header = "| " + " | ".join(columns) + " |"
    rule = "|" + "|".join("---:" if name != "name" else " ---" for name in columns) + "|"
    lines = ["## Baselines", "", header, rule]
    for _, row in baselines.iterrows():
        cells = []
        for name in columns:
            value = row[name]
            cells.append(str(value) if name == "name" else _fmt(value))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _span(indices) -> str:
    if len(indices) == 0:
        return "none"
    start = int(indices[0])
    end = int(indices[-1]) + 1
    if len(indices) == 1 or int(indices[-1]) - start + 1 == len(indices):
        return f"{start}:{end} ({len(indices)})"
    return f"{start}:{end} ({len(indices)} bars)"


def _fmt(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if not math.isfinite(float(value)):
        if math.isnan(float(value)):
            return ""
        return "inf" if float(value) > 0 else "-inf"
    return f"{float(value):.4f}"
