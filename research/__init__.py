"""Purged walk-forward validation, costs, baselines, and model registries."""

from research.baselines import RULES, baseline_positions, compare_baselines
from research.cost_model import CostedPath, apply_costs, funding_events, turnover_cost_rate
from research.errors import FRAMEWORK_NAME, FRAMEWORK_VERSION, ResearchError
from research.experiment_tracker import Experiment, ExperimentRegistry, ModelRegistry, ModelVersion
from research.metrics import evaluate
from research.purged_split import ChronologicalSplit, PurgedFold, chronological_split, purge_and_embargo, purged_walk_forward
from research.reports import render_report, write_report
from research.walk_forward import WalkForwardSplit, walk_forward

__all__ = [
    "FRAMEWORK_NAME",
    "FRAMEWORK_VERSION",
    "RULES",
    "ChronologicalSplit",
    "CostedPath",
    "Experiment",
    "ExperimentRegistry",
    "ModelRegistry",
    "ModelVersion",
    "PurgedFold",
    "ResearchError",
    "WalkForwardSplit",
    "apply_costs",
    "baseline_positions",
    "chronological_split",
    "compare_baselines",
    "evaluate",
    "funding_events",
    "purge_and_embargo",
    "purged_walk_forward",
    "render_report",
    "turnover_cost_rate",
    "walk_forward",
    "write_report",
]
