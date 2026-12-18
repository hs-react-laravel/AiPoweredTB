"""Holdout scores and the conditional swing-transition baseline.

The baseline is the training distribution of the next event given the last
confirmed relation. It is the historical transition frequency, sampled on
the same decision bars as the classifier. Laplace smoothing keeps an unseen
successor off zero, and the legal-transition mask is applied afterward.

Probability skill is ``1 - log_loss(model) / log_loss(baseline)``. Positive
skill means the calibrated classifier assigns more probability to the
realized event than that transition table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.swing_classifier.calibrate import CLASSES, CLASS_INDEX, DISPLAY_NAMES, NAMED_RELATIONS, legal_mask

_ALPHA = 0.5


@dataclass
class TransitionBaseline:
    """Smoothed ``P(next event | last confirmed relation)`` from one training block."""

    counts: dict[str, np.ndarray]
    global_counts: np.ndarray
    alpha: float = _ALPHA

    def predict(self, relation: np.ndarray, direction: np.ndarray) -> np.ndarray:
        names = np.asarray(relation, dtype=object)
        side = np.asarray(direction, dtype=np.float64)
        raw = np.zeros((names.shape[0], len(CLASSES)), dtype=np.float64)
        for index, name in enumerate(names):
            key = condition_key(str(name), float(side[index]))
            counts = self.counts.get(key, self.global_counts)
            raw[index] = counts + self.alpha
        return legal_mask(raw, side)


def fit_transition_baseline(relation: np.ndarray, direction: np.ndarray, labels: np.ndarray) -> TransitionBaseline:
    """Count training labels for each last confirmed relation."""

    names = np.asarray(relation, dtype=object)
    side = np.asarray(direction, dtype=np.float64)
    actual = np.asarray(labels, dtype=object)
    counts: dict[str, np.ndarray] = {}
    total = np.zeros(len(CLASSES), dtype=np.float64)
    for name, way, label in zip(names, side, actual):
        key = condition_key(str(name), float(way))
        row = counts.setdefault(key, np.zeros(len(CLASSES), dtype=np.float64))
        slot = CLASS_INDEX[str(label)]
        row[slot] += 1.0
        total[slot] += 1.0
    if float(total.sum()) <= 0:
        raise ValueError("the transition baseline needs training labels")
    return TransitionBaseline(counts=counts, global_counts=total, alpha=_ALPHA)


def condition_key(relation: str, direction: float) -> str:
    """Bucket a bar by the swing that is already confirmed."""

    if relation:
        return relation
    if direction > 0:
        return "high_anchor"
    if direction < 0:
        return "low_anchor"
    return "none"


def event_transitions(previous: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    """Swing-to-swing counts among the four named relations. Rows are the previous event."""

    table = np.zeros((4, 4), dtype=np.int64)
    index = {name: slot for slot, name in enumerate(NAMED_RELATIONS)}
    for left, right in zip(np.asarray(previous, dtype=object), np.asarray(nxt, dtype=object)):
        if str(left) in index and str(right) in index:
            table[index[str(left)], index[str(right)]] += 1
    return table


def log_loss(y_index: np.ndarray, proba: np.ndarray) -> float:
    actual = np.asarray(y_index, dtype=np.int64)
    chosen = np.asarray(proba, dtype=np.float64)[np.arange(actual.size), actual]
    return float(-np.mean(np.log(np.clip(chosen, 1e-15, 1.0))))


def brier_score(y_index: np.ndarray, proba: np.ndarray) -> float:
    actual = np.asarray(y_index, dtype=np.int64)
    probabilities = np.asarray(proba, dtype=np.float64)
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(actual.size), actual] = 1.0
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def probability_skill(model_log_loss: float, baseline_log_loss: float) -> float:
    """Positive when the model log loss is lower than the baseline log loss."""

    if not np.isfinite(model_log_loss) or not np.isfinite(baseline_log_loss):
        return float("nan")
    if baseline_log_loss <= 1e-15:
        return 0.0 if model_log_loss <= 1e-15 else float("-inf")
    return float(1.0 - model_log_loss / baseline_log_loss)


def classification_metrics(y_index: np.ndarray, predicted: np.ndarray) -> dict:
    """Accuracy, balanced accuracy, macro F1, and the confusion matrix."""

    actual = np.asarray(y_index, dtype=np.int64)
    guess = np.asarray(predicted, dtype=np.int64)
    labels = list(range(len(CLASSES)))
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for row, column in zip(actual, guess):
        confusion[int(row), int(column)] += 1
    per_class = {}
    recalls = []
    f1_scores = []
    for index, name in enumerate(CLASSES):
        support = int(confusion[index].sum())
        hits = int(confusion[index, index])
        predicted_count = int(confusion[:, index].sum())
        precision = hits / predicted_count if predicted_count else None
        recall = hits / support if support else None
        if precision is None or recall is None or precision + recall == 0:
            f1 = None
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        if recall is not None:
            recalls.append(recall)
            f1_scores.append(0.0 if f1 is None else f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "accuracy": float(np.mean(actual == guess)) if actual.size else None,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else None,
        "confusion": confusion.tolist(),
        "per_class": per_class,
        "labels": labels,
    }


def expected_calibration_error(proba: np.ndarray, y_index: np.ndarray, *, bins: int = 10) -> tuple[float, list[dict]]:
    """Confidence ECE. Confidence is the probability of the chosen class."""

    probabilities = np.asarray(proba, dtype=np.float64)
    actual = np.asarray(y_index, dtype=np.int64)
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == actual
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    error = 0.0
    count = len(actual)
    for index in range(bins):
        if index == bins - 1:
            mask = (confidence >= edges[index]) & (confidence <= edges[index + 1])
        else:
            mask = (confidence >= edges[index]) & (confidence < edges[index + 1])
        size = int(mask.sum())
        if size == 0:
            accuracy = None
            mean_confidence = None
        else:
            accuracy = float(correct[mask].mean())
            mean_confidence = float(confidence[mask].mean())
            error += (size / count) * abs(accuracy - mean_confidence)
        rows.append(
            {
                "bin_low": float(edges[index]),
                "bin_high": float(edges[index + 1]),
                "rows": size,
                "accuracy": accuracy,
                "confidence": mean_confidence,
            }
        )
    return float(error), rows


def render_report(report: dict) -> str:
    """Markdown report for the trained scales and the probability-skill gate."""

    series = report["series"]
    lines = [
        "# Next swing classification",
        "",
        f"Swing classifier {report['swing_version']} on feature spec {report['feature_spec_version']}.",
        *(
            [f"Experiment {report['experiment']['id']}: {report['experiment'].get('title', '')}."]
            if report.get("experiment", {}).get("id")
            else []
        ),
        "",
        "## Label",
        "",
        report["label"]["rule"],
        "",
        (
            "The classes are HH, HL, LH, LL, and No swing. "
            "An exact equal pivot is not given a higher or lower name, so those rows are left out. "
            "The first pivot on a side has no relation yet and is left out when it falls inside the horizon."
        ),
        "",
        "## Sample",
        "",
        (
            f"{series['rows']} bars"
            + (f" of {series['symbol']} {series['timeframe']}" if series.get("symbol") else "")
            + (
                f" (last {series['training_days']} calendar days)"
                if series.get("training_days")
                else ""
            )
            + f", from {series['first_open_time_utc']} to {series['last_open_time_utc']}."
        ),
        (
            "Each scale has its own classifier. "
            "Training rows whose label window reaches the next block are purged. "
            "The test block is scored once."
        ),
        "",
    ]
    for scale in report["scales"]:
        lines.extend(_scale_section(scale))
    gate = report["gate"]
    lines.extend(
        [
            "## Validation gate",
            "",
            (
                "Positive out-of-sample probability skill relative to the conditional swing-transition baseline. "
                "Skill is 1 minus the model log loss divided by the baseline log loss."
            ),
            "",
            "| scale | model log loss | baseline log loss | skill |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in gate["scales"]:
        lines.append(
            f"| {row['scale']} | {_fmt(row['log_loss'])} | {_fmt(row['baseline_log_loss'])} | {_fmt(row['skill'])} |"
        )
    verdict = "passes" if gate["passed"] else "does not pass"
    lines.extend(["", f"The gate {verdict}.", ""])
    research = report.get("research_gate")
    if research:
        lines.extend(
            [
                "## Research validation gate (1.2.0 targets)",
                "",
                (
                    "Initial research acceptance thresholds from "
                    "`configs/swing_classifier/experiments_1_2_0_lineage.json`. "
                    "No-swing improvements must meet precision and predicted-rate limits, not recall alone."
                ),
                "",
                f"Overall: **{'PASS' if research.get('passed') else 'FAIL'}** "
                f"({sum(1 for row in research.get('checks') or [] if row.get('passed'))}/"
                f"{len(research.get('checks') or [])} checks).",
                "",
                "| scale | group | metric | value | target | ok |",
                "| --- | --- | --- | ---: | ---: | --- |",
            ]
        )
        for row in research.get("checks") or []:
            value = row.get("value")
            value_s = _fmt(value) if value is not None else "n/a"
            lines.append(
                f"| {row.get('scale')} | {row.get('group')} | {row.get('metric')} | {value_s} | "
                f"{_fmt(row.get('target'))} | {'yes' if row.get('passed') else 'no'} |"
            )
        lines.append("")
    example = report.get("example")
    if example:
        lines.extend(
            [
                "## Example model output",
                "",
                (
                    f"{example['scale']} at {example['open_time_utc']}. "
                    f"The last confirmed relation is {example['last_relation'] or 'none'}."
                ),
                "",
                "| event | probability |",
                "| --- | ---: |",
            ]
        )
        for name, probability in example["probabilities"].items():
            lines.append(f"| {DISPLAY_NAMES[name]} | {_pct(probability)} |")
        lines.append("")
    return "\n".join(lines)


def _scale_section(scale: dict) -> list[str]:
    splits = scale["splits"]
    lines = [
        f"## {scale['name']}",
        "",
        (
            f"{scale['purpose']}. The reversal threshold is {scale['atr_multiple']:g} ATR. "
            f"The coverage horizon is {scale['horizon']} bars "
            f"(the training-prefix {scale['coverage_quantile']:g} quantile of confirmation distance"
            + (", capped so the purge cannot consume a block" if scale["horizon_capped"] else "")
            + ")."
        ),
        "",
        "| split | rows | first | last | HH | HL | LH | LL | No swing |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("fit", "validation", "calibration", "test"):
        block = splits[name]
        share = block["class_share"]
        lines.append(
            f"| {name} | {block['rows']} | {block['first_open_time_utc']} | {block['last_open_time_utc']} | "
            f"{share['HH']:.3f} | {share['HL']:.3f} | {share['LH']:.3f} | {share['LL']:.3f} | "
            f"{share['no_swing']:.3f} |"
        )
    lines.extend(
        [
            "",
            (
                f"Purged rows: {splits['purged_fit']} at the validation cut, "
                f"{splits['purged_train']} at the calibration cut, "
                f"{splits['purged_calibration']} at the test cut. "
                f"Class weights are inverse frequency on the fit block, capped at {scale['weight_cap']:g}."
            ),
            "",
            "Training swing-to-swing counts. Rows are the previous named relation and columns are the next one.",
            "",
            "| | HH | HL | LH | LL |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in zip(("HH", "HL", "LH", "LL"), scale["event_transitions"]):
        lines.append(f"| {name} | {row[0]} | {row[1]} | {row[2]} | {row[3]} |")
    calibration = scale["calibration"]
    lines.extend(
        [
            "",
            "### Calibration",
            "",
            (
                f"Temperature {calibration['temperature']:.4f} was fit on the calibration block, "
                "with the legal-transition mask inside the loss. "
                "The table is the test block, scored once with that temperature."
            ),
            "",
            "| | log loss | brier | ECE |",
            "| --- | ---: | ---: | ---: |",
            (
                f"| raw | {_fmt(calibration['log_loss_raw'])} | {_fmt(calibration['brier_raw'])} | "
                f"{_fmt(calibration['ece_raw'])} |"
            ),
            (
                f"| temperature | {_fmt(calibration['log_loss_temperature'])} | {_fmt(calibration['brier_temperature'])} | "
                f"{_fmt(calibration['ece_temperature'])} |"
            ),
            (
                f"| temperature and mask | {_fmt(calibration['log_loss'])} | {_fmt(calibration['brier'])} | "
                f"{_fmt(calibration['ece'])} |"
            ),
            "",
        ]
    )
    holdout = scale["test"]
    lines.extend(
        [
            "### Test",
            "",
            (
                f"Accuracy {_fmt(holdout['accuracy'])}, balanced accuracy {_fmt(holdout['balanced_accuracy'])}, "
                f"macro F1 {_fmt(holdout['macro_f1'])}."
            ),
            (
                f"Log loss {_fmt(holdout['log_loss'])} against the transition baseline "
                f"{_fmt(holdout['baseline_log_loss'])}. Skill {_fmt(holdout['skill'])}."
            ),
            "",
            "| class | precision | recall | f1 | support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name in CLASSES:
        item = holdout["per_class"][name]
        lines.append(
            f"| {DISPLAY_NAMES[name]} | {_fmt(item['precision'])} | {_fmt(item['recall'])} | "
            f"{_fmt(item['f1'])} | {item['support']} |"
        )
    lines.extend(
        [
            "",
            "Confusion matrix, rows are the label and columns are the prediction:",
            "",
            "| | HH | HL | LH | LL | No swing |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in zip(CLASSES, holdout["confusion"]):
        lines.append("| " + DISPLAY_NAMES[name] + " | " + " | ".join(str(value) for value in row) + " |")
    vm = scale.get("validation_metrics") or {}
    if vm:
        lines.extend(["", "### Extended validation metrics", ""])
        combined_vm = vm.get("combined") or {}
        if combined_vm:
            lines.append(
                f"- No-swing actual rate {_pct(combined_vm.get('actual_no_swing_rate'))}, "
                f"predicted {_pct(combined_vm.get('predicted_no_swing_rate'))}, "
                f"ECE {_fmt(combined_vm.get('ece'))}."
            )
        abstain = vm.get("confidence_abstention") or {}
        if abstain:
            lines.append(
                f"- Confidence policy coverage: swing {_pct(abstain.get('coverage_swing'))}, "
                f"no_swing {_pct(abstain.get('coverage_no_swing'))}, "
                f"uncertain {_pct(abstain.get('coverage_uncertain'))}."
            )
        regimes = vm.get("regime_breakdown") or {}
        if regimes:
            lines.extend(["", "| regime | rows | bal acc | no-swing recall | no-swing precision |", "| --- | ---: | ---: | ---: | ---: |"])
            for regime, row in sorted(regimes.items()):
                lines.append(
                    f"| {regime} | {row.get('rows')} | {_fmt(row.get('balanced_accuracy'))} | "
                    f"{_fmt(row.get('no_swing_recall'))} | {_fmt(row.get('no_swing_precision'))} |"
                )
            lines.append("")
    lines.extend(
        [
            "",
            "| model | log loss | brier | accuracy | balanced accuracy | macro F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| classifier | {_fmt(holdout['log_loss'])} | {_fmt(holdout['brier'])} | {_fmt(holdout['accuracy'])} | "
                f"{_fmt(holdout['balanced_accuracy'])} | {_fmt(holdout['macro_f1'])} |"
            ),
            (
                f"| transition baseline | {_fmt(holdout['baseline_log_loss'])} | {_fmt(holdout['baseline_brier'])} | "
                f"{_fmt(holdout['baseline_accuracy'])} | {_fmt(holdout['baseline_balanced_accuracy'])} | "
                f"{_fmt(holdout['baseline_macro_f1'])} |"
            ),
            "",
            "Share of split gain:",
            "",
            "| feature | gain share |",
            "| --- | ---: |",
        ]
    )
    for row in scale["importance"][:12]:
        lines.append(f"| {row['feature']} | {row['gain_share']:.3f} |")
    lines.append("")
    return lines


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not np.isfinite(value):
        return ""
    return f"{float(value):.4f}"


def _pct(value: float) -> str:
    return f"{100.0 * float(value):.0f}%"
