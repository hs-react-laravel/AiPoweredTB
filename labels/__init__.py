"""Event labels for the next confirmed swings.

Future swings are training targets. Point-in-time features stay in
``features`` and are not built from these columns.
"""

from labels.errors import LabelError
from labels.leakage_audit import (
    LeakageReport,
    assert_no_leakage,
    audit_feature_causality,
    audit_feature_isolation,
    audit_labels,
    purge_label_windows,
)
from labels.scenario_labels import LABEL_COLUMNS, SCENARIOS, future_structure_labels

__all__ = [
    "LABEL_COLUMNS",
    "SCENARIOS",
    "LabelError",
    "LeakageReport",
    "assert_no_leakage",
    "audit_feature_causality",
    "audit_feature_isolation",
    "audit_labels",
    "future_structure_labels",
    "purge_label_windows",
]
