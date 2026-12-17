import pandas as pd
import pytest

from ml.joint_swing.adapters import validate_duration_deployment
from ml.joint_swing.inference import infer_pivot_status_causal


def test_infer_pivot_status_ignores_label_columns():
    row = pd.Series(
        {
            "has_swing": 1,
            "bars_since_swing": 5,
            "pivot_is_future": True,
            "pivot_is_existing": False,
        }
    )
    assert infer_pivot_status_causal(row) == "forward"


def test_validate_duration_deployment_blocks_without_research(tmp_path):
    root = tmp_path / "duration"
    root.mkdir()
    manifest = {
        "status": "complete",
        "models": {
            "major": {
                "pivot": {"selected": "abstain", "deployment_approved": False},
                "confirmation": {
                    "selected": "abstain",
                    "deployment_approved": False,
                },
                "survival": {
                    "selected": "abstain",
                    "deployment_approved": False,
                },
            }
        },
    }
    (root / "manifest.json").write_text(
        __import__("json").dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(PermissionError, match="--research"):
        validate_duration_deployment(root, ("major",), research=False)

    report = validate_duration_deployment(root, ("major",), research=True)
    assert report["research_mode"] is True