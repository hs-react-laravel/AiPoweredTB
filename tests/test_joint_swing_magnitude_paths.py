from pathlib import Path

import pytest

from ml.joint_swing.adapters import (
    missing_magnitude_artifacts,
    trained_magnitude_scales,
    validate_magnitude_for_scales,
)


def test_trained_magnitude_scales_reads_report(tmp_path: Path):
    root = tmp_path / "magnitude"
    root.mkdir()
    (root / "magnitude_report.json").write_text(
        '{"major": {}}',
        encoding="utf-8",
    )
    assert trained_magnitude_scales(root) == {"major"}


def test_validate_magnitude_raises_with_trained_hint(tmp_path: Path):
    root = tmp_path / "magnitude"
    root.mkdir()
    (root / "magnitude_report.json").write_text(
        '{"major": {}}',
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="--scale major"):
        validate_magnitude_for_scales(root, ("intermediate",))

    missing = missing_magnitude_artifacts(root, ("intermediate",))
    assert missing