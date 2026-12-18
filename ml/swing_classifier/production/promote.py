"""Point ``current.json`` at an approved release."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ml.swing_classifier.production.config import RELEASE_VERSION, current_pointer_path
from ml.swing_classifier.production.validation_gate import validate_release


def promote_release(
    release_dir: Path,
    *,
    version: str = RELEASE_VERSION,
    skip_validation: bool = False,
) -> Path:
    path = Path(release_dir).resolve()
    if not skip_validation:
        report = validate_release(path)
        if not report.get("passed"):
            raise RuntimeError(f"release validation failed: {report}")
    pointer = current_pointer_path()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_version": version,
        "release_path": str(path).replace("\\", "/"),
        "promoted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    pointer.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return pointer


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Promote validated swing classifier release")
    parser.add_argument("--version", default=RELEASE_VERSION)
    parser.add_argument("--model", default=f"models/swing_classifier/releases/{RELEASE_VERSION}")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args(argv)
    pointer = promote_release(
        Path(args.model),
        version=args.version,
        skip_validation=args.skip_validation,
    )
    print(f"promoted {args.version} -> {pointer}")


if __name__ == "__main__":
    main()