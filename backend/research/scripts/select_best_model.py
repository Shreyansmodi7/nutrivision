#!/usr/bin/env python3
"""
Copy selected best model artifacts into backend/artifacts for production inference.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-summary", default=Path("backend/research/benchmarks/latest_summary.json"), type=Path)
    parser.add_argument("--artifacts-dir", default=Path("backend/artifacts"), type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    with args.benchmark_summary.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    selected = summary.get("selected_model")
    if not selected:
        raise ValueError("No selected_model found in benchmark summary.")

    run_dir = Path(selected["run_dir"])
    src_model = run_dir / "model.keras"
    src_classes = run_dir / "class_names.json"
    if not src_model.exists() or not src_classes.exists():
        raise FileNotFoundError(f"Missing model artifacts in {run_dir}")

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    dst_model = args.artifacts_dir / "best_model.keras"
    dst_classes = args.artifacts_dir / "class_names.json"
    dst_meta = args.artifacts_dir / "model_metadata.json"

    shutil.copy2(src_model, dst_model)
    shutil.copy2(src_classes, dst_classes)

    metadata = {
        "selected_at": datetime.now(timezone.utc).isoformat(),
        "source_run_dir": str(run_dir.resolve()),
        "model_name": selected["model_name"],
        "metrics": selected["metrics"],
    }
    with dst_meta.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(json.dumps({"status": "ok", "artifacts_dir": str(args.artifacts_dir.resolve()), "metadata": metadata}, indent=2))


if __name__ == "__main__":
    main()
