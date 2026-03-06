"""
Benchmark summary utilities.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Dict

from config import BENCHMARK_LATEST_PATH


def get_latest_benchmark_summary() -> Dict[str, object]:
    if not os.path.exists(BENCHMARK_LATEST_PATH):
        return {
            "available": False,
            "message": "No benchmark summary found yet. Run research/scripts/evaluate_benchmark.py first.",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    try:
        with open(BENCHMARK_LATEST_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["available"] = True
        return data
    except Exception as exc:
        return {
            "available": False,
            "message": f"Failed to load benchmark summary: {exc}",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
