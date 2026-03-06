#!/usr/bin/env python3
"""
Run regression checks on a golden image set against /api/analyze.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import requests


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=Path("backend/research/golden_set/manifest.csv"), type=Path)
    parser.add_argument("--api-url", default="http://localhost:5000/api/analyze")
    parser.add_argument("--output", default=Path("backend/research/benchmarks/golden_regression.json"), type=Path)
    return parser.parse_args()


def load_manifest(path: Path) -> List[Dict[str, str]]:
    rows = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(line for line in f if not line.lstrip().startswith("#")):
            rows.append(row)
    return rows


def analyze_image(api_url: str, image_path: Path) -> Dict[str, object]:
    with image_path.open("rb") as f:
        files = {"image": (image_path.name, f, "image/jpeg")}
        res = requests.post(api_url, files=files, timeout=30)
    res.raise_for_status()
    return res.json()


def main():
    args = parse_args()
    rows = load_manifest(args.manifest)
    results = []

    pass_count = 0
    for row in rows:
        image_path = Path(row["image_path"])
        expected_food = row["expected_food_name"]
        expected_calories = row.get("expected_calories", "").strip()
        expected_oil_grams = row.get("expected_oil_grams", "").strip()
        max_cal_delta = float(row.get("max_calorie_delta", 120) or 120)
        max_oil_delta = float(row.get("max_oil_delta", 6) or 6)

        payload = analyze_image(args.api_url, image_path)
        pred = payload["prediction"]["food_name"]
        calories = float(payload["nutrition"]["calories"])
        oil = float(payload["oil_analysis"]["estimated_oil_grams"])

        expected_cal = float(expected_calories) if expected_calories else None
        expected_oil = float(expected_oil_grams) if expected_oil_grams else None
        cal_delta = abs(calories - expected_cal) if expected_cal is not None else None
        oil_delta = abs(oil - expected_oil) if expected_oil is not None else None

        ok = pred == expected_food
        if cal_delta is not None:
            ok = ok and (cal_delta <= max_cal_delta)
        if oil_delta is not None:
            ok = ok and (oil_delta <= max_oil_delta)
        pass_count += int(ok)

        results.append(
            {
                "image_path": str(image_path),
                "expected_food_name": expected_food,
                "predicted_food_name": pred,
                "calorie_delta": round(cal_delta, 3) if cal_delta is not None else None,
                "oil_delta": round(oil_delta, 3) if oil_delta is not None else None,
                "status": "pass" if ok else "fail",
            }
        )

    summary = {
        "total_cases": len(results),
        "passed": pass_count,
        "failed": len(results) - pass_count,
        "pass_rate": round((pass_count / max(len(results), 1)) * 100, 2),
        "results": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
