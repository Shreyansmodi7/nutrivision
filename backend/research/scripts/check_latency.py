#!/usr/bin/env python3
"""
Measure API inference latency and report p95 for local laptop demo.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import requests


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://localhost:5000/api/analyze")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=15)
    return parser.parse_args()


def call_once(api_url: str, image_path: Path) -> float:
    start = time.perf_counter()
    with image_path.open("rb") as f:
        res = requests.post(api_url, files={"image": (image_path.name, f, "image/jpeg")}, timeout=60)
    res.raise_for_status()
    return (time.perf_counter() - start) * 1000.0


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((len(ordered) - 1) * p))
    return ordered[idx]


def main():
    args = parse_args()
    latencies = [call_once(args.api_url, args.image) for _ in range(args.runs)]
    p95 = percentile(latencies, 0.95)
    summary = {
        "runs": args.runs,
        "mean_ms": round(statistics.mean(latencies), 2),
        "median_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(p95, 2),
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2),
    }
    print(summary)


if __name__ == "__main__":
    main()
