#!/usr/bin/env python3
"""
Prepare reproducible 70/15/15 train/val/test manifests from a Food-101 style folder.

Expected dataset structure:
  <dataset_root>/images/<class_name>/*.jpg
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--mapping-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-samples-per-class", type=int, default=25)
    return parser.parse_args()


def load_mapping(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    mapping = data.get("mapping", {})
    if not mapping:
        raise ValueError("Mapping JSON does not contain a non-empty 'mapping' object.")
    return {str(k): str(v) for k, v in mapping.items()}


def gather_records(dataset_root: Path, mapping: Dict[str, str]) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    image_root = dataset_root / "images"
    if not image_root.exists():
        raise FileNotFoundError(f"Missing directory: {image_root}")

    records: List[Dict[str, str]] = []
    found_by_dataset_label: Dict[str, int] = {}

    for dataset_label, app_label in mapping.items():
        class_dir = image_root / dataset_label
        if not class_dir.exists():
            found_by_dataset_label[dataset_label] = 0
            continue

        images = sorted([p for p in class_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
        found_by_dataset_label[dataset_label] = len(images)
        for img in images:
            records.append(
                {
                    "image_path": str(img.resolve()),
                    "dataset_label": dataset_label,
                    "app_label": app_label,
                }
            )

    return records, found_by_dataset_label


def stratified_split(
    records: List[Dict[str, str]],
    seed: int,
    min_samples_per_class: int,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]], Dict[str, int]]:
    by_label: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in records:
        by_label[row["app_label"]].append(row)

    rng = random.Random(seed)
    train, val, test = [], [], []
    dropped: Dict[str, int] = {}

    for app_label, items in sorted(by_label.items()):
        if len(items) < min_samples_per_class:
            dropped[app_label] = len(items)
            continue

        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))
        n_test = n - n_train - n_val

        if n_val < 1:
            n_val = 1
            n_train = max(1, n_train - 1)
            n_test = n - n_train - n_val
        if n_test < 1:
            n_test = 1
            n_train = max(1, n_train - 1)

        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val : n_train + n_val + n_test])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test, dropped


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "dataset_label", "app_label"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    mapping = load_mapping(args.mapping_json)
    records, found_by_dataset_label = gather_records(args.dataset_root, mapping)

    train, val, test, dropped = stratified_split(
        records=records,
        seed=args.seed,
        min_samples_per_class=args.min_samples_per_class,
    )

    output_dir = args.output_dir
    write_csv(output_dir / "train.csv", train)
    write_csv(output_dir / "val.csv", val)
    write_csv(output_dir / "test.csv", test)

    mapped_labels = len(mapping)
    labels_with_data = sum(1 for _, count in found_by_dataset_label.items() if count > 0)
    coverage = round((labels_with_data / max(mapped_labels, 1)) * 100, 2)

    summary = {
        "seed": args.seed,
        "mapping_labels": mapped_labels,
        "mapping_coverage_pct": coverage,
        "dataset_labels_with_files": labels_with_data,
        "records_total": len(records),
        "train_count": len(train),
        "val_count": len(val),
        "test_count": len(test),
        "dropped_classes_due_to_min_samples": dropped,
        "split_ratio": "70/15/15",
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
