#!/usr/bin/env python3
"""
Evaluate trained models and generate benchmark summary.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--checkpoints-dir", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("backend/research/benchmarks"), type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def load_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_rows_by_paths(rows: List[Dict[str, str]]) -> Tuple[List[str], List[str]]:
    paths = [r["image_path"] for r in rows]
    labels = [r["app_label"] for r in rows]
    return paths, labels


def infer_preprocess_fn(model_name: str):
    name = model_name.lower()
    if "mobilenet" in name:
        return tf.keras.applications.mobilenet_v3.preprocess_input
    return tf.keras.applications.efficientnet.preprocess_input


def build_infer_dataset(paths: List[str], image_size: int, preprocess_fn, batch_size: int):
    ds = tf.data.Dataset.from_tensor_slices(paths)

    def _map(path):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, [image_size, image_size])
        image = tf.cast(image, tf.float32)
        image = preprocess_fn(image)
        return image

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def confusion_and_scores(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    precision_list = []
    recall_list = []
    f1_list = []
    for i in range(num_classes):
        tp = cm[i, i]
        fp = int(np.sum(cm[:, i])) - tp
        fn = int(np.sum(cm[i, :])) - tp
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)

    return cm, {
        "macro_precision": float(np.mean(precision_list)),
        "macro_recall": float(np.mean(recall_list)),
        "macro_f1": float(np.mean(f1_list)),
        "per_class_recall": recall_list,
    }


def evaluate_single_model(
    run_dir: Path,
    paths: List[str],
    true_labels: List[str],
    batch_size: int,
) -> Dict[str, object]:
    summary_path = run_dir / "model_summary.json"
    model_path = run_dir / "model.keras"
    class_names_path = run_dir / "class_names.json"
    if not (summary_path.exists() and model_path.exists() and class_names_path.exists()):
        raise FileNotFoundError(f"Missing model artifacts in {run_dir}")

    with summary_path.open("r", encoding="utf-8") as f:
        run_meta = json.load(f)
    with class_names_path.open("r", encoding="utf-8") as f:
        class_names = json.load(f)
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    y_true = np.array([class_to_idx[label] for label in true_labels], dtype=np.int64)
    model = tf.keras.models.load_model(model_path)
    input_shape = model.input_shape
    image_size = int(input_shape[1]) if input_shape and input_shape[1] else 224
    preprocess_fn = infer_preprocess_fn(run_meta["model_name"])

    ds = build_infer_dataset(paths, image_size, preprocess_fn, batch_size=batch_size)
    probs = model.predict(ds, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    top3 = np.argsort(probs, axis=1)[:, -3:]
    top3_hits = [int(y_true[i] in top3[i]) for i in range(len(y_true))]

    cm, prf = confusion_and_scores(y_true, y_pred, len(class_names))
    top1_acc = float(np.mean(y_true == y_pred))
    top3_acc = float(np.mean(top3_hits))

    per_class_recall = {
        class_names[i]: round(float(prf["per_class_recall"][i]), 4) for i in range(len(class_names))
    }

    metrics = {
        "top1_accuracy": round(top1_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_precision": round(float(prf["macro_precision"]), 4),
        "macro_recall": round(float(prf["macro_recall"]), 4),
        "macro_f1": round(float(prf["macro_f1"]), 4),
        "per_class_recall": per_class_recall,
    }

    return {
        "model_name": run_meta["model_name"],
        "run_dir": str(run_dir.resolve()),
        "metrics": metrics,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
    }


def write_confusion_csv(path: Path, class_names: List[str], cm: List[List[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + class_names)
        for i, row in enumerate(cm):
            writer.writerow([class_names[i]] + row)


def maybe_save_confusion_png(path: Path, class_names: List[str], cm: np.ndarray) -> None:
    try:
        import matplotlib.pyplot as plt

        fig_size = max(8, int(len(class_names) * 0.35))
        fig, ax = plt.subplots(figsize=(fig_size, fig_size))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=90, fontsize=7)
        ax.set_yticklabels(class_names, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)
    except Exception:
        # PNG export is optional when matplotlib is unavailable.
        return


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    test_rows = load_manifest(args.manifest_dir / "test.csv")
    paths, true_labels = load_rows_by_paths(test_rows)

    run_dirs = sorted([p for p in args.checkpoints_dir.iterdir() if p.is_dir()])
    results: List[Dict[str, object]] = []
    for run_dir in run_dirs:
        try:
            result = evaluate_single_model(run_dir, paths, true_labels, batch_size=args.batch_size)
            results.append(result)
        except Exception as exc:
            print(f"[WARN] Skipping {run_dir.name}: {exc}")

    if not results:
        raise RuntimeError("No valid model checkpoints were evaluated.")

    benchmark_models = []
    for result in results:
        model_name = result["model_name"]
        run_slug = Path(result["run_dir"]).name
        metric_path = args.output_dir / f"{run_slug}_metrics.json"
        cm_csv_path = args.output_dir / f"{run_slug}_confusion.csv"
        cm_png_path = args.output_dir / f"{run_slug}_confusion.png"

        with metric_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        write_confusion_csv(cm_csv_path, result["class_names"], result["confusion_matrix"])
        maybe_save_confusion_png(cm_png_path, result["class_names"], np.array(result["confusion_matrix"]))

        benchmark_models.append(
            {
                "model_name": model_name,
                "run_dir": result["run_dir"],
                "metrics": result["metrics"],
                "artifacts": {
                    "metrics_json": str(metric_path.resolve()),
                    "confusion_csv": str(cm_csv_path.resolve()),
                    "confusion_png": str(cm_png_path.resolve()) if cm_png_path.exists() else None,
                },
            }
        )

    best = max(benchmark_models, key=lambda m: m["metrics"]["macro_f1"])
    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "Food-101 subset",
            "split": "70/15/15",
            "num_samples_test": len(paths),
            "num_classes_test": len(set(true_labels)),
        },
        "models": benchmark_models,
        "selected_model": best,
    }

    summary_path = args.output_dir / "latest_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
