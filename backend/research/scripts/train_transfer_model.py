#!/usr/bin/env python3
"""
Train transfer-learning model on prepared manifests.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--model-name", choices=["mobilenet_v3_small", "efficientnet_b0"], required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=Path("backend/artifacts/checkpoints"), type=Path)
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_manifest(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_label_map(rows: List[Dict[str, str]]) -> Dict[str, int]:
    classes = sorted({r["app_label"] for r in rows})
    return {name: i for i, name in enumerate(classes)}


def read_and_preprocess(path: tf.Tensor, size: int, preprocess_fn):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, [size, size])
    image = tf.cast(image, tf.float32)
    image = preprocess_fn(image)
    return image


def build_dataset(
    rows: List[Dict[str, str]],
    label_map: Dict[str, int],
    image_size: int,
    preprocess_fn,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tf.data.Dataset:
    paths = [r["image_path"] for r in rows]
    labels = [label_map[r["app_label"]] for r in rows]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def _mapper(path, label):
        image = read_and_preprocess(path, image_size, preprocess_fn)
        label_oh = tf.one_hot(label, depth=len(label_map))
        return image, label_oh

    ds = ds.map(_mapper, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def get_backbone(model_name: str, image_size: int):
    if model_name == "mobilenet_v3_small":
        preprocess_fn = tf.keras.applications.mobilenet_v3.preprocess_input
        base = tf.keras.applications.MobileNetV3Small(
            input_shape=(image_size, image_size, 3),
            include_top=False,
            weights="imagenet",
        )
        return base, preprocess_fn

    preprocess_fn = tf.keras.applications.efficientnet.preprocess_input
    base = tf.keras.applications.EfficientNetB0(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    return base, preprocess_fn


def build_model(model_name: str, image_size: int, num_classes: int, learning_rate: float):
    base, preprocess_fn = get_backbone(model_name, image_size)
    base.trainable = False

    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name=f"{model_name}_transfer")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy")],
    )
    return model, base, preprocess_fn


def fine_tune(model: tf.keras.Model, base: tf.keras.Model, learning_rate: float):
    base.trainable = True
    freeze_until = int(len(base.layers) * 0.8)
    for layer in base.layers[:freeze_until]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate * 0.2),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy")],
    )
    return model


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_rows = load_manifest(args.manifest_dir / "train.csv")
    val_rows = load_manifest(args.manifest_dir / "val.csv")
    test_rows = load_manifest(args.manifest_dir / "test.csv")
    if not train_rows or not val_rows or not test_rows:
        raise ValueError("Manifest files are empty. Run dataset preparation first.")

    label_map = make_label_map(train_rows + val_rows + test_rows)
    class_names = [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]

    model, base, preprocess_fn = build_model(
        model_name=args.model_name,
        image_size=args.image_size,
        num_classes=len(class_names),
        learning_rate=args.learning_rate,
    )

    train_ds = build_dataset(
        train_rows,
        label_map,
        args.image_size,
        preprocess_fn,
        args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    val_ds = build_dataset(
        val_rows,
        label_map,
        args.image_size,
        preprocess_fn,
        args.batch_size,
        shuffle=False,
        seed=args.seed,
    )
    test_ds = build_dataset(
        test_rows,
        label_map,
        args.image_size,
        preprocess_fn,
        args.batch_size,
        shuffle=False,
        seed=args.seed,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / f"{args.model_name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    head_epochs = max(3, int(args.epochs * 0.6))
    ft_epochs = max(2, args.epochs - head_epochs)

    history_head = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, callbacks=callbacks, verbose=1)
    model = fine_tune(model, base, args.learning_rate)
    history_ft = model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs, callbacks=callbacks, verbose=1)

    test_metrics = model.evaluate(test_ds, verbose=0)
    metric_names = model.metrics_names
    test_result = {metric_names[i]: float(test_metrics[i]) for i in range(len(metric_names))}

    model_path = run_dir / "model.keras"
    class_names_path = run_dir / "class_names.json"
    history_path = run_dir / "history.json"
    summary_path = run_dir / "model_summary.json"

    model.save(model_path)
    with class_names_path.open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    history_out = {"head": history_head.history, "fine_tune": history_ft.history}
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history_out, f, indent=2)

    summary = {
        "run_dir": str(run_dir.resolve()),
        "model_name": args.model_name,
        "num_classes": len(class_names),
        "class_names": class_names,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "test_metrics": test_result,
        "artifacts": {
            "model_path": str(model_path.resolve()),
            "class_names_path": str(class_names_path.resolve()),
            "history_path": str(history_path.resolve()),
        },
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
