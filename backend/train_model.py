#!/usr/bin/env python3
"""
NutriVision CNN Training Script
================================
Train a multi-task CNN on Food-101 dataset:
  - Classification head: predict food category (35 classes)
  - Regression head: estimate oil content (0-1 scale)

Architecture:
  MobileNetV2 (pre-trained backbone)
  → GlobalAveragePooling2D
  → Classification: Dense(256) → Dense(35, softmax)
  → Regression:     Dense(128) → Dense(1, sigmoid)

Usage:
  cd backend
  source venv/bin/activate
  python train_model.py
"""

import json
import os
import sys
import time

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress TF info logs

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

# ─── Paths ───────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(PROJECT_DIR, "artifacts")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "best_model.keras")
CLASS_NAMES_PATH = os.path.join(ARTIFACT_DIR, "class_names.json")
HISTORY_PATH = os.path.join(ARTIFACT_DIR, "training_history.json")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# ─── Config ──────────────────────────────────────────────────────────
IMG_SIZE = 224
BATCH_SIZE = 32
PHASE1_EPOCHS = 10   # Frozen backbone
PHASE2_EPOCHS = 15   # Fine-tune top layers
LEARNING_RATE_1 = 1e-3
LEARNING_RATE_2 = 1e-4
SEED = 42

# ─── Food-101 → Our Database Mapping ────────────────────────────────
# Maps Food-101 class names to (our_db_name, oil_score_0_to_1)
# Oil scores: very_low=0.1, low=0.25, medium=0.5, high=0.75, very_high=0.95
FOOD101_CLASS_MAP = {
    # Oil-heavy foods (very_high = 0.95)
    "samosa":           ("Samosa",             0.95),
    "french_fries":     ("French Fries",       0.95),
    "spring_rolls":     ("Spring Roll",        0.95),
    "chicken_wings":    ("Chicken Wings",      0.95),
    "onion_rings":      ("Vada",               0.95),
    "fish_and_chips":   ("Fried Chicken",      0.95),
    "donuts":           ("Gulab Jamun",         0.95),
    "fried_calamari":   ("Fried Chicken",      0.95),
    "falafel":          ("Samosa",             0.95),
    "churros":          ("Gulab Jamun",         0.95),
    "dumplings":        ("Samosa",             0.85),

    # High oil (0.75)
    "chicken_curry":    ("Butter Chicken",     0.75),
    "hamburger":        ("Burger",             0.75),
    "hot_dog":          ("Hot Dog",            0.75),
    "lasagna":          ("Pasta Alfredo",      0.75),
    "nachos":           ("Tacos",              0.70),

    # Medium oil (0.5)
    "pizza":            ("Pizza",              0.50),
    "fried_rice":       ("Fried Rice",         0.50),
    "spaghetti_bolognese": ("Spaghetti Bolognese", 0.50),
    "pad_thai":         ("Pad Thai",           0.50),
    "pancakes":         ("Pancakes",           0.50),
    "omelette":         ("Omelette",           0.50),
    "steak":            ("Steak",              0.50),
    "tacos":            ("Tacos",              0.50),
    "waffles":          ("Waffles",            0.50),
    "cheesecake":       ("Cheesecake",         0.50),
    "chocolate_cake":   ("Chocolate Cake",     0.50),
    "ramen":            ("Pad Thai",           0.45),

    # Low oil (0.25)
    "caesar_salad":     ("Caesar Salad",       0.25),
    "grilled_salmon":   ("Grilled Salmon",     0.25),
    "ice_cream":        ("Ice Cream",          0.20),
    "club_sandwich":    ("Sandwich",           0.25),
    "greek_salad":      ("Caesar Salad",       0.20),

    # Very low oil (0.1)
    "sushi":            ("Sushi",              0.10),
    "frozen_yogurt":    ("Yogurt",             0.05),
}

SELECTED_CLASSES = sorted(FOOD101_CLASS_MAP.keys())
NUM_CLASSES = len(SELECTED_CLASSES)
CLASS_TO_IDX = {cls: i for i, cls in enumerate(SELECTED_CLASSES)}
OIL_SCORES = np.array([FOOD101_CLASS_MAP[cls][1] for cls in SELECTED_CLASSES], dtype=np.float32)


def print_header(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}\n")


# ─── Dataset Loading ─────────────────────────────────────────────────
def load_food101_filtered():
    """Download Food-101 and filter to our 35 selected classes."""
    print_header("Step 1: Loading Food-101 Dataset")

    try:
        import tensorflow_datasets as tfds
    except ImportError:
        print("ERROR: tensorflow-datasets not installed.")
        print("Run: pip install tensorflow-datasets")
        sys.exit(1)

    print(f"Selected {NUM_CLASSES} classes: {SELECTED_CLASSES[:5]}... (and {NUM_CLASSES-5} more)")
    print("Downloading Food-101 (this may take a few minutes on first run)...")

    # Load the full Food-101 dataset
    ds_train_full, ds_test_full = tfds.load(
        "food101",
        split=["train", "validation"],
        as_supervised=True,
        shuffle_files=True,
    )

    # Get the class name mapping from tfds
    info = tfds.builder("food101").info
    food101_label_names = info.features["label"].names
    print(f"Total Food-101 classes: {len(food101_label_names)}")

    # Build a set of label indices we want to keep
    keep_indices = set()
    food101_idx_to_our_idx = {}
    for food101_name in SELECTED_CLASSES:
        if food101_name in food101_label_names:
            f101_idx = food101_label_names.index(food101_name)
            our_idx = CLASS_TO_IDX[food101_name]
            keep_indices.add(f101_idx)
            food101_idx_to_our_idx[f101_idx] = our_idx
        else:
            print(f"  WARNING: '{food101_name}' not found in Food-101 dataset")

    print(f"Matched {len(keep_indices)}/{NUM_CLASSES} classes in Food-101")

    # Filter and remap labels
    def filter_and_remap(image, label):
        """Preprocess image and remap Food-101 label to our class index."""
        image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    def is_selected(image, label):
        """Filter to only our selected classes."""
        return tf.reduce_any(tf.equal(label, list(keep_indices)))

    # Create a lookup table for label remapping
    keys = tf.constant(list(food101_idx_to_our_idx.keys()), dtype=tf.int64)
    values = tf.constant(list(food101_idx_to_our_idx.values()), dtype=tf.int64)
    default_val = tf.constant(-1, dtype=tf.int64)
    table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(keys, values), default_val
    )

    def remap_label(image, label):
        new_label = table.lookup(label)
        # Also compute oil score for regression
        oil_score = tf.gather(OIL_SCORES, tf.cast(new_label, tf.int32))
        return image, {"classification": new_label, "regression": oil_score}

    # Process train set
    ds_train = (
        ds_train_full
        .filter(is_selected)
        .map(filter_and_remap, num_parallel_calls=tf.data.AUTOTUNE)
        .map(remap_label, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(5000, seed=SEED)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Process test set
    ds_test = (
        ds_test_full
        .filter(is_selected)
        .map(filter_and_remap, num_parallel_calls=tf.data.AUTOTUNE)
        .map(remap_label, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Count samples
    train_count = sum(1 for _ in ds_train_full.filter(is_selected))
    test_count = sum(1 for _ in ds_test_full.filter(is_selected))
    print(f"Training samples: {train_count}")
    print(f"Test samples:     {test_count}")

    return ds_train, ds_test, train_count, test_count


# ─── Model Building ─────────────────────────────────────────────────
def build_model(num_classes, freeze_backbone=True):
    """
    Build multi-task CNN with MobileNetV2 backbone.

    Classification head: softmax over N food classes
    Regression head: sigmoid output for oil content (0-1)
    """
    print_header("Step 2: Building Multi-Task CNN")

    # MobileNetV2 backbone (pre-trained on ImageNet)
    backbone = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )

    if freeze_backbone:
        backbone.trainable = False
        print(f"Backbone: MobileNetV2 (FROZEN, {backbone.count_params():,} params)")
    else:
        # Unfreeze last 30 layers for fine-tuning
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        trainable = sum(1 for l in backbone.layers if l.trainable)
        print(f"Backbone: MobileNetV2 ({trainable} layers unfrozen)")

    # Shared feature extraction
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_image")
    # Apply MobileNetV2 preprocessing: scale pixels to [-1, 1]
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs * 255.0)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    # ── Classification Head ──
    cls_x = layers.Dense(256, activation="relu", name="cls_dense1")(x)
    cls_x = layers.BatchNormalization(name="cls_bn")(cls_x)
    cls_x = layers.Dropout(0.3, name="cls_dropout")(cls_x)
    cls_output = layers.Dense(num_classes, activation="softmax", name="classification")(cls_x)

    # ── Regression Head (oil content) ──
    reg_x = layers.Dense(128, activation="relu", name="reg_dense1")(x)
    reg_x = layers.BatchNormalization(name="reg_bn")(reg_x)
    reg_x = layers.Dropout(0.2, name="reg_dropout")(reg_x)
    reg_output = layers.Dense(1, activation="sigmoid", name="regression")(reg_x)

    model = Model(inputs=inputs, outputs=[cls_output, reg_output])

    print(f"\n  CNN Architecture:")
    print(f"  Input:           {IMG_SIZE}×{IMG_SIZE}×3")
    print(f"  Backbone:        MobileNetV2 ({backbone.count_params():,} params)")
    print(f"  Classification:  Dense(256) → BN → Dropout(0.3) → Dense({num_classes}, softmax)")
    print(f"  Regression:      Dense(128) → BN → Dropout(0.2) → Dense(1, sigmoid)")
    print(f"  Total params:    {model.count_params():,}")
    print(f"  Trainable:       {sum(tf.keras.backend.count_params(w) for w in model.trainable_weights):,}")

    return model, backbone


def compile_model(model, learning_rate):
    """Compile model with multi-task losses."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "classification": "sparse_categorical_crossentropy",
            "regression": "mse",
        },
        loss_weights={
            "classification": 1.0,   # Primary task
            "regression": 0.3,       # Secondary task
        },
        metrics={
            "classification": ["accuracy"],
            "regression": ["mae"],
        },
    )
    return model


# ─── Training ────────────────────────────────────────────────────────
def train():
    """Full training pipeline."""
    start_time = time.time()

    # Load dataset
    ds_train, ds_test, train_count, test_count = load_food101_filtered()

    # ── Phase 1: Train custom heads (frozen backbone) ──
    print_header("Step 3: Phase 1 – Train Classification + Regression Heads")
    print(f"  Epochs:        {PHASE1_EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE_1}")
    print(f"  Backbone:      FROZEN")

    model, backbone = build_model(NUM_CLASSES, freeze_backbone=True)
    model = compile_model(model, LEARNING_RATE_1)

    callbacks_phase1 = [
        EarlyStopping(
            monitor="val_classification_accuracy",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_classification_accuracy",
            factor=0.5,
            patience=2,
            verbose=1,
        ),
    ]

    history1 = model.fit(
        ds_train,
        validation_data=ds_test,
        epochs=PHASE1_EPOCHS,
        callbacks=callbacks_phase1,
        verbose=1,
    )

    phase1_acc = max(history1.history.get("val_classification_accuracy", [0]))
    phase1_mae = min(history1.history.get("val_regression_mae", [1]))
    print(f"\n  Phase 1 Results:")
    print(f"  Best val accuracy:  {phase1_acc:.4f} ({phase1_acc*100:.1f}%)")
    print(f"  Best val oil MAE:   {phase1_mae:.4f}")

    # ── Phase 2: Fine-tune top CNN layers ──
    print_header("Step 4: Phase 2 – Fine-Tune Top CNN Layers")
    print(f"  Epochs:        {PHASE2_EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE_2}")
    print(f"  Backbone:      Top 30 layers UNFROZEN")

    # Unfreeze top 30 layers of backbone
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False

    trainable_count = sum(
        tf.keras.backend.count_params(w) for w in model.trainable_weights
    )
    print(f"  Trainable params:  {trainable_count:,}")

    model = compile_model(model, LEARNING_RATE_2)

    callbacks_phase2 = [
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_classification_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_classification_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_classification_accuracy",
            factor=0.5,
            patience=2,
            verbose=1,
        ),
    ]

    history2 = model.fit(
        ds_train,
        validation_data=ds_test,
        epochs=PHASE2_EPOCHS,
        callbacks=callbacks_phase2,
        verbose=1,
    )

    # ── Results ──
    print_header("Step 5: Final Evaluation")

    final_results = model.evaluate(ds_test, verbose=1, return_dict=True)

    final_acc = final_results.get("classification_accuracy", 0)
    final_mae = final_results.get("regression_mae", 0)
    final_loss = final_results.get("loss", 0)

    print(f"\n  ┌──────────────────────────────────────┐")
    print(f"  │  CLASSIFICATION (Food Identification) │")
    print(f"  │  Accuracy: {final_acc*100:.1f}%                     │")
    print(f"  ├──────────────────────────────────────┤")
    print(f"  │  REGRESSION (Oil Content Estimation)  │")
    print(f"  │  MAE:      {final_mae:.4f} (on 0-1 scale)      │")
    print(f"  ├──────────────────────────────────────┤")
    print(f"  │  Combined Loss: {final_loss:.4f}                │")
    print(f"  └──────────────────────────────────────┘")

    # ── Save artifacts ──
    print_header("Step 6: Saving Model Artifacts")

    # Save class names mapping
    class_info = {
        "class_names": SELECTED_CLASSES,
        "class_to_db": {cls: FOOD101_CLASS_MAP[cls][0] for cls in SELECTED_CLASSES},
        "oil_scores": {cls: FOOD101_CLASS_MAP[cls][1] for cls in SELECTED_CLASSES},
        "num_classes": NUM_CLASSES,
    }

    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(class_info, f, indent=2)
    print(f"  Saved: {CLASS_NAMES_PATH}")

    # Save model (if not already saved by checkpoint callback)
    if not os.path.exists(MODEL_PATH):
        model.save(MODEL_PATH)
    print(f"  Saved: {MODEL_PATH}")

    # Save training history
    history_data = {
        "phase1": {k: [float(v) for v in vals] for k, vals in history1.history.items()},
        "phase2": {k: [float(v) for v in vals] for k, vals in history2.history.items()},
        "final_metrics": {
            "classification_accuracy": float(final_acc),
            "regression_mae": float(final_mae),
            "total_loss": float(final_loss),
        },
        "config": {
            "num_classes": NUM_CLASSES,
            "img_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "phase1_epochs": PHASE1_EPOCHS,
            "phase2_epochs": PHASE2_EPOCHS,
            "selected_classes": SELECTED_CLASSES,
        },
        "comparison": {
            "classification": {
                "task": "Predict food category (1 of 35)",
                "metric": "accuracy",
                "value": f"{final_acc*100:.1f}%",
                "verdict": "PRIMARY — drives food identification accuracy",
            },
            "regression": {
                "task": "Predict oil content (0-1 continuous)",
                "metric": "MAE",
                "value": f"{final_mae:.4f}",
                "verdict": "SECONDARY — oil estimation enhancer from visual cues",
            },
            "recommendation": (
                "Classification is the primary approach for food identification. "
                "Regression provides supplementary oil estimation capability. "
                "Both run simultaneously via multi-task learning."
            ),
        },
    }

    with open(HISTORY_PATH, "w") as f:
        json.dump(history_data, f, indent=2)
    print(f"  Saved: {HISTORY_PATH}")

    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    print_header("Training Complete!")
    print(f"  Time:     {minutes}m {seconds}s")
    print(f"  Accuracy: {final_acc*100:.1f}%")
    print(f"  Oil MAE:  {final_mae:.4f}")
    print(f"  Model:    {MODEL_PATH}")
    print(f"\n  The trained model will be auto-loaded by the API server.")
    print(f"  Just restart the backend: python app.py\n")


if __name__ == "__main__":
    train()
