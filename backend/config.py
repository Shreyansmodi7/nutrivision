"""
NutriVision configuration and deterministic runtime helpers.
"""

from __future__ import annotations

import os
import random
from typing import Dict

import numpy as np

PROJECT_ROOT = os.path.dirname(__file__)
ARTIFACT_DIR = os.path.join(PROJECT_ROOT, "artifacts")
RESEARCH_DIR = os.path.join(PROJECT_ROOT, "research")
BENCHMARK_DIR = os.path.join(RESEARCH_DIR, "benchmarks")
BENCHMARK_LATEST_PATH = os.path.join(BENCHMARK_DIR, "latest_summary.json")

API_VERSION = "2.0.0"
SEED = 42
INFERENCE_IMAGE_SIZE = 224
LOW_CONFIDENCE_THRESHOLD = 45.0

MODEL_VERSION = os.getenv("NUTRIVISION_MODEL_VERSION", "baseline-no-trained-checkpoint")
ESTIMATION_VERSION = "hybrid-v1.0.0"

DISCLAIMER = (
    "Research estimation tool. Nutrition, calorie, and oil outputs are model-based "
    "estimates and may vary from laboratory measurements. Not medical advice."
)

HEALTH_RULES: Dict[str, float] = {
    "calorie_low": 150,
    "calorie_high": 400,
    "fat_pct_low": 20,
    "fat_pct_high": 40,
    "protein_min": 10,
    "fiber_min": 3,
    "oil_high_threshold": 10,
}

DAILY_VALUES: Dict[str, float] = {
    "calories": 2000,
    "protein_g": 50,
    "carbs_g": 300,
    "fat_g": 65,
    "fiber_g": 25,
}

OIL_UNCERTAINTY_BANDS = {
    "low": {"label": "Low uncertainty", "range": (0.75, 1.0), "color": "#22c55e"},
    "medium": {"label": "Medium uncertainty", "range": (0.45, 0.75), "color": "#eab308"},
    "high": {"label": "High uncertainty", "range": (0.0, 0.45), "color": "#ef4444"},
}


def set_global_determinism(seed: int = SEED) -> None:
    """Ensure deterministic pseudo-random behavior across modules."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # Lazy import keeps startup responsive.

        tf.random.set_seed(seed)
    except Exception:
        # TensorFlow may be unavailable in lightweight test environments.
        pass


def ensure_runtime_dirs() -> None:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(RESEARCH_DIR, exist_ok=True)
    os.makedirs(BENCHMARK_DIR, exist_ok=True)
