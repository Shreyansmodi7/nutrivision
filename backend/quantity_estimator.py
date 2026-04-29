"""
Visual quantity / portion estimator.

Estimates the likely portion size (in grams) visible in the image using:
1. Plate/bowl coverage ratio  — what fraction of the dish is food vs empty
2. Depth/brightness gradient  — heaped portions are brighter in the centre
3. Food category priors        — default gram ranges per category

This does NOT require a depth camera or object detection model. It uses
simple image statistics to produce a plausible gram estimate which is then
used to scale the nutritional values from the 100g database baseline.

Accuracy expectation: ±30% vs a kitchen scale — good enough to shift the
reported nutrition from the generic default toward the actual portion.
"""

from __future__ import annotations

import io
from typing import Dict

import numpy as np
from PIL import Image

IMG_SIZE = 224

# ─── Category gram ranges ──────────────────────────────────────────────────
# (min_g, typical_g, max_g) — used to bound estimates per food category
CATEGORY_GRAM_RANGE: Dict[str, tuple] = {
    "salad":         (80,  200, 400),
    "curry":         (150, 250, 500),
    "lentils":       (150, 200, 400),
    "rice_dish":     (150, 280, 500),
    "bread":         (30,  80,  200),
    "fried_snack":   (50,  120, 250),
    "grilled_meat":  (100, 200, 350),
    "grilled_fish":  (100, 180, 300),
    "grilled_paneer":(80,  150, 250),
    "vegetable":     (100, 200, 350),
    "dessert":       (50,  100, 200),
    "soup":          (200, 300, 500),
    "seafood":       (80,  180, 300),
    "sandwich":      (100, 200, 300),
    "pasta":         (150, 280, 450),
    "noodles":       (150, 250, 400),
    "pizza":         (100, 200, 350),
    "wrap":          (100, 180, 300),
    "egg_dish":      (80,  120, 200),
    "dairy":         (100, 150, 250),
    "beverage":      (150, 200, 300),
    "grain":         (150, 200, 350),
    "steamed":       (60,   80, 180),
    "fried_meat":    (100, 180, 300),
    "unknown":       (100, 200, 400),
}


class QuantityEstimator:
    """
    Estimates gram quantity of food visible in an image.

    Pipeline:
    1. Segment food region (bright, saturated, warm centre)
    2. Compute food_coverage = food_pixel_fraction of image
    3. Estimate depth proxy (centre brighter → more heaped / more food)
    4. Map food_coverage → grams using category-specific range
    5. Clamp to [min_g, max_g] for the category
    """

    def estimate(self, image_bytes: bytes, food_category: str, default_serving_g: float) -> Dict:
        """
        Returns a dict with:
          estimated_grams:   float  — our best gram estimate
          coverage_ratio:    float  — fraction of image that is "food"
          depth_factor:      float  — 1.0 = flat, >1.0 = heaped
          confidence:        str    — "low" / "medium" / "high"
          method:            str    — description
        """
        try:
            img = self._load_image(image_bytes)
            coverage = self._food_coverage(img)
            depth    = self._depth_factor(img)
            grams    = self._coverage_to_grams(coverage, depth, food_category, default_serving_g)
            conf     = "high" if 0.20 < coverage < 0.85 else "medium" if coverage > 0.10 else "low"
            return {
                "estimated_grams": grams,
                "coverage_ratio":  round(coverage, 3),
                "depth_factor":    round(depth, 3),
                "confidence":      conf,
                "method":          "visual-portion-estimation",
            }
        except Exception as e:
            print(f"[QUANTITY] Estimation failed: {e}")
            return {
                "estimated_grams": default_serving_g,
                "coverage_ratio":  0.5,
                "depth_factor":    1.0,
                "confidence":      "low",
                "method":          "default-serving-size",
            }

    # ── Private helpers ──────────────────────────────────────────────────────

    def _load_image(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        return np.array(img, dtype=np.float32) / 255.0

    def _food_coverage(self, img: np.ndarray) -> float:
        """
        Estimate fraction of pixels belonging to "food" vs background/dish.
        Food pixels tend to have:
        - Non-trivial saturation  (> 0.10)
        - Not very dark           (> 0.15 value)
        - Centre-biased           (weighted more near centre)
        """
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        maxc  = np.max(img, axis=2)
        minc  = np.min(img, axis=2)
        sat   = np.where(maxc > 0, (maxc - minc) / (maxc + 1e-7), 0.0)
        val   = maxc

        # Pixels that look like food (not plain white plate rim, not black bg)
        food_mask = (sat > 0.08) | ((val > 0.25) & (val < 0.95) & (sat > 0.04))
        # Exclude very white rim/background
        non_white = ~((sat < 0.05) & (val > 0.90))
        food_mask = food_mask & non_white

        # Centre-weight: give inner circle 2x weight
        cy, cx = IMG_SIZE // 2, IMG_SIZE // 2
        ys, xs = np.ogrid[:IMG_SIZE, :IMG_SIZE]
        dist   = np.sqrt((ys - cy)**2 + (xs - cx)**2)
        weight = np.where(dist < IMG_SIZE // 3, 2.0, 1.0)

        weighted_food  = float(np.sum(food_mask.astype(float) * weight))
        weighted_total = float(np.sum(weight))
        return weighted_food / (weighted_total + 1e-7)

    def _depth_factor(self, img: np.ndarray) -> float:
        """
        Estimate how 'heaped' the food is.
        A heaped serving has a noticeably brighter / more saturated centre
        compared to the edges (centre = "top" of the pile).
        Returns a multiplicative factor: 1.0 = flat, 1.4 = large heap.
        """
        cy, cx = IMG_SIZE // 2, IMG_SIZE // 2
        ys, xs = np.ogrid[:IMG_SIZE, :IMG_SIZE]
        inner  = ((ys - cy)**2 + (xs - cx)**2) < (IMG_SIZE // 4)**2
        outer  = ((ys - cy)**2 + (xs - cx)**2) > (IMG_SIZE // 3)**2

        inner_v = float(np.mean(np.max(img, axis=2)[inner]))
        outer_v = float(np.mean(np.max(img, axis=2)[outer]))

        contrast = inner_v - outer_v   # positive = heaped (bright centre)
        # Map contrast [−0.1 .. +0.3] → depth_factor [0.85 .. 1.4]
        factor = 1.0 + contrast * 1.5
        return float(np.clip(factor, 0.7, 1.8))

    def _coverage_to_grams(
        self, coverage: float, depth: float, category: str, default_g: float
    ) -> float:
        """
        Map (coverage, depth) → grams using the category-specific range.

        coverage=0 → min_g, coverage=0.5 → typical_g, coverage=1 → max_g
        depth multiplies the result (heaped = more grams).
        """
        cat_range = CATEGORY_GRAM_RANGE.get(category, CATEGORY_GRAM_RANGE["unknown"])
        lo, mid, hi = cat_range

        # Interpolate: coverage < 0.5 → between lo and mid, coverage > 0.5 → mid to hi
        if coverage <= 0.0:
            base = float(lo)
        elif coverage >= 1.0:
            base = float(hi)
        elif coverage <= 0.5:
            t    = coverage / 0.5          # 0 → 1
            base = lo + t * (mid - lo)
        else:
            t    = (coverage - 0.5) / 0.5  # 0 → 1
            base = mid + t * (hi - mid)

        # Apply depth (heaped = more grams)
        estimated = base * depth

        # Soft-blend with the database default so we don't deviate wildly
        # Weight: 60% visual estimate, 40% database default
        blended = 0.60 * estimated + 0.40 * default_g

        # Clamp to [min_g, max_g]
        return round(float(np.clip(blended, lo, hi)), 1)
