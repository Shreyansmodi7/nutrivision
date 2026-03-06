"""
Oil estimation service.
"""

from __future__ import annotations

import io
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from config import OIL_UNCERTAINTY_BANDS


class OilEstimator:
    COOKING_METHOD_OIL = {
        "deep_fried": 0.9,
        "pan_fried": 0.65,
        "stir_fried": 0.55,
        "fried": 0.7,
        "sauteed": 0.5,
        "tempered": 0.4,
        "grilled": 0.25,
        "baked": 0.3,
        "tandoor": 0.2,
        "cooked": 0.35,
        "steamed": 0.05,
        "raw": 0.0,
        "frozen": 0.1,
        "dry_cooked": 0.05,
    }

    OIL_LEVELS = {
        "very_low": {"range": (0, 2), "label": "Very Low", "color": "#22c55e"},
        "low": {"range": (2, 5), "label": "Low", "color": "#84cc16"},
        "medium": {"range": (5, 10), "label": "Moderate", "color": "#eab308"},
        "high": {"range": (10, 18), "label": "High", "color": "#f97316"},
        "very_high": {"range": (18, 30), "label": "Very High", "color": "#ef4444"},
    }

    EXPECTED_VISUAL_BY_PRIOR = {
        "very_low": 0.20,
        "low": 0.35,
        "medium": 0.50,
        "high": 0.65,
        "very_high": 0.78,
    }

    def analyze_image_for_oil(self, image_bytes: bytes) -> Dict[str, float]:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
        img_array = np.array(img, dtype=np.float32) / 255.0
        r, g, b = img_array[:, :, 0], img_array[:, :, 1], img_array[:, :, 2]

        brightness = float(np.mean(img_array))
        warmth = float(np.mean(r) - np.mean(b))
        highlight_ratio = float(np.mean(img_array > 0.8))
        oil_color_ratio = float(np.mean((r > 0.5) & (g > 0.3) & (b < 0.4)))
        texture_var = float(np.var(img_array))

        visual_oil_score = (
            max(0.0, warmth + 0.2) * 0.28
            + highlight_ratio * 0.25
            + oil_color_ratio * 0.32
            + (1 - min(texture_var * 5, 1)) * 0.15
        )
        visual_oil_score = max(0.0, min(1.0, visual_oil_score))

        return {
            "visual_oil_score": round(visual_oil_score, 3),
            "brightness": round(brightness, 3),
            "warmth": round(warmth, 3),
            "highlight_ratio": round(highlight_ratio, 3),
            "oil_color_ratio": round(oil_color_ratio, 3),
            "texture_variance": round(texture_var, 5),
        }

    def _uncertainty_from_consistency(self, visual_score: float, prior_key: str) -> Tuple[str, Dict[str, object], float]:
        expected = self.EXPECTED_VISUAL_BY_PRIOR.get(prior_key, 0.50)
        consistency = max(0.0, 1.0 - abs(visual_score - expected) / 0.8)
        consistency = round(consistency, 3)

        for key, band in OIL_UNCERTAINTY_BANDS.items():
            lo, hi = band["range"]
            if lo <= consistency <= hi:
                return key, band, consistency

        return "medium", OIL_UNCERTAINTY_BANDS["medium"], consistency

    def estimate_oil_content(self, image_bytes: bytes, food_data: Dict[str, object]) -> Dict[str, object]:
        image_analysis = self.analyze_image_for_oil(image_bytes)
        visual_score = image_analysis["visual_oil_score"]

        db_oil_level = str(food_data.get("oil_content_estimate", "medium"))
        cooking_method = str(food_data.get("cooking_method", "cooked"))
        fat_per_100g = float(food_data.get("fat_g", 5.0))
        serving_size = float(food_data.get("serving_size_g", 200))

        cooking_multiplier = self.COOKING_METHOD_OIL.get(cooking_method, 0.3)
        estimated_oil_g = fat_per_100g * (serving_size / 100) * cooking_multiplier
        visual_adjustment = 1.0 + (visual_score - 0.5) * 0.45
        estimated_oil_g = max(0.0, round(estimated_oil_g * visual_adjustment, 1))

        oil_level_info = self.OIL_LEVELS.get(db_oil_level, self.OIL_LEVELS["medium"])
        total_calories = float(food_data.get("calories_per_100g", 100.0)) * (serving_size / 100)
        oil_calories = estimated_oil_g * 9
        oil_calorie_pct = round((oil_calories / max(total_calories, 1.0)) * 100, 1)

        uncertainty_key, uncertainty_band, consistency = self._uncertainty_from_consistency(
            visual_score=visual_score,
            prior_key=db_oil_level,
        )

        return {
            "estimated_oil_grams": estimated_oil_g,
            "oil_level": oil_level_info["label"],
            "oil_level_key": db_oil_level,
            "oil_level_color": oil_level_info["color"],
            "oil_calorie_percentage": oil_calorie_pct,
            "cooking_method": cooking_method,
            "cooking_oil_factor": round(cooking_multiplier * 100, 1),
            "image_analysis": image_analysis,
            "uncertainty_key": uncertainty_key,
            "uncertainty_label": uncertainty_band["label"],
            "uncertainty_color": uncertainty_band["color"],
            "uncertainty_score": consistency,
            "contributing_signals": {
                "visual_oil_score": image_analysis["visual_oil_score"],
                "oil_prior_level": db_oil_level,
                "cooking_multiplier": round(cooking_multiplier, 3),
                "signal_consistency": consistency,
            },
            "analysis_method": "Hybrid (visual cues + cooking prior + fat profile)",
        }
