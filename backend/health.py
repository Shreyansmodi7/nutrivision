"""
Health classification service — category-aware.

Key design decisions:
- Raw salads / fruits / vegetables get a +2.5 wholefood bonus
- Fat% threshold relaxed to 65% for salads/fruits (dressing fat = MUFA, healthy)
- Calorie ceiling relaxed to 600 for salads (462 kcal meal salad is healthy)
- This correctly classifies Caesar Salad, Fruit Salad, Grilled Vegetables
  as Healthy while keeping fried/heavy items Unhealthy.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from config import HEALTH_RULES


# Categories that deserve a wholefood bonus (fresh, minimally processed)
WHOLEFOOD_CATEGORIES    = {"salad", "fruit", "vegetable", "greens"}
# Categories where the fat% and calorie thresholds should be relaxed
RELAXED_FAT_CATEGORIES  = {"salad", "fruit", "vegetable", "greens", "seafood"}
RELAXED_CAL_CATEGORIES  = {"salad", "fruit", "vegetable", "greens"}
# Cooking methods that indicate healthy preparation
HEALTHY_COOKING         = {"raw", "steamed", "grilled", "tandoor"}


class HealthClassifier:
    def __init__(self) -> None:
        self.rules = HEALTH_RULES

    def classify(
        self,
        nutrition: Dict[str, float],
        oil_analysis: Dict[str, object],
        food_data: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        score    = 0.0
        reasons: List[str]  = []
        positive: List[str] = []
        weights: Dict[str, float] = {
            "calorie_density": 2.0,
            "fat_ratio":       2.0,
            "protein":         1.0,
            "fiber":           1.0,
            "oil_burden":      2.0,
        }

        cal     = nutrition["calories"]
        fat_pct = nutrition["fat_calories_pct"]
        protein = nutrition["protein_g"]
        fiber   = nutrition["fiber_g"]
        oil_g   = float(oil_analysis["estimated_oil_grams"])

        # ── Category context ──────────────────────────────────────────────────
        food_meta      = food_data or {}
        category       = str(food_meta.get("category", "")).lower()
        cooking_method = str(food_meta.get("cooking_method", "")).lower()

        is_wholefood    = category in WHOLEFOOD_CATEGORIES
        is_relaxed_fat  = category in RELAXED_FAT_CATEGORIES
        is_relaxed_cal  = category in RELAXED_CAL_CATEGORIES
        is_healthy_cook = cooking_method in HEALTHY_COOKING

        # Relaxed thresholds for fresh foods
        # Salad: fat from olive oil/dressing is MUFA — healthy; ceiling 65%
        # Salad: 500 kcal meal salad is not "high calorie" — ceiling 600 kcal
        fat_high = 65.0   if is_relaxed_fat else float(self.rules["fat_pct_high"])
        cal_high = 600.0  if is_relaxed_cal else float(self.rules["calorie_high"])

        # ── Calorie density ───────────────────────────────────────────────────
        if cal <= self.rules["calorie_low"]:
            score += weights["calorie_density"]
            positive.append("Low calorie density per serving")
        elif cal >= cal_high:
            score -= weights["calorie_density"]
            reasons.append("High calorie load per serving")

        # ── Fat ratio (category-aware) ────────────────────────────────────────
        if fat_pct <= self.rules["fat_pct_low"]:
            score += weights["fat_ratio"]
            positive.append("Lower fat calorie ratio")
        elif fat_pct >= fat_high:
            score -= weights["fat_ratio"]
            reasons.append("High fat calorie ratio")

        # ── Protein ───────────────────────────────────────────────────────────
        if protein >= self.rules["protein_min"]:
            score += weights["protein"]
            positive.append("Adequate protein")
        else:
            reasons.append("Protein is below target")

        # ── Fiber ─────────────────────────────────────────────────────────────
        if fiber >= self.rules["fiber_min"]:
            score += weights["fiber"]
            positive.append("Good fiber contribution")
        else:
            reasons.append("Fiber is below target")

        # ── Oil burden ────────────────────────────────────────────────────────
        if oil_g >= self.rules["oil_high_threshold"]:
            score -= weights["oil_burden"]
            reasons.append("High estimated oil content")
        elif oil_g <= 3:
            score += weights["oil_burden"] * 0.5
            positive.append("Low estimated oil content")

        # ── Wholefood / raw bonus ─────────────────────────────────────────────
        # Raw salads, fresh fruit, and steamed veg are inherently nutritious.
        # Even with dressing fat they provide fibre, vitamins, antioxidants.
        if is_wholefood and is_healthy_cook:
            score += 2.5
            positive.append("Wholefood — fresh raw/steamed ingredients")
        elif is_wholefood or (is_relaxed_fat and is_healthy_cook):
            score += 1.5
            positive.append("Healthy cooking method with fresh ingredients")

        # ── Classification ────────────────────────────────────────────────────
        if score >= 3:
            classification = "Healthy"
            color          = "#22c55e"
            emoji          = "🟢"
        elif score >= 0:
            classification = "Moderate"
            color          = "#eab308"
            emoji          = "🟡"
        else:
            classification = "Unhealthy"
            color          = "#ef4444"
            emoji          = "🔴"

        return {
            "classification":   classification,
            "color":            color,
            "emoji":            emoji,
            "score":            round(score, 1),
            "max_score":        round(sum(weights.values()) + 2.5, 1),
            "positive_factors": positive,
            "concern_factors":  reasons,
            "weights":          weights,
        }
