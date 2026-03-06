"""
Health classification service.
"""

from __future__ import annotations

from typing import Dict, List

from config import HEALTH_RULES


class HealthClassifier:
    def __init__(self) -> None:
        self.rules = HEALTH_RULES

    def classify(self, nutrition: Dict[str, float], oil_analysis: Dict[str, object]) -> Dict[str, object]:
        score = 0.0
        reasons: List[str] = []
        positive: List[str] = []
        weights: Dict[str, float] = {
            "calorie_density": 2.0,
            "fat_ratio": 2.0,
            "protein": 1.0,
            "fiber": 1.0,
            "oil_burden": 2.0,
        }

        cal = nutrition["calories"]
        fat_pct = nutrition["fat_calories_pct"]
        protein = nutrition["protein_g"]
        fiber = nutrition["fiber_g"]
        oil_g = float(oil_analysis["estimated_oil_grams"])

        if cal <= self.rules["calorie_low"]:
            score += weights["calorie_density"]
            positive.append("Low calorie density per serving")
        elif cal >= self.rules["calorie_high"]:
            score -= weights["calorie_density"]
            reasons.append("High calorie load per serving")

        if fat_pct <= self.rules["fat_pct_low"]:
            score += weights["fat_ratio"]
            positive.append("Lower fat calorie ratio")
        elif fat_pct >= self.rules["fat_pct_high"]:
            score -= weights["fat_ratio"]
            reasons.append("High fat calorie ratio")

        if protein >= self.rules["protein_min"]:
            score += weights["protein"]
            positive.append("Adequate protein")
        else:
            reasons.append("Protein is below target")

        if fiber >= self.rules["fiber_min"]:
            score += weights["fiber"]
            positive.append("Good fiber contribution")
        else:
            reasons.append("Fiber is below target")

        if oil_g >= self.rules["oil_high_threshold"]:
            score -= weights["oil_burden"]
            reasons.append("High estimated oil content")
        elif oil_g <= 3:
            score += weights["oil_burden"] * 0.5
            positive.append("Low estimated oil content")

        if score >= 3:
            classification = "Healthy"
            color = "#22c55e"
            emoji = "🟢"
        elif score >= 0:
            classification = "Moderate"
            color = "#eab308"
            emoji = "🟡"
        else:
            classification = "Unhealthy"
            color = "#ef4444"
            emoji = "🔴"

        return {
            "classification": classification,
            "color": color,
            "emoji": emoji,
            "score": round(score, 1),
            "max_score": round(sum(weights.values()), 1),
            "positive_factors": positive,
            "concern_factors": reasons,
            "weights": weights,
        }
