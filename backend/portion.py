"""
Portion control recommendation service.
"""

from __future__ import annotations

from typing import Dict, List


class PortionRecommender:
    def recommend(
        self,
        nutrition: Dict[str, float],
        health: Dict[str, object],
        food_data: Dict[str, object],
        oil_analysis: Dict[str, object],
    ) -> Dict[str, object]:
        cal = nutrition["calories"]
        serving = float(nutrition["serving_size_g"])
        oil_g = float(oil_analysis["estimated_oil_grams"])
        classification = str(health["classification"])

        calorie_density = float(food_data["calories_per_100g"])
        portion_helpful = False
        target_factor = 1.0
        notes: List[str] = []

        if classification == "Unhealthy":
            portion_helpful = True
            target_factor = 0.55
            notes.append("Reduce portion size and pair with high-fiber foods.")
            if oil_g >= 10:
                target_factor = 0.50
                notes.append("High oil burden detected, stronger portion reduction suggested.")
        elif classification == "Moderate":
            portion_helpful = True
            target_factor = 0.75
            notes.append("Slight portion reduction can improve calorie balance.")
            if calorie_density >= 220:
                target_factor = 0.70
                notes.append("Calorie-dense profile detected; smaller serving is preferable.")
        else:
            portion_helpful = False
            target_factor = 1.0
            notes.append("Current portion is acceptable for this nutrition profile.")

        if cal >= 500:
            portion_helpful = True
            target_factor = min(target_factor, 0.70)
            notes.append("Absolute calorie load is high; portion control recommended.")

        suggested_serving = max(40.0, round(serving * target_factor))
        suggested_calories = round(cal * (suggested_serving / max(serving, 1.0)), 1)
        calorie_savings = round(cal - suggested_calories, 1)

        return {
            "portion_control_helpful": portion_helpful,
            "current_serving_g": serving,
            "suggested_serving_g": suggested_serving,
            "current_calories": cal,
            "suggested_calories": suggested_calories,
            "calorie_savings": max(calorie_savings, 0.0),
            "recommendations": notes,
            "decision_factors": {
                "health_classification": classification,
                "oil_grams": oil_g,
                "calorie_density_per_100g": calorie_density,
                "target_factor": target_factor,
            },
        }
