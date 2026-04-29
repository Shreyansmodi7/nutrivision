"""
Nutrition calculation service.
"""

from __future__ import annotations

from typing import Dict, Optional

from config import DAILY_VALUES
from nutrition_db import lookup_food


class NutritionService:
    def __init__(self) -> None:
        self.daily_values = DAILY_VALUES

    def get_food_profile(self, food_name: str) -> Dict[str, object]:
        profile = lookup_food(food_name)
        if profile:
            return profile
        return self._fallback_profile(food_name)

    def calculate_nutrition(
        self,
        food_data: Dict[str, object],
        estimated_grams: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Calculate nutrition for the food.

        If `estimated_grams` is provided (from visual quantity estimation),
        use that as the serving size instead of the DB default. This means
        the reported values reflect the actual portion visible in the photo.
        """
        db_serving = float(food_data["serving_size_g"])

        # Use visual estimate if available and plausible; else fall back to DB default
        if estimated_grams is not None and estimated_grams > 0:
            serving = float(estimated_grams)
        else:
            serving = db_serving

        factor = serving / 100.0

        calories = round(float(food_data["calories_per_100g"]) * factor, 1)
        protein  = round(float(food_data["protein_g"])         * factor, 1)
        carbs    = round(float(food_data["carbs_g"])           * factor, 1)
        fat      = round(float(food_data["fat_g"])             * factor, 1)
        fiber    = round(float(food_data["fiber_g"])           * factor, 1)

        total_cal    = max(calories, 1.0)
        protein_pct  = round((protein * 4 / total_cal) * 100, 1)
        carbs_pct    = round((carbs   * 4 / total_cal) * 100, 1)
        fat_pct      = round((fat     * 9 / total_cal) * 100, 1)

        return {
            "serving_size_g":        serving,
            "db_default_serving_g":  db_serving,
            "calories":              calories,
            "protein_g":             protein,
            "carbs_g":               carbs,
            "fat_g":                 fat,
            "fiber_g":               fiber,
            "protein_calories_pct":  protein_pct,
            "carbs_calories_pct":    carbs_pct,
            "fat_calories_pct":      fat_pct,
        }

    def calculate_daily_percentages(self, nutrition: Dict[str, float]) -> Dict[str, float]:
        return {
            "calories_pct": round((nutrition["calories"] / self.daily_values["calories"]) * 100, 1),
            "protein_pct":  round((nutrition["protein_g"]  / self.daily_values["protein_g"])  * 100, 1),
            "carbs_pct":    round((nutrition["carbs_g"]    / self.daily_values["carbs_g"])    * 100, 1),
            "fat_pct":      round((nutrition["fat_g"]      / self.daily_values["fat_g"])      * 100, 1),
            "fiber_pct":    round((nutrition["fiber_g"]    / self.daily_values["fiber_g"])    * 100, 1),
        }

    def _fallback_profile(self, food_name: str) -> Dict[str, object]:
        return {
            "name":                food_name,
            "category":            "unknown",
            "calories_per_100g":   150.0,
            "protein_g":           6.0,
            "carbs_g":             20.0,
            "fat_g":               5.0,
            "fiber_g":             2.0,
            "oil_content_estimate":"medium",
            "serving_size_g":      200.0,
            "cooking_method":      "cooked",
        }
