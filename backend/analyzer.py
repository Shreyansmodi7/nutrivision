"""
Backward-compatible analyzer wrapper.
"""

from typing import Dict

from health import HealthClassifier
from nutrition import NutritionService
from oil import OilEstimator
from portion import PortionRecommender


class NutritionAnalyzer:
    def __init__(self) -> None:
        self.nutrition_service = NutritionService()
        self.oil_detector = OilEstimator()
        self.health_classifier = HealthClassifier()
        self.portion_recommender = PortionRecommender()

    def analyze(self, food_name: str, image_bytes: bytes) -> Dict[str, object]:
        food_data = self.nutrition_service.get_food_profile(food_name)
        nutrition = self.nutrition_service.calculate_nutrition(food_data)
        oil_analysis = self.oil_detector.estimate_oil_content(image_bytes, food_data)
        health = self.health_classifier.classify(nutrition, oil_analysis)
        portion = self.portion_recommender.recommend(nutrition, health, food_data, oil_analysis)
        daily_pct = self.nutrition_service.calculate_daily_percentages(nutrition)

        return {
            "food_name": food_name,
            "nutrition": nutrition,
            "oil_analysis": oil_analysis,
            "health_classification": health,
            "portion_recommendation": portion,
            "daily_value_percentages": daily_pct,
        }
