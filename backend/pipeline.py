"""
End-to-end analysis pipeline for API responses.
"""

from __future__ import annotations

from typing import Dict

from classification import FoodClassifier
from config import DISCLAIMER, ESTIMATION_VERSION, MODEL_VERSION
from health import HealthClassifier
from nutrition import NutritionService
from oil import OilEstimator
from portion import PortionRecommender


class NutritionPipeline:
    def __init__(self) -> None:
        self.classifier = FoodClassifier()
        self.nutrition_service = NutritionService()
        self.oil_estimator = OilEstimator()
        self.health_classifier = HealthClassifier()
        self.portion_recommender = PortionRecommender()

    def analyze(self, image_bytes: bytes) -> Dict[str, object]:
        prediction = self.classifier.predict(image_bytes)
        food_name = prediction["food_name"]

        food_data = self.nutrition_service.get_food_profile(food_name)
        nutrition = self.nutrition_service.calculate_nutrition(food_data)
        oil_analysis = self.oil_estimator.estimate_oil_content(image_bytes, food_data)
        health = self.health_classifier.classify(nutrition, oil_analysis)
        portion = self.portion_recommender.recommend(nutrition, health, food_data, oil_analysis)
        daily_pct = self.nutrition_service.calculate_daily_percentages(nutrition)

        return {
            "food_name": food_name,
            "prediction": prediction,
            "nutrition": nutrition,
            "oil_analysis": oil_analysis,
            "health_classification": health,
            "portion_recommendation": portion,
            "daily_value_percentages": daily_pct,
            "meta": {
                "model_version": MODEL_VERSION,
                "estimation_version": ESTIMATION_VERSION,
                "disclaimer": DISCLAIMER,
                "methodology": [
                    "Transfer-learning food classification (or deterministic fallback)",
                    "Nutrition mapping by food class and serving profile",
                    "Hybrid oil estimation from visual cues and cooking priors",
                    "Rule-weighted health scoring and portion recommendation",
                ],
            },
        }
