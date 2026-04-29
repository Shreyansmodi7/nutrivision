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
from quantity_estimator import QuantityEstimator


class NutritionPipeline:
    def __init__(self) -> None:
        self.classifier          = FoodClassifier()
        self.nutrition_service   = NutritionService()
        self.oil_estimator       = OilEstimator()
        self.health_classifier   = HealthClassifier()
        self.portion_recommender = PortionRecommender()
        self.quantity_estimator  = QuantityEstimator()

    def analyze(self, image_bytes: bytes) -> Dict[str, object]:
        # 1. Classify food
        prediction = self.classifier.predict(image_bytes)
        food_name  = prediction["food_name"]

        # 2. Look up nutritional database profile
        food_data = self.nutrition_service.get_food_profile(food_name)

        # 3. Estimate visible portion from image
        quantity = self.quantity_estimator.estimate(
            image_bytes,
            food_category=str(food_data.get("category", "unknown")),
            default_serving_g=float(food_data.get("serving_size_g", 200)),
        )
        estimated_grams = quantity["estimated_grams"]
        print(f"[QUANTITY] food={food_name} coverage={quantity['coverage_ratio']:.3f} "
              f"depth={quantity['depth_factor']:.3f} estimated={estimated_grams}g "
              f"(db_default={food_data.get('serving_size_g')}g)")

        # 4. Calculate nutrition scaled to estimated portion
        nutrition = self.nutrition_service.calculate_nutrition(
            food_data, estimated_grams=estimated_grams
        )

        # 5. Oil, health, portion, daily %
        oil_analysis = self.oil_estimator.estimate_oil_content(image_bytes, food_data)
        health       = self.health_classifier.classify(nutrition, oil_analysis, food_data)
        portion      = self.portion_recommender.recommend(nutrition, health, food_data, oil_analysis)
        daily_pct    = self.nutrition_service.calculate_daily_percentages(nutrition)

        return {
            "food_name":             food_name,
            "prediction":            prediction,
            "nutrition":             nutrition,
            "quantity_estimation":   quantity,
            "oil_analysis":          oil_analysis,
            "health_classification": health,
            "portion_recommendation":portion,
            "daily_value_percentages":daily_pct,
            "meta": {
                "model_version":      MODEL_VERSION,
                "estimation_version": ESTIMATION_VERSION,
                "disclaimer":         DISCLAIMER,
                "methodology": [
                    "ViT Food-101 food classification (101 food-specific classes)",
                    "Visual portion estimation (coverage + depth analysis)",
                    "Nutrition scaled to estimated visible portion",
                    "Hybrid oil estimation from visual cues and cooking priors",
                    "Rule-weighted health scoring and portion recommendation",
                ],
            },
        }
