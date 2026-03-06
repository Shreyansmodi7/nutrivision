import io
import os
import sys
import unittest

from PIL import Image

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from health import HealthClassifier
from nutrition import NutritionService
from oil import OilEstimator
from portion import PortionRecommender


def make_test_image_bytes(value=180):
    img = Image.new("RGB", (96, 96), (value, value, value))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.nutrition = NutritionService()
        self.oil = OilEstimator()
        self.health = HealthClassifier()
        self.portion = PortionRecommender()

    def test_nutrition_has_expected_fields(self):
        profile = self.nutrition.get_food_profile("Pizza")
        nutrition = self.nutrition.calculate_nutrition(profile)
        self.assertIn("calories", nutrition)
        self.assertIn("fat_calories_pct", nutrition)
        self.assertGreater(nutrition["calories"], 0)

    def test_oil_estimation_has_uncertainty(self):
        profile = self.nutrition.get_food_profile("Samosa")
        oil = self.oil.estimate_oil_content(make_test_image_bytes(), profile)
        self.assertIn("estimated_oil_grams", oil)
        self.assertIn("uncertainty_label", oil)
        self.assertIn("uncertainty_score", oil)

    def test_health_classification_works(self):
        profile = self.nutrition.get_food_profile("Fried Chicken")
        nutrition = self.nutrition.calculate_nutrition(profile)
        oil = self.oil.estimate_oil_content(make_test_image_bytes(140), profile)
        health = self.health.classify(nutrition, oil)
        self.assertIn(health["classification"], {"Healthy", "Moderate", "Unhealthy"})
        self.assertIn("positive_factors", health)
        self.assertIn("concern_factors", health)

    def test_portion_recommendation(self):
        profile = self.nutrition.get_food_profile("French Fries")
        nutrition = self.nutrition.calculate_nutrition(profile)
        oil = self.oil.estimate_oil_content(make_test_image_bytes(120), profile)
        health = self.health.classify(nutrition, oil)
        portion = self.portion.recommend(nutrition, health, profile, oil)
        self.assertIn("portion_control_helpful", portion)
        self.assertIn("suggested_serving_g", portion)
        self.assertIn("calorie_savings", portion)


if __name__ == "__main__":
    unittest.main()
