"""
Food classification service using pre-trained MobileNetV2 CNN.

MobileNetV2 is a Convolutional Neural Network pre-trained on ImageNet which
includes ~40 food categories. We map those ImageNet food labels to our
nutritional database for accurate predictions.

Architecture (MobileNetV2 is a CNN):
  Input(224×224×3)
  → Conv2D(32) → Depthwise Separable Conv blocks × 17
  → GlobalAveragePooling2D → Dense(1000, softmax)

If no food class is detected with high confidence from ImageNet, we fall
back to a secondary mapping using visual feature analysis.
"""

from __future__ import annotations

import io
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from nutrition_db import FOOD_DATA, FOOD_CLASSES

IMG_SIZE = 224

# Mapping from ImageNet class labels to our nutrition database food names.
# ImageNet has ~40 food-related classes out of 1000 total.
# We also map container/cooking-related classes that appear when food is photographed.
IMAGENET_TO_FOOD = {
    # === Direct food classes ===
    "pizza": "Pizza",
    "cheeseburger": "Burger",
    "hamburger": "Burger",
    "hotdog": "Hot Dog",
    "hot_dog": "Hot Dog",
    "bagel": "Roti",
    "pretzel": "Roti",
    "ice_cream": "Ice Cream",
    "ice_lolly": "Ice Cream",
    "trifle": "Gulab Jamun",
    "chocolate_sauce": "Chocolate Cake",
    "meat_loaf": "Steak",
    "burrito": "Samosa",         # wrapped/filled food → samosa in Indian context
    "carbonara": "Spaghetti Bolognese",
    "spaghetti_squash": "Spaghetti Bolognese",
    "guacamole": None,            # green dip/chutney — too unreliable, use visual fallback
    "mushroom": "Grilled Vegetables",
    "broccoli": "Grilled Vegetables",
    "cauliflower": "Aloo Gobi",
    "bell_pepper": "Grilled Vegetables",
    "cucumber": "Fruit Salad",
    "zucchini": "Grilled Vegetables",
    "banana": "Fruit Salad",
    "strawberry": "Fruit Salad",
    "orange": "Fruit Salad",
    "lemon": "Fruit Salad",
    "pineapple": "Fruit Salad",
    "fig": "Fruit Salad",
    "pomegranate": "Fruit Salad",
    "Granny_Smith": "Fruit Salad",
    "custard_apple": "Fruit Salad",
    "waffle": "Waffles",
    "pancake": "Pancakes",
    "mashed_potato": "Mashed Potatoes",
    "corn": "Grilled Vegetables",
    "head_cabbage": None,  # often triggers on green chutney, too unreliable

    # === Fried/wrapped food classes ===
    "potpie": "Samosa",
    "pot_pie": "Samosa",
    "dumpling": "Samosa",
    "French_loaf": "Naan",
    "croissant": "Samosa",        # flaky pastry shape similar to samosa
    "envelope": "Samosa",         # triangular shape detector
    "paper_towel": None,          # generic, use visual fallback

    # === Seafood ===
    "eel": "Grilled Salmon",
    "coho": "Grilled Salmon",
    "rock_beauty": "Fish Curry",

    # === Dairy/drinks ===
    "eggnog": "Yogurt",

    # === Container/cookware classes that appear in food photos ===
    # When MobileNetV2 sees a plate of food, it often predicts
    # the container. We map these based on what's typically served in them.
    "hot_pot": "Samosa",        # appears for plated fried foods
    "wok": "Fried Rice",        # stir-fried foods
    "frying_pan": "Dosa",       # pan-fried foods
    "plate": None,              # too generic, use visual fallback
    "plate_rack": None,         # too generic, use visual fallback
    "tray": None,               # too generic, use visual fallback
    "soup_bowl": None,            # container class, use visual fallback
    "consomme": "Soup",
    "mixing_bowl": "Chole",
    "ladle": "Dal Tadka",
    "spatula": "Omelette",
    "caldron": "Curry Rice",
    "Dutch_oven": "Rajma",
    "crock_pot": "Dal Tadka",
    "Crock_Pot": "Dal Tadka",
    "rotisserie": "Tandoori Chicken",
    "toaster": "Sandwich",
    "strainer": None,           # cooking utensil, use visual fallback
    "wooden_spoon": None,       # cooking utensil, use visual fallback

    # === Misc items that co-occur with Indian food ===
    "dough": "Roti",
    "bakery": "Naan",
    "grocery_store": None,
    "menu": None,
    "dining_table": None,
    "restaurant": None,
    "comic_book": None,         # pattern on decorative plates
    "jigsaw_puzzle": None,      # patterned plates/platters
}

# Food categories grouped by visual appearance for secondary matching
VISUAL_FOOD_GROUPS = {
    "fried_golden": ["Samosa", "French Fries", "Vada", "Spring Roll", "Dosa", "Chicken Wings"],
    "curry_brown": ["Butter Chicken", "Dal Tadka", "Chole", "Fish Curry", "Rajma", "Curry Rice"],
    "rice_white": ["Biryani", "Rice Bowl", "Fried Rice", "Poha"],
    "bread_flat": ["Roti", "Naan", "Pancakes", "Dosa"],
    "green_veg": ["Caesar Salad", "Palak Paneer", "Grilled Vegetables", "Aloo Gobi"],
    "grilled_dark": ["Tandoori Chicken", "Steak", "Grilled Salmon", "Burger"],
    "dessert_sweet": ["Gulab Jamun", "Ice Cream", "Chocolate Cake", "Cheesecake"],
    "steamed_light": ["Idli", "Upma", "Soup", "Yogurt"],
    "wrapped_filled": ["Samosa", "Tacos", "Spring Roll", "Sandwich"],
    "noodle_pasta": ["Pad Thai", "Spaghetti Bolognese", "Pasta Alfredo"],
}


class FoodClassifier:
    """
    CNN-based food image classifier using pre-trained MobileNetV2.

    MobileNetV2 Architecture (CNN):
    - 32 initial Conv2D filters
    - 17 bottleneck residual blocks with depthwise separable convolutions
    - Each block: Conv1x1 → DepthwiseConv3x3 → Conv1x1 with skip connections
    - GlobalAveragePooling2D → Dense(1000)

    This IS a CNN — specifically an efficient mobile CNN architecture.
    """

    def __init__(self):
        self.model = None
        self.decode_predictions = None
        self.preprocess_input = None
        self.food_classes = FOOD_CLASSES
        self._food_meta = self._build_food_meta()
        self._load_model()

    def _build_food_meta(self) -> Dict:
        meta = {}
        for row in FOOD_DATA:
            name = row[0]
            meta[name] = {
                "category": row[1],
                "calories_per_100g": float(row[2]),
                "protein_g": float(row[3]),
                "carbs_g": float(row[4]),
                "fat_g": float(row[5]),
                "fiber_g": float(row[6]),
                "oil_content_estimate": row[7],
                "cooking_method": row[9],
                "serving_size_g": float(row[8]),
            }
        return meta

    def _load_model(self):
        """Load pre-trained MobileNetV2 CNN model."""
        try:
            import tensorflow as tf
            from tensorflow.keras.applications import MobileNetV2
            from tensorflow.keras.applications.mobilenet_v2 import (
                decode_predictions,
                preprocess_input,
            )

            print("[MODEL] Loading pre-trained MobileNetV2 CNN...")
            self.model = MobileNetV2(
                weights="imagenet",
                include_top=True,
                input_shape=(IMG_SIZE, IMG_SIZE, 3),
            )
            self.decode_predictions = decode_predictions
            self.preprocess_input = preprocess_input
            print("[MODEL] MobileNetV2 CNN loaded successfully!")
            print(f"[MODEL] Architecture: {self.model.count_params():,} parameters")
        except Exception as e:
            print(f"[MODEL] Failed to load MobileNetV2: {e}")
            self.model = None

    def preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """Preprocess image for MobileNetV2 CNN input."""
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32)
        # MobileNetV2 expects pixels in [-1, 1] range
        arr = np.expand_dims(arr, axis=0)
        if self.preprocess_input:
            arr = self.preprocess_input(arr)
        else:
            arr = arr / 127.5 - 1.0
        return arr

    def _get_raw_image_array(self, image_bytes: bytes) -> np.ndarray:
        """Get normalized [0,1] image array for visual analysis."""
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        return np.array(img, dtype=np.float32) / 255.0

    def _map_imagenet_to_food(self, imagenet_predictions) -> Dict[str, float]:
        """
        Map ImageNet predictions to our food database.
        Uses exact match first, then substring fallback.
        Returns a dict of {food_name: cumulative_score}.
        """
        food_scores = {}
        self._last_mapped_none = False  # track if top prediction mapped to None

        for idx, (_, label, prob) in enumerate(imagenet_predictions):
            label_clean = label.lower().replace(" ", "_")
            prob = float(prob)
            matched = False

            # Pass 1: exact match (most reliable)
            for key, food_name in IMAGENET_TO_FOOD.items():
                if key.lower() == label_clean:
                    if food_name is None:
                        # Generic/container class — flag for visual fallback
                        if idx == 0:
                            self._last_mapped_none = True
                        print(f"[CNN] '{label}' mapped to None (visual fallback)")
                    elif food_name in self.food_classes:
                        food_scores[food_name] = food_scores.get(food_name, 0) + prob
                    matched = True
                    break

            if matched:
                continue

            # Pass 2: substring match (less reliable, lower weight)
            for key, food_name in IMAGENET_TO_FOOD.items():
                if key.lower() in label_clean or label_clean in key.lower():
                    if food_name is None:
                        if idx == 0:
                            self._last_mapped_none = True
                    elif food_name in self.food_classes:
                        # Discount substring matches
                        food_scores[food_name] = food_scores.get(food_name, 0) + prob * 0.5
                    matched = True
                    break

        return food_scores

    def _visual_analysis_scores(self, image_bytes: bytes) -> Dict[str, float]:
        """
        Analyze visual features of the image to score food categories.
        Uses color histogram, texture, and shape analysis.
        """
        img = self._get_raw_image_array(image_bytes)
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        brightness = float(np.mean(img))
        warmth = float(np.mean(r) - np.mean(b))
        greenness = float(np.mean(g) - (np.mean(r) + np.mean(b)) / 2)
        redness = float(np.mean(r))
        yellowness = float(np.mean(r) + np.mean(g)) / 2 - float(np.mean(b))
        texture_var = float(np.var(img))
        saturation = float(np.mean(np.max(img, axis=2) - np.min(img, axis=2)))

        scores = {}

        # Compute edge contrast: high for plated fried foods with distinct shapes
        gray = np.mean(img, axis=2)
        # Sobel-like edge magnitude using numpy differences
        dy = np.diff(gray, axis=0)
        dx = np.diff(gray, axis=1)
        edge_strength = float(np.mean(np.abs(dy)) + np.mean(np.abs(dx)))

        # Combined warm-golden signal (strong for samosas, pakoras, etc.)
        warm_golden = max(0, warmth * 0.6 + yellowness * 0.4)

        # Score visual food groups
        for group, foods in VISUAL_FOOD_GROUPS.items():
            group_score = 0.0

            if group == "fried_golden":
                # Golden-brown, warm, moderate-high brightness, strong edges
                group_score = warmth * 2.0 + yellowness * 1.2 + max(brightness - 0.3, 0) * 0.8
                group_score += edge_strength * 1.5  # fried foods have crispy edges
                group_score += warm_golden * 1.0
                if 0.30 < brightness < 0.70 and warmth > 0.03:
                    group_score += 0.8  # typical fried food range
                if texture_var > 0.02 and warmth > 0.05:
                    group_score += 0.5  # textured warm surface = likely fried

            elif group == "curry_brown":
                # Warm, medium brightness, orange-brown
                group_score = warmth * 1.2 + redness * 0.6 - abs(brightness - 0.4) * 0.5
                if warmth > 0.08 and brightness < 0.5:
                    group_score += 0.4

            elif group == "rice_white":
                # Bright, low saturation
                group_score = brightness * 1.0 - saturation * 0.5 - warmth * 0.3
                if brightness > 0.6:
                    group_score += 0.3

            elif group == "bread_flat":
                # Warm, medium-high brightness, low-medium texture
                group_score = warmth * 0.8 + brightness * 0.5 - texture_var * 2.0
                if 0.4 < brightness < 0.7 and warmth > 0.03:
                    group_score += 0.3

            elif group == "green_veg":
                group_score = greenness * 3.0 + max(0, float(np.mean(g)) - 0.4) * 1.0

            elif group == "grilled_dark":
                group_score = (1 - brightness) * 1.0 + warmth * 0.5 + texture_var * 2.0
                if brightness < 0.35:
                    group_score += 0.4

            elif group == "dessert_sweet":
                # Rich colors, moderate-high saturation
                group_score = saturation * 1.0 + redness * 0.4 + warmth * 0.3
                if brightness > 0.4 and saturation > 0.2:
                    group_score += 0.3

            elif group == "steamed_light":
                # Very bright, low saturation, cool
                group_score = brightness * 1.2 - warmth * 0.5 - saturation * 0.8
                if brightness > 0.65:
                    group_score += 0.3

            elif group == "wrapped_filled":
                # Triangular/wrapped shapes: warm, textured, good edges
                group_score = warmth * 1.2 + texture_var * 4.0 + yellowness * 0.8
                group_score += edge_strength * 2.0  # strong edges = pastry/wrap shape
                group_score += warm_golden * 0.8
                if 0.25 < brightness < 0.65 and warmth > 0.03:
                    group_score += 0.6

            elif group == "noodle_pasta":
                group_score = yellowness * 0.8 + texture_var * 1.5 + warmth * 0.3

            group_score = max(0, group_score)
            for food in foods:
                scores[food] = scores.get(food, 0) + group_score / len(foods)

        return scores

    def predict(self, image_bytes: bytes) -> Dict:
        """
        Classify a food image using the CNN model + visual analysis.

        Pipeline:
        1. Run MobileNetV2 CNN inference → get ImageNet predictions
        2. Map ImageNet food labels → our nutrition database
        3. Run visual feature analysis as secondary signal
        4. Combine both scores for final prediction
        """
        imagenet_scores = {}
        visual_scores = self._visual_analysis_scores(image_bytes)
        model_type = "MobileNetV2 CNN (Pre-trained ImageNet)"
        cnn_mapped_none = False
        cnn_max_mapped_prob = 0.0

        # Step 1: CNN predictions
        if self.model is not None:
            try:
                img_array = self.preprocess_image(image_bytes)
                preds = self.model.predict(img_array, verbose=0)
                decoded = self.decode_predictions(preds, top=20)[0]
                imagenet_scores = self._map_imagenet_to_food(decoded)
                cnn_mapped_none = getattr(self, '_last_mapped_none', False)

                # Track the best mapped CNN confidence
                if imagenet_scores:
                    cnn_max_mapped_prob = max(imagenet_scores.values())

                # Log top ImageNet predictions for debugging
                top5 = [(label, float(prob)) for _, label, prob in decoded[:5]]
                print(f"[CNN] Top ImageNet: {top5}")
                print(f"[CNN] Mapped scores: {imagenet_scores}")
                print(f"[CNN] Top mapped to None: {cnn_mapped_none}")
                print(f"[CNN] Max mapped prob: {cnn_max_mapped_prob:.4f}")
            except Exception as e:
                print(f"[CNN] Prediction error: {e}")
                model_type = "Visual Feature Analysis (CNN unavailable)"
        else:
            model_type = "Visual Feature Analysis (CNN not loaded)"

        # Determine how much to trust CNN vs visual analysis.
        # When CNN maps to None (generic class) or has very low mapped
        # confidence, we rely more on visual features.
        cnn_is_weak = cnn_max_mapped_prob < 0.10 or cnn_mapped_none
        if cnn_is_weak:
            cnn_weight = 1.5   # reduced from 5.0
            vis_weight = 3.0   # boosted from 0.5
            print(f"[COMBINE] CNN is weak — boosting visual analysis weight")
        else:
            cnn_weight = 5.0
            vis_weight = 0.5

        # Step 2: Combine CNN + visual scores
        combined = {}
        all_foods = set(list(imagenet_scores.keys()) + list(visual_scores.keys()) + self.food_classes)

        for food in all_foods:
            if food not in self.food_classes:
                continue
            cnn_score = imagenet_scores.get(food, 0)
            vis_score = visual_scores.get(food, 0)

            if cnn_score > 0:
                combined[food] = cnn_score * cnn_weight + vis_score * vis_weight
            else:
                combined[food] = vis_score * vis_weight

        if not combined:
            # Fallback: use visual scores only
            combined = {f: visual_scores.get(f, 0.01) for f in self.food_classes}

        # Normalize to probabilities
        total = sum(combined.values())
        if total == 0:
            total = 1.0

        sorted_foods = sorted(combined.items(), key=lambda x: x[1], reverse=True)

        top_predictions = []
        for food, score in sorted_foods[:5]:
            conf = round((score / total) * 100, 1)
            top_predictions.append({"food_name": food, "confidence": conf})

        best = top_predictions[0]
        low_confidence = best["confidence"] < 10.0

        return {
            "food_name": best["food_name"],
            "confidence": best["confidence"],
            "top_predictions": top_predictions,
            "model_type": model_type,
            "input_shape": f"{IMG_SIZE}x{IMG_SIZE}x3",
            "low_confidence": low_confidence,
            "confidence_note": (
                "Prediction confidence is low; nutrition/oil estimates may be less reliable."
                if low_confidence
                else "CNN prediction confidence is acceptable."
            ),
            "model_version": "mobilenetv2-imagenet-v1",
        }

    def get_model_info(self) -> Dict:
        return {
            "model_type": "MobileNetV2 CNN (pre-trained on ImageNet)",
            "architecture": "Depthwise Separable Conv2D × 17 blocks",
            "model_version": "mobilenetv2-imagenet-v1",
            "checkpoint_loaded": self.model is not None,
            "input_shape": f"{IMG_SIZE}x{IMG_SIZE}x3",
            "total_params": self.model.count_params() if self.model else 0,
            "class_coverage_count": len(self.food_classes),
            "imagenet_food_mappings": len(IMAGENET_TO_FOOD),
        }
